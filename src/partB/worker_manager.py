import threading
import time

import grpc

import worker
from metered_stub import MeteredStub


class WorkerManager:
    """Runs emulated workers as threads. Workers can be added and killed while others are running.

    Each worker gets an id ("w0", "w1", ...) and reports the iteration it has reached,
    so the scenario engine (B4) can kill or add workers and trigger events on the
    iteration of the slowest worker.
    """

    # stub:        one RPC stub shared by every worker
    # connect:     optional function connect(worker_id) -> stub, used instead of `stub`.
    #              It is called again after a failed RPC, so it can pick another server
    #              (the scenario engine uses this for per-worker links and failover).
    # compute_s:   simulated compute time per iteration
    # max_retries: failed RPCs a worker retries per iteration before giving up (None = forever)
    # collector:   pass a Collector (B5) to measure every pull and push the workers make
    def __init__(self, stub, count, param_count, mode, delay=False,
                 connect=None, compute_s=0.0, max_retries=0, retry_delay_s=0.05, collector=None):
        # Reject invalid sizes early so workers cannot receive an empty parameter space.
        if count <= 0:
            raise ValueError("count must be greater than zero")
        if param_count <= 0:
            raise ValueError("param_count must be greater than zero")
        if stub is None and connect is None:
            raise ValueError("give either a stub or a connect function")

        self.stub = stub
        self.count = count
        self.param_count = param_count
        self.mode = mode
        self.delay = delay
        self.connect = connect or (lambda worker_id: stub)
        self.compute_s = compute_s
        self.max_retries = max_retries
        self.retry_delay_s = retry_delay_s
        self.collector = collector

        self.iters = None
        self.workers = {}  # worker id -> state dict
        self.next_id = 0
        self.lock = threading.Lock()

    def key_range(self):
        # Sparse selection policy (for example, keys per iteration and random seed) to be defined later.
        if self.mode == "skew":
            # TODO: Define the sparse-worker interface then
            # implement it in worker.py and submit one sparse task per worker.
            raise NotImplementedError("Skew mode needs to be implemented in worker.py")

        if self.mode != "dense":
            raise ValueError(f"Unknown mode: {self.mode}")

        # Dense mode assigns every worker the complete parameter range.
        return 0, self.param_count

    def run(self, iters=10):
        # Blocking: start `count` workers, wait for all of them,
        # and return success only if every worker reports success.
        self.start(iters)
        self.join()
        for state in self.workers.values():
            error = state["error"]
            if error is not None and not isinstance(error, grpc.RpcError):
                raise error  # re-raise bugs instead of hiding them
        # TODO: delay is configured here, but worker.run_worker needs a
        # corresponding delay implementation before this setting has an effect.
        return all(state["ok"] for state in self.workers.values())

    def start(self, iters=10):
        # Non-blocking: start `count` workers and return their ids straight away.
        self.key_range()  # check the mode before any thread starts
        self.iters = iters
        return [self.add_worker() for _ in range(self.count)]

    def add_worker(self):
        # A new worker joining mid-run starts at iteration 0.
        if self.iters is None:
            raise RuntimeError("call start() before add_worker()")
        with self.lock:
            worker_id = f"w{self.next_id}"
            self.next_id += 1
            state = {"iteration": 0, "retries": 0, "killed": False, "done": False,
                     "ok": False, "error": None, "stop": threading.Event()}
            self.workers[worker_id] = state
        state["thread"] = threading.Thread(target=self._run, args=(worker_id, state), daemon=True)
        state["thread"].start()
        return worker_id

    def kill_worker(self, worker_id):
        # Abrupt: the worker stops at its next step and an unsent push is never sent.
        with self.lock:
            if worker_id not in self.workers or self.workers[worker_id]["killed"]:
                raise KeyError(f"no live worker {worker_id}")
            self.workers[worker_id]["killed"] = True
            self.workers[worker_id]["stop"].set()

    def slowest_iteration(self):
        # Iterations completed by the slowest worker that has not been killed.
        with self.lock:
            live = [s["iteration"] for s in self.workers.values() if not s["killed"]]
        return min(live) if live else None

    def all_finished(self):
        with self.lock:
            return all(s["done"] or s["killed"] for s in self.workers.values())

    def join(self, timeout=None):
        for state in list(self.workers.values()):
            state["thread"].join(timeout)

    def _run(self, worker_id, state):
        # One worker: `iters` rounds of pull, compute, push.
        try:
            start, end = self.key_range()
            stop = state["stop"]
            stub = None
            # B5: one MeteredStub per worker; on reconnect we swap its inner stub so
            # its round and retry counts carry on instead of starting again
            metered = MeteredStub(None, self.collector, worker_id) if self.collector is not None else None
            for _ in range(self.iters):
                failures = 0
                while True:
                    if stop.is_set():
                        return
                    try:
                        if stub is None:
                            stub = self.connect(worker_id)
                            if metered is not None:
                                metered.stub = stub
                                stub = metered
                        weights = worker.pull(stub, start, end)
                        time.sleep(self.compute_s)
                        grads = worker.compute(weights)
                        if stop.is_set():
                            return  # killed mid-iteration: the push is never sent
                        if not worker.push(stub, start, end, grads):
                            return  # push not acknowledged: worker fails
                        break
                    except grpc.RpcError as e:
                        # server down, message dropped or link partitioned: retry this iteration
                        state["retries"] += 1
                        failures += 1
                        if self.max_retries is not None and failures > self.max_retries:
                            state["error"] = e
                            return
                        stub = None  # reconnect, possibly to a different server
                        time.sleep(self.retry_delay_s)
                state["iteration"] += 1
            state["ok"] = True
        except Exception as e:
            state["error"] = e
        finally:
            state["done"] = True
