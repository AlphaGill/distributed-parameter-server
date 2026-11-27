import worker
from metered_stub import MeteredStub
from concurrent.futures import ThreadPoolExecutor


class WorkerManager:

    # collector: pass a Collector to measure every pull and push the workers make;
    def __init__(self, stub, count, param_count, mode, delay=False, collector=None):
        # Reject invalid sizes early so workers cannot receive an empty parameter space.
        if count <= 0:
            raise ValueError("count must be greater than zero")
        if param_count <= 0:
            raise ValueError("param_count must be greater than zero")

        self.stub = stub
        self.count = count
        self.param_count = param_count
        self.mode = mode
        self.delay = delay
        self.collector = collector

    def run(self, iters=10):
        # Sparse selection policy (for example, keys per iteration and random seed) to be defined later.
        if self.mode == "skew":
            # TODO: Define the sparse-worker interface then
            # implement it in worker.py and submit one sparse task per worker.
            raise NotImplementedError("Skew mode needs to be implemented in worker.py")

        if self.mode != "dense":
            raise ValueError(f"Unknown mode: {self.mode}")

        # Dense mode assigns every worker the complete parameter range.
        start = 0
        end = self.param_count

        # When measuring, each worker gets its own MeteredStub around the shared stub. It has
        # to be one each, because the wrapper remembers which worker it belongs to and which
        # round that worker is on. Without a collector, everyone shares the plain stub as before.
        if self.collector is not None:
            stubs = [MeteredStub(self.stub, self.collector, worker_id=i) for i in range(self.count)]
        else:
            stubs = [self.stub] * self.count

        # Run one worker task per pool thread so their RPC/compute loops overlap.
        with ThreadPoolExecutor(max_workers=self.count) as executor:
            futures = [
            executor.submit(worker.run_worker, stub, start, end, iters)
            for stub in stubs
            ]

            # result() waits for completion and re-raises worker exceptions;
            # the manager returns success only if every worker reports success.
            results = [future.result() for future in futures]

        # TODO: delay is configured here, but worker.run_worker needs a
        # corresponding delay implementation before this setting has an effect.
        return all(results)
