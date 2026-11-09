"""
B4: fault and elasticity injection (coursework Section 5.6).

Pieces:
  LinkTable      - shared delay / drop / partition state for links between nodes
  FaultInterceptor - gRPC client interceptor that applies the LinkTable to every RPC
  Cluster        - adapter from Section 5.2: start / kill / add / remove server processes
  WorkerGroup    - emulated workers (threads) that can be killed or added mid-run
  ScenarioEngine - fires scripted events by wall-clock time or slowest-worker iteration
                   and records them for events.csv

Node ids are strings: servers "s0", "s1", ... and workers "w0", "w1", ...
A bare integer target in a scenario (e.g. `target: 2`) is read as s2 / w2.

Scenario events use the Section 5.3 config shape, e.g.
    {"at": {"time_s": 20}, "action": "add_server"}
    {"at": {"iteration": 100}, "action": "kill_server", "target": 2}
    {"at": {"time_s": 5}, "action": "delay_link", "a": "w0", "b": "s0", "ms": 50, "jitter_ms": 10}
    {"at": {"time_s": 5}, "action": "drop_link", "a": "w0", "b": "s0", "p": 0.1}
    {"at": {"time_s": 5}, "action": "partition", "groups": [["w0"], ["s0"]], "duration_s": 2}

Limitations until later parts exist:
  - Until Part C there is no partitioning, so workers talk to the first live server.
    After kill_server they fail over to the next live server, which has its own weights.
  - remove_server stops the process gracefully (SIGTERM), but the range hand-over is Part E.
  - Drops happen before the request is sent, so a dropped push is never applied.
    Dropping the reply instead (applied but not acked) is the harder case for Part F.
"""

import csv
import json
import os
import random
import signal
import subprocess
import sys
import threading
import time

import grpc

import parameter_server_pb2_grpc as pb_grpc
import worker

HERE = os.path.dirname(os.path.abspath(__file__))


def node_id(target, prefix):
    # Accept 2, "2" or "s2" and return the canonical id "s2".
    target = str(target)
    return target if target.startswith(prefix) else f"{prefix}{target}"


### Network faults ###

class InjectedFault(grpc.RpcError):
    """Raised in place of a real RPC when a link drops the message or is partitioned."""

    def __init__(self, details):
        super().__init__(details)
        self._details = details

    def code(self):
        return grpc.StatusCode.UNAVAILABLE

    def details(self):
        return self._details


class LinkTable:
    """Fault state for links between pairs of nodes. Links are undirected."""

    def __init__(self, seed=0):
        self.lock = threading.Lock()
        # seeded so the same config + seed gives the same jitter and drops (Section 5.3)
        self.rng = random.Random(seed)
        self.delays = {}      # frozenset({a, b}) -> (ms, jitter_ms)
        self.drops = {}       # frozenset({a, b}) -> p
        self.partitions = []  # list of (list of sets of node ids, heal time)

    def set_delay(self, a, b, ms, jitter_ms=0):
        with self.lock:
            self.delays[frozenset((a, b))] = (float(ms), float(jitter_ms))

    def set_drop(self, a, b, p):
        if not 0.0 <= p <= 1.0:
            raise ValueError("drop probability p must be in [0, 1]")
        with self.lock:
            self.drops[frozenset((a, b))] = float(p)

    def partition(self, groups, duration_s):
        # Nodes in different groups cannot talk until the partition heals.
        # Nodes not listed in any group are not affected.
        with self.lock:
            self.partitions.append(([set(g) for g in groups], time.monotonic() + duration_s))

    def clear(self, a, b):
        with self.lock:
            self.delays.pop(frozenset((a, b)), None)
            self.drops.pop(frozenset((a, b)), None)

    def _is_partitioned(self, a, b, now):
        # drop partitions that have healed
        self.partitions = [(g, heal) for g, heal in self.partitions if heal > now]
        for groups, _ in self.partitions:
            group_a = next((i for i, g in enumerate(groups) if a in g), None)
            group_b = next((i for i, g in enumerate(groups) if b in g), None)
            if group_a is not None and group_b is not None and group_a != group_b:
                return True
        return False

    def apply(self, a, b):
        """Call before sending a message from a to b. Sleeps for the delay, or raises InjectedFault."""
        key = frozenset((a, b))
        with self.lock:
            if self._is_partitioned(a, b, time.monotonic()):
                raise InjectedFault(f"partition between {a} and {b}")
            p = self.drops.get(key, 0.0)
            if p > 0 and self.rng.random() < p:
                raise InjectedFault(f"dropped message {a}->{b}")
            delay = 0.0
            if key in self.delays:
                ms, jitter = self.delays[key]
                delay = max(0.0, ms + self.rng.uniform(-jitter, jitter)) / 1000.0
        if delay:
            time.sleep(delay)  # sleep outside the lock so other links are not held up


class FaultInterceptor(grpc.UnaryUnaryClientInterceptor):
    """Applies the LinkTable to every unary RPC sent from node `src` to node `dst`."""

    def __init__(self, links, src, dst):
        self.links = links
        self.src = src
        self.dst = dst

    def intercept_unary_unary(self, continuation, client_call_details, request):
        self.links.apply(self.src, self.dst)
        return continuation(client_call_details, request)


### Cluster adapter (Section 5.2) ###

class Cluster:
    """Runs each parameter server as a separate OS process on its own port."""

    def __init__(self, links=None, base_port=8100, startup_timeout_s=10):
        self.links = links or LinkTable()
        self.base_port = base_port
        self.startup_timeout_s = startup_timeout_s
        self.servers = {}  # id -> {"proc": Popen, "port": int}
        self.next_id = 0
        self.lock = threading.Lock()

    def start(self, servers=1):
        return [self.add_server() for _ in range(servers)]

    def add_server(self):
        with self.lock:
            sid = f"s{self.next_id}"
            port = self.base_port + self.next_id
            self.next_id += 1
        proc = subprocess.Popen(
            [sys.executable, os.path.join(HERE, "parameter_server.py"), str(port)],
            cwd=HERE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        # block until the server accepts connections, so "joins under load" is real
        with grpc.insecure_channel(f"localhost:{port}") as channel:
            try:
                grpc.channel_ready_future(channel).result(timeout=self.startup_timeout_s)
            except grpc.FutureTimeoutError:
                proc.kill()
                raise RuntimeError(f"server {sid} did not start on port {port}")
        with self.lock:
            self.servers[sid] = {"proc": proc, "port": port}
        return sid

    def kill(self, sid):
        # abrupt, SIGKILL-style: no chance to finish in-flight requests
        entry = self._pop(sid)
        entry["proc"].send_signal(signal.SIGKILL)
        entry["proc"].wait()

    def remove_server(self, sid, timeout_s=5):
        # graceful: SIGTERM lets the server finish in-flight RPCs (see serve())
        # TODO Part E: hand the server's range over to another server first
        entry = self._pop(sid)
        entry["proc"].terminate()
        try:
            entry["proc"].wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            entry["proc"].kill()
            entry["proc"].wait()

    def link(self, a, b, delay_ms=0, jitter_ms=0, drop_p=0.0):
        self.links.set_delay(a, b, delay_ms, jitter_ms)
        self.links.set_drop(a, b, drop_p)

    def alive_servers(self):
        with self.lock:
            return sorted(self.servers, key=lambda s: int(s[1:]))

    def address(self, sid):
        with self.lock:
            return f"localhost:{self.servers[sid]['port']}"

    def ownership_map(self):
        # TODO Part C: the manager's real map. For now the first live server owns every key.
        alive = self.alive_servers()
        return [((0, 2**63 - 1), alive[0], alive[1:])] if alive else []

    def shutdown(self):
        for sid in self.alive_servers():
            self.kill(sid)

    def _pop(self, sid):
        with self.lock:
            if sid not in self.servers:
                raise KeyError(f"no live server {sid}")
            return self.servers.pop(sid)


### Emulated workers ###

class WorkerGroup:
    """Runs emulated workers as threads so they can be killed and added mid-run."""

    def __init__(self, cluster, start, end, iterations, compute_s=0.0, retry_delay_s=0.05):
        self.cluster = cluster
        self.compute_s = compute_s  # simulated compute time per iteration (B2 will make this lognormal)
        self.start_key = start
        self.end_key = end
        self.iterations = iterations
        self.retry_delay_s = retry_delay_s
        self.workers = {}  # id -> state dict
        self.next_id = 0
        self.lock = threading.Lock()

    def add_worker(self):
        with self.lock:
            wid = f"w{self.next_id}"
            self.next_id += 1
            state = {"iteration": 0, "retries": 0, "killed": False, "done": False,
                     "stop": threading.Event()}
            self.workers[wid] = state
        state["thread"] = threading.Thread(target=self._run, args=(wid, state), daemon=True)
        state["thread"].start()
        return wid

    def kill_worker(self, wid):
        with self.lock:
            if wid not in self.workers or self.workers[wid]["killed"]:
                raise KeyError(f"no live worker {wid}")
            self.workers[wid]["killed"] = True
            self.workers[wid]["stop"].set()

    def slowest_iteration(self):
        # iteration of the slowest live worker; killed workers are ignored
        with self.lock:
            live = [s["iteration"] for s in self.workers.values() if not s["killed"]]
        return min(live) if live else None

    def all_finished(self):
        with self.lock:
            return all(s["done"] or s["killed"] for s in self.workers.values())

    def join(self, timeout=None):
        for state in list(self.workers.values()):
            state["thread"].join(timeout)

    def _stub(self, wid, sid):
        # each worker gets its own channel so link faults can be applied per (worker, server) pair
        channel = grpc.insecure_channel(self.cluster.address(sid))
        channel = grpc.intercept_channel(channel, FaultInterceptor(self.cluster.links, wid, sid))
        return pb_grpc.ParameterServerStub(channel)

    def _run(self, wid, state):
        stop = state["stop"]
        stubs = {}
        for _ in range(self.iterations):
            while not stop.is_set():
                alive = self.cluster.alive_servers()
                if not alive:
                    time.sleep(self.retry_delay_s)
                    continue
                sid = alive[0]
                stub = stubs.setdefault(sid, self._stub(wid, sid))
                try:
                    weights = worker.pull(stub, self.start_key, self.end_key)
                    time.sleep(self.compute_s)
                    grads = worker.compute(weights)
                    if stop.is_set():
                        return  # killed mid-iteration: the push is never sent
                    worker.push(stub, self.start_key, self.end_key, grads)
                    break
                except grpc.RpcError:
                    # server killed, message dropped or link partitioned: retry the iteration
                    state["retries"] += 1
                    stubs.pop(sid, None)
                    time.sleep(self.retry_delay_s)
            if stop.is_set():
                return
            state["iteration"] += 1
        state["done"] = True


### Scenario engine ###

class ScenarioEngine:
    """Fires each scripted event once, when its time or iteration trigger is reached."""

    def __init__(self, events, cluster, workers, poll_s=0.02):
        self.cluster = cluster
        self.workers = workers
        self.poll_s = poll_s
        self.pending = [dict(e) for e in events]
        for e in self.pending:
            at = e.get("at", {})
            if "time_s" not in at and "iteration" not in at:
                raise ValueError(f"event needs at.time_s or at.iteration: {e}")
            if e.get("action") not in self.ACTIONS:
                raise ValueError(f"unknown action {e.get('action')!r}")
        self.records = []  # rows for events.csv
        self._stop = threading.Event()
        self._thread = None
        self._t0 = None

    def start(self):
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join()

    def done(self):
        return not self.pending

    def _due(self, event, elapsed, iteration):
        at = event["at"]
        if "time_s" in at and elapsed >= at["time_s"]:
            return True
        return "iteration" in at and iteration is not None and iteration >= at["iteration"]

    def _loop(self):
        while self.pending and not self._stop.is_set():
            elapsed = time.monotonic() - self._t0
            iteration = self.workers.slowest_iteration()
            for event in [e for e in self.pending if self._due(e, elapsed, iteration)]:
                self.pending.remove(event)
                self.fire(event)
            time.sleep(self.poll_s)

    def fire(self, event):
        action = event["action"]
        args = {k: v for k, v in event.items() if k not in ("at", "action")}
        try:
            outcome = "ok: " + str(self.ACTIONS[action](self, **args))
        except Exception as e:  # record the failure instead of crashing the run
            outcome = f"error: {type(e).__name__}: {e}"
        self.records.append({"ts_ns": time.time_ns(), "action": action,
                             "args": json.dumps(args), "outcome": outcome})
        return outcome

    def write_csv(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["ts_ns", "action", "args", "outcome"])
            writer.writeheader()
            writer.writerows(self.records)

    ## actions (Section 5.6) ##

    def kill_server(self, target):
        sid = node_id(target, "s")
        self.cluster.kill(sid)
        return f"killed {sid}"

    def kill_worker(self, target):
        wid = node_id(target, "w")
        self.workers.kill_worker(wid)
        return f"killed {wid}"

    def add_server(self, count=1):
        return "added " + ",".join(self.cluster.add_server() for _ in range(count))

    def add_worker(self, count=1):
        return "added " + ",".join(self.workers.add_worker() for _ in range(count))

    def remove_server(self, target):
        sid = node_id(target, "s")
        self.cluster.remove_server(sid)
        return f"removed {sid}"

    def delay_link(self, a, b, ms, jitter_ms=0):
        self.cluster.links.set_delay(str(a), str(b), ms, jitter_ms)
        return f"{a}<->{b} delay {ms}+-{jitter_ms}ms"

    def drop_link(self, a, b, p):
        self.cluster.links.set_drop(str(a), str(b), p)
        return f"{a}<->{b} drop p={p}"

    def partition(self, groups, duration_s):
        self.cluster.links.partition([[str(n) for n in g] for g in groups], duration_s)
        return f"partitioned {groups} for {duration_s}s"

    ACTIONS = {
        "kill_server": kill_server,
        "kill_worker": kill_worker,
        "add_server": add_server,
        "add_worker": add_worker,
        "remove_server": remove_server,
        "delay_link": delay_link,
        "drop_link": drop_link,
        "partition": partition,
    }


def load_scenario(path):
    """Read the `scenario:` list from a JSON (or YAML, if PyYAML is installed) experiment config."""
    with open(path) as f:
        if path.endswith((".yaml", ".yml")):
            import yaml
            config = yaml.safe_load(f)
        else:
            config = json.load(f)
    return config.get("scenario", [])


def run(events, servers=1, workers=2, keys=(0, 4), iterations=50, compute_s=0.02, seed=0,
        events_csv=None, timeout_s=60):
    """Start a cluster and workers, play the scenario, and return the event records."""
    cluster = Cluster(LinkTable(seed))
    group = WorkerGroup(cluster, keys[0], keys[1], iterations, compute_s)
    engine = ScenarioEngine(events, cluster, group)
    try:
        cluster.start(servers)
        for _ in range(workers):
            group.add_worker()
        engine.start()
        deadline = time.monotonic() + timeout_s
        # events still pending when the workers finish are never fired
        while time.monotonic() < deadline and not group.all_finished():
            time.sleep(0.05)
    finally:
        engine.stop()
        cluster.shutdown()
    if events_csv:
        engine.write_csv(events_csv)
    return engine.records


if __name__ == "__main__":
    # usage: python scenario.py config.json [events.csv]
    records = run(load_scenario(sys.argv[1]),
                  events_csv=sys.argv[2] if len(sys.argv) > 2 else "results/events.csv")
    for r in records:
        print(r["action"], r["args"], r["outcome"])
