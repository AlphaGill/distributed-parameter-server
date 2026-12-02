"""
Tests for the B4 scenario engine; run from the the_parameter_server folder with:
python -m unittest discover -s src/partB -p "test_*.py" -v
"""

import csv
import os
import tempfile
import time
import unittest
import sys
from pathlib import Path

import grpc

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "parameter_server"))

import scenario
from worker_manager import WorkerManager


### Fakes so engine logic can be tested without starting processes ###

class FakeCluster:
    def __init__(self):
        self.links = scenario.LinkTable(seed=1)
        self.calls = []

    def kill(self, sid):
        self.calls.append(("kill", sid))

    def add_server(self):
        self.calls.append(("add_server",))
        return f"s{len(self.calls)}"

    def remove_server(self, sid):
        self.calls.append(("remove_server", sid))


class FakeWorkers:
    def __init__(self):
        self.iteration = 0
        self.calls = []

    def slowest_iteration(self):
        return self.iteration

    def kill_worker(self, wid):
        self.calls.append(("kill_worker", wid))

    def add_worker(self):
        self.calls.append(("add_worker",))
        return "w9"


class LinkTableTests(unittest.TestCase):

    def test_delay_is_applied_both_directions(self):
        links = scenario.LinkTable()
        links.set_delay("w0", "s0", ms=50)
        for a, b in (("w0", "s0"), ("s0", "w0")):
            t = time.monotonic()
            links.apply(a, b)
            self.assertGreaterEqual(time.monotonic() - t, 0.045)

    def test_other_links_unaffected(self):
        links = scenario.LinkTable()
        links.set_delay("w0", "s0", ms=200)
        links.set_drop("w0", "s0", p=1.0)
        t = time.monotonic()
        links.apply("w1", "s0")
        self.assertLess(time.monotonic() - t, 0.05)

    def test_drop_probability(self):
        links = scenario.LinkTable(seed=3)
        links.set_drop("w0", "s0", p=1.0)
        with self.assertRaises(scenario.InjectedFault) as cm:
            links.apply("w0", "s0")
        self.assertEqual(cm.exception.code(), grpc.StatusCode.UNAVAILABLE)

        links.set_drop("w0", "s0", p=0.3)
        drops = 0
        for _ in range(2000):
            try:
                links.apply("w0", "s0")
            except scenario.InjectedFault:
                drops += 1
        self.assertAlmostEqual(drops / 2000, 0.3, delta=0.05)

    def test_same_seed_same_drops(self):
        def pattern(seed):
            links = scenario.LinkTable(seed)
            links.set_drop("a", "b", 0.5)
            out = []
            for _ in range(50):
                try:
                    links.apply("a", "b")
                    out.append(0)
                except scenario.InjectedFault:
                    out.append(1)
            return out
        self.assertEqual(pattern(7), pattern(7))

    def test_partition_isolates_then_heals(self):
        links = scenario.LinkTable()
        links.partition([["w0", "s0"], ["w1"]], duration_s=0.2)
        links.apply("w0", "s0")        # same group: fine
        links.apply("w2", "s0")        # w2 not in any group: fine
        with self.assertRaises(scenario.InjectedFault):
            links.apply("w1", "s0")    # different groups: blocked
        time.sleep(0.25)
        links.apply("w1", "s0")        # healed

    def test_bad_probability_rejected(self):
        with self.assertRaises(ValueError):
            scenario.LinkTable().set_drop("a", "b", 1.5)


class ScenarioEngineTests(unittest.TestCase):

    def test_time_trigger(self):
        cluster, workers = FakeCluster(), FakeWorkers()
        engine = scenario.ScenarioEngine(
            [{"at": {"time_s": 0.1}, "action": "kill_server", "target": 2}], cluster, workers)
        engine.start()
        time.sleep(0.05)
        self.assertEqual(cluster.calls, [])
        time.sleep(0.15)
        engine.stop()
        self.assertEqual(cluster.calls, [("kill", "s2")])

    def test_iteration_trigger_uses_slowest_worker(self):
        cluster, workers = FakeCluster(), FakeWorkers()
        engine = scenario.ScenarioEngine(
            [{"at": {"iteration": 5}, "action": "kill_worker", "target": "w1"}], cluster, workers)
        engine.start()
        workers.iteration = 4
        time.sleep(0.1)
        self.assertEqual(workers.calls, [])
        workers.iteration = 5
        time.sleep(0.1)
        engine.stop()
        self.assertEqual(workers.calls, [("kill_worker", "w1")])

    def test_each_event_fires_once_and_is_logged(self):
        cluster, workers = FakeCluster(), FakeWorkers()
        events = [
            {"at": {"time_s": 0}, "action": "add_server", "count": 2},
            {"at": {"time_s": 0}, "action": "add_worker"},
            {"at": {"time_s": 0}, "action": "remove_server", "target": 0},
            {"at": {"time_s": 0}, "action": "delay_link", "a": "w0", "b": "s0", "ms": 1},
            {"at": {"time_s": 0}, "action": "drop_link", "a": "w0", "b": "s0", "p": 0.0},
            {"at": {"time_s": 0}, "action": "partition", "groups": [["w0"], ["s0"]], "duration_s": 1},
        ]
        engine = scenario.ScenarioEngine(events, cluster, workers)
        engine.start()
        time.sleep(0.1)
        engine.stop()
        self.assertEqual(cluster.calls, [("add_server",), ("add_server",), ("remove_server", "s0")])
        self.assertEqual(workers.calls, [("add_worker",)])
        self.assertEqual([r["action"] for r in engine.records], [e["action"] for e in events])
        self.assertTrue(all(r["outcome"].startswith("ok") for r in engine.records))

        path = os.path.join(tempfile.mkdtemp(), "events.csv")
        engine.write_csv(path)
        with open(path) as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(list(rows[0]), ["ts_ns", "action", "args", "outcome"])
        self.assertEqual(len(rows), len(events))

    def test_failed_action_is_recorded_not_raised(self):
        cluster, workers = FakeCluster(), FakeWorkers()
        engine = scenario.ScenarioEngine([], cluster, workers)
        outcome = engine.fire({"action": "drop_link", "a": "w0", "b": "s0", "p": 2})
        self.assertTrue(outcome.startswith("error"))

    def test_invalid_events_rejected(self):
        with self.assertRaises(ValueError):
            scenario.ScenarioEngine([{"at": {}, "action": "kill_server"}], FakeCluster(), FakeWorkers())
        with self.assertRaises(ValueError):
            scenario.ScenarioEngine([{"at": {"time_s": 1}, "action": "explode"}], FakeCluster(), FakeWorkers())


class LiveClusterTests(unittest.TestCase):
    """Starts real server processes and worker threads."""

    def test_kill_add_and_drop_under_load(self):
        events = [
            {"at": {"iteration": 3}, "action": "drop_link", "a": "w0", "b": "s0", "p": 0.5},
            {"at": {"iteration": 5}, "action": "add_server"},
            {"at": {"iteration": 8}, "action": "kill_server", "target": 0},
            {"at": {"iteration": 10}, "action": "kill_worker", "target": 1},
            {"at": {"iteration": 10}, "action": "add_worker"},
        ]
        cluster = scenario.Cluster(scenario.LinkTable(seed=0), base_port=8700)
        group = WorkerManager(None, 2, 4, "dense", connect=cluster.connect,
                              compute_s=0.05, max_retries=None)
        engine = scenario.ScenarioEngine(events, cluster, group)
        try:
            cluster.start(1)
            group.start(60)
            engine.start()
            deadline = time.monotonic() + 60
            while not group.all_finished() and time.monotonic() < deadline:
                time.sleep(0.05)
        finally:
            engine.stop()
            alive = cluster.alive_servers()
            cluster.shutdown()

        outcomes = {r["action"]: r["outcome"] for r in engine.records}
        self.assertEqual(len(engine.records), len(events), outcomes)
        self.assertTrue(all(o.startswith("ok") for o in outcomes.values()), outcomes)
        self.assertEqual(alive, ["s1"])                         # s0 killed, s1 took over
        self.assertTrue(group.workers["w1"]["killed"])
        self.assertLess(group.workers["w1"]["iteration"], 60)  # killed worker stopped early
        for wid in ("w0", "w2"):                                # survivors finished
            self.assertTrue(group.workers[wid]["ok"], wid)
        self.assertGreater(group.workers["w0"]["retries"], 0)  # drops/kill forced retries

    def test_remove_server_is_graceful(self):
        cluster = scenario.Cluster(base_port=8750)
        try:
            sid = cluster.add_server()
            proc = cluster.servers[sid]["proc"]
            cluster.remove_server(sid)
            # exit via server.stop() returns 0; SIGKILL would give -9
            self.assertNotEqual(proc.returncode, -9)
            self.assertEqual(cluster.alive_servers(), [])
        finally:
            cluster.shutdown()


if __name__ == "__main__":
    unittest.main()
