"""
Tests for WorkerManager; run from the the_parameter_server folder with:
python -m unittest discover -s src/partB -p "test_*.py" -v
"""

import time
import unittest
import sys
from pathlib import Path

import grpc

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "parameter_server"))

import parameter_server
import storage
from worker_manager import WorkerManager


class InProcessStub:
    """Calls the servicer directly, like a gRPC stub but with no network."""

    def __init__(self, fail_first=0):
        self.servicer = parameter_server.ParameterServerServicer(storage.Storage({}, 2, 0.1))
        self.fail_first = fail_first  # number of calls that raise UNAVAILABLE first
        self.pushes = 0

    def _maybe_fail(self):
        if self.fail_first > 0:
            self.fail_first -= 1
            raise FakeUnavailable()

    def Pull(self, request):
        self._maybe_fail()
        return self.servicer.Pull(request, None)

    def Push(self, request):
        self._maybe_fail()
        self.pushes += 1
        return self.servicer.Push(request, None)


class FakeUnavailable(grpc.RpcError):
    def code(self):
        return grpc.StatusCode.UNAVAILABLE


class WorkerManagerTests(unittest.TestCase):

    def test_run_blocks_and_every_worker_pushes_every_iteration(self):
        stub = InProcessStub()
        manager = WorkerManager(stub, count=3, param_count=4, mode="dense")
        self.assertTrue(manager.run(iters=5))
        self.assertEqual(stub.pushes, 15)
        self.assertEqual(sorted(manager.workers), ["w0", "w1", "w2"])
        self.assertTrue(all(s["iteration"] == 5 for s in manager.workers.values()))

    def test_invalid_settings_rejected(self):
        with self.assertRaises(ValueError):
            WorkerManager(InProcessStub(), 0, 4, "dense")
        with self.assertRaises(ValueError):
            WorkerManager(InProcessStub(), 1, 4, "nope").run()
        with self.assertRaises(NotImplementedError):
            WorkerManager(InProcessStub(), 1, 4, "skew").run()
        with self.assertRaises(RuntimeError):
            WorkerManager(InProcessStub(), 1, 4, "dense").add_worker()  # before start()

    def test_rpc_failure_fails_without_retries(self):
        manager = WorkerManager(InProcessStub(fail_first=1), 1, 4, "dense")
        self.assertFalse(manager.run(iters=3))
        self.assertIsInstance(manager.workers["w0"]["error"], grpc.RpcError)

    def test_rpc_failure_is_retried(self):
        stub = InProcessStub(fail_first=3)
        manager = WorkerManager(stub, 1, 4, "dense", max_retries=5, retry_delay_s=0)
        self.assertTrue(manager.run(iters=3))
        self.assertEqual(manager.workers["w0"]["retries"], 3)
        self.assertEqual(stub.pushes, 3)

    def test_kill_and_add_worker_mid_run(self):
        stub = InProcessStub()
        manager = WorkerManager(stub, 2, 4, "dense", compute_s=0.01)
        manager.start(iters=50)
        time.sleep(0.1)
        manager.kill_worker("w1")
        new_id = manager.add_worker()
        manager.join(timeout=10)

        self.assertEqual(new_id, "w2")
        self.assertTrue(manager.all_finished())
        self.assertTrue(manager.workers["w1"]["killed"])
        self.assertLess(manager.workers["w1"]["iteration"], 50)
        self.assertEqual(manager.workers["w0"]["iteration"], 50)
        self.assertEqual(manager.workers["w2"]["iteration"], 50)
        with self.assertRaises(KeyError):
            manager.kill_worker("w1")  # already dead

    def test_slowest_iteration_ignores_killed_workers(self):
        manager = WorkerManager(InProcessStub(), 2, 4, "dense", compute_s=0.01)
        manager.start(iters=200)
        manager.kill_worker("w0")
        time.sleep(0.2)
        self.assertGreater(manager.slowest_iteration(), manager.workers["w0"]["iteration"])
        manager.kill_worker("w1")
        self.assertIsNone(manager.slowest_iteration())
        manager.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
