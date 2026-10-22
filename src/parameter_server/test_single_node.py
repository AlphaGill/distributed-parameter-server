""" 
Single-node tests for the parameter server (task A4); run from the the_parameter_server folder with:
python -m unittest discover -s src/parameter_server -p "test_*.py" -v
"""

import threading
import time
import unittest
from unittest import mock

import parameter_server_pb2 as pb
import parameter_server
import storage

LEARNING_RATE = 0.1
WIDTH = 2

### Helper methods ###

# Create a fresh servicer and storage
def make_servicer(initial = None):
    store = storage.Storage(dict(initial or {}), WIDTH, LEARNING_RATE)
    return parameter_server.ParameterServerServicer(store), store

# Push gradients for specific keys
def push_keys(keys, grads):
    return pb.PushRequest(keys = keys, gradients = [pb.Vector(values = g) for g in grads])

# Push gradients in the range [start, end)
def push_range(start, end, grads):
    return pb.PushRequest(range = pb.Range(start = start, end = end),
                          gradients = [pb.Vector(values = g) for g in grads])

# Pull and flatten weights
def pull_values(servicer, request):
    return [list(v.values) for v in servicer.Pull(request, None).values]

# Push task for one key with a fixed gradient and dependencies `deps` 
def task(handle, key, deps=()):
    return pb.TaskRequest(handle = handle, depends_on = list(deps),
                          push = push_keys([key], [[1.0, 1.0]]))

# Run callables on separate threads and release them simultaneously
# using a barrier so they run concurrently 
def run_concurrently(jobs):
    barrier = threading.Barrier(len(jobs))

    def worker(job):
        barrier.wait()
        job()

    threads = [threading.Thread(target=worker, args=(j,)) for j in jobs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

### Concurrent pushes aggregate ###

class ConcurrentPushTest(unittest.TestCase):
    def test_concurrent_pushes_to_one_key_are_all_applied(self):
        servicer, store = make_servicer()
        n = 50

        # Every push subtracts lr * grad, so after n pushes the value must be -lr * n * grad 
        # (Key 7 starts at zero since the storage is empty)
        jobs = [lambda: servicer.Push(push_keys([7], [[1.0, 2.0]]), None)
                for _ in range(n)]
        run_concurrently(jobs)

        expected = [-LEARNING_RATE * n * 1.0, -LEARNING_RATE * n * 2.0]
        for got, want in zip(store.getValue(7), expected):
            self.assertAlmostEqual(got, want, places=6)

    def test_concurrent_pushes_to_different_keys_do_not_interfere(self):
        servicer, store = make_servicer()

        # 20 pushes to key 1 and 30 to key 2, all running concurrently
        jobs = ([lambda: servicer.Push(push_keys([1], [[1.0, 1.0]]), None)
                 for _ in range(20)] + 
                 [lambda: servicer.Push(push_keys([2], [[1.0, 1.0]]), None)
                 for _ in range(30)])
        run_concurrently(jobs)

        for got in store.getValue(1):
            self.assertAlmostEqual(got, -LEARNING_RATE * 20, places = 6)
        for got in store.getValue(2):
            self.assertAlmostEqual(got, -LEARNING_RATE * 30, places = 6)

### Ranges and key lists agree ###

class RangeVersusKeyTest(unittest.TestCase):
    # Keys 10-12 exist, while key 13 is absent to test "missing key returns zero"

    SEED = {10: [1.0, 2.0], 11: [3.0, 4.0], 12: [5.0, 6.0]}

    def test_pull_range_matches_pull_keys(self):
        servicer, _ = make_servicer(self.SEED)
        # Range [10, 14) means keys 10, 11, 12 and 13
        by_range = pull_values(servicer, 
                               pb.PullRequest(range = pb.Range(start=10, end=14)))
        by_keys = pull_values(servicer,
                              pb.PullRequest(keys = [10, 11, 12, 13]))

        self.assertEqual(by_range, by_keys)
        self.assertEqual(by_range[3], [0.0, 0.0])

    def test_push_range_matches_push_keys(self):
        grads = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]

        # Create two independent servers with identical starting data
        # and update one by range and the other by an explicit key list
        range_servicer, _ = make_servicer(self.SEED)
        keys_servicer, _ = make_servicer(self.SEED)
        range_servicer.Push(push_range(10, 13, grads), None)
        keys_servicer.Push(push_keys([10, 11, 12], grads), None)

        read = pb.PullRequest(keys = [10, 11, 12])
        after_range = pull_values(range_servicer, read)
        after_keys = pull_values(keys_servicer, read)
        self.assertEqual(after_range, after_keys)

        # Assert one hand computed value so test cannot pass if
        # both range and key pushes are wrong the same way.
        # Key 10 should be [1.0 - 0.1*1.0, 2.0 - 0.1*2.0]
        self.assertAlmostEqual(after_range[0][0], 0.9)
        self.assertAlmostEqual(after_range[0][1], 1.8)

### Dependencies are honoured ###

class DependencyTest(unittest.TestCase):
    def test_dependent_task_waits_for_its_dependency(self):
        servicer, _ = make_servicer()

        # Record when a task is started and completed
        order = []

        a_started = threading.Event() # set when task A begins
        release_a = threading.Event() # set to let task A complete

        def fake_push(request, context):
            key = request.keys[0]
            order.append(("start", key))
            if key == 1:
                # Task A started
                a_started.set()
                # Pause task A until the test releases it
                release_a.wait(timeout=5)
            order.append(("end", key))
            return pb.PushResponse(success = True)

        servicer.Push = fake_push

        # Submit task A and task B, with B depending on A
        self.assertTrue(servicer.SubmitTask(task("A", key = 1), None).success)
        self.assertTrue(servicer.SubmitTask(task("B", key = 2, deps = ["A"]), None).success)

        # Verify task A has started
        self.assertTrue(a_started.wait(timeout=5))

        # Give task B a chance to run early and break dependencies
        time.sleep(0.2)

        # Verify task B is still waiting for task A
        self.assertNotIn(("start", 2), order)

        # Allow task A to complete
        release_a.set()

        # Wait for task B to complete as well
        self.assertTrue(servicer.WaitTask(pb.WaitRequest(handle="B"), None).success)

        # Verify task B waited for task A to complete before starting
        self.assertLess(order.index(("end", 1)), order.index(("start", 2)))

    def test_failed_dependency_skips_dependent_task(self):
        servicer, _ = make_servicer()

        # Track attempted tasks
        ran = []

        def fake_push(request, context):
            key = request.keys[0]
            ran.append(key)
            if key == 1:
                raise RuntimeError("task A fails on purpose")

            return pb.PushResponse(success = True)

        servicer.Push = fake_push

        # Silence failing task's exception
        with mock.patch.object(threading, "excepthook"):

            # Submit task A and its dependent B
            servicer.SubmitTask(task("A", key = 1), None)
            servicer.SubmitTask(task("B", key = 2, deps = ["A"]), None)

            # Assert task A fails
            self.assertFalse(servicer.WaitTask(pb.WaitRequest(handle = "A"),
                                               None).success)
            # Assert task B that depends on A also fails
            self.assertFalse(servicer.WaitTask(pb.WaitRequest(handle = "B"),
                                               None).success)
            # Assert task B was never attempted
            self.assertEqual(ran, [1])

    def test_invalid_submissions_are_rejected(self):
        servicer, _ = make_servicer()
        self.assertTrue(servicer.SubmitTask(task("A", key=1), None).success)

        # Reusing a handle is rejected
        self.assertFalse(servicer.SubmitTask(task("A", key=1), None).success)

        # Depending on a handle that was never submitted is rejected
        self.assertFalse(servicer.SubmitTask(task("B", key=2, deps=["nope"]), None).success)

        # Waiting on a handle that was never submitted returns False, not a hang
        self.assertFalse(servicer.WaitTask(pb.WaitRequest(handle="nope"), None).success)

if __name__ == "__main__":
    unittest.main()
    