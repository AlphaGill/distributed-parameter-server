"""
Task D1-D3 experiments: bytes sent and latency for key caching, value compression and batching.
Run from the the_parameter_server folder with: python src/parameter_server/comm_experiment.py
"""

import random
import time
from concurrent import futures
import grpc
import parameter_server_pb2 as pb
import parameter_server_pb2_grpc as pb_grpc
import parameter_server
import storage
import communication

WIDTH = 2 # value_width
KEY_SPACE = 1000000 # possible key IDs (so max 1000000 x 2 parameters total)
CACHED_KEYS = 300 # keys exchanged every iteration in the key caching experiment
ITERATIONS = 50 # iterations in the key caching experiment
RANGE_SIZE = 500 # keys per push in the compression experiment
PUSHES = 20 # pushes in the compression experiment
SINGLE_PUSHES = 1000 # one-key pushes in the batching experiment

random.seed(0)

# Wraps a client stub and counts what the worker sends and receives
class MeteredStub:
    def __init__(self, stub):
        self.stub = stub
        self.bytes_out = 0
        self.bytes_in = 0
        self.calls = 0

    def call(self, method, request):
        self.bytes_out += request.ByteSize()
        self.calls += 1
        response = method(request)
        self.bytes_in += response.ByteSize()
        return response

    def Push(self, request):
        return self.call(self.stub.Push, request)

    def Pull(self, request):
        return self.call(self.stub.Pull, request)

# Run workload(stub) to get (bytes out, calls, seconds, final weights)
def run(workload):
    store = storage.Storage({}, WIDTH, 0.1)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    pb_grpc.add_ParameterServerServicer_to_server(parameter_server.ParameterServerServicer(store, None), server)
    port = server.add_insecure_port("localhost:0")
    server.start()
    stub = pb_grpc.ParameterServerStub(grpc.insecure_channel(f"localhost:{port}"))
    stub.Pull(pb.PullRequest(keys=[0])) # warm up the connection so it is not counted
    metered = MeteredStub(stub)
    start = time.perf_counter()
    workload(metered)
    seconds = time.perf_counter() - start
    server.stop(0)
    return metered.bytes_out, metered.calls, seconds, store.storage

# Print baseline against optimised: B_saving = 1 - B_optimised / B_baseline
def report(title, baseline, optimised):
    print(title)
    for name, (bytes_out, calls, seconds, _) in (("baseline", baseline), ("optimised", optimised)):
        print(f"  {name:10s} {bytes_out:>10d} bytes  {calls:>5d} calls  {seconds * 1000:>8.1f} ms")
    saving = 1 - optimised[0] / baseline[0]
    print(f"  byte saving {saving:.1%}, time change {optimised[2] / baseline[2] - 1:+.1%}, same weights: {baseline[3] == optimised[3]}")

# 1. Key caching: a worker pulls and pushes the same keys every iteration (so cache can be used on both push and pull requests)
keys = sorted(random.sample(range(KEY_SPACE), CACHED_KEYS))
grads = [[0.01, 0.02] for _ in keys]

def key_caching(use_cache):
    def workload(stub):
        cache = communication.KeyCache() if use_cache else None
        for _ in range(ITERATIONS):
            communication.call_with_retry(stub.Pull, lambda: communication.make_pull(keys, cache), cache)
            communication.call_with_retry(stub.Push, lambda: communication.make_push(grads, keys=keys, cache=cache), cache)
    return workload

report(f"key caching ({ITERATIONS} x pull+push of the same {CACHED_KEYS} keys)", run(key_caching(False)), run(key_caching(True)))

# 2. Value compression: pushes of one key range, with dense vs with sparse (95% zero) gradients
def gradient_sets(zero_fraction):
    return [[[0.0] * WIDTH if random.random() < zero_fraction else [random.uniform(-1, 1) for _ in range(WIDTH)]
             for _ in range(RANGE_SIZE)] for _ in range(PUSHES)]

def compression(gradient_sets, compress):
    def workload(stub):
        for grads in gradient_sets:
            stub.Push(communication.make_push(grads, key_range=(0, RANGE_SIZE), compress=compress))
    return workload

for label, zero_fraction in (("dense", 0.0), ("sparse", 0.95)):
    sets = gradient_sets(zero_fraction)
    report(f"value compression (zlib), {label} gradients", run(compression(sets, False)), run(compression(sets, True)))

# 3. Batching: pushes of one key each, sent one by one (baseline) vs in batches
single_keys = [random.randrange(KEY_SPACE) for _ in range(SINGLE_PUSHES)]

def batching(size):
    def workload(stub):
        batcher = communication.PushBatcher(stub, size=size)
        for key in single_keys:
            batcher.add(key, [0.01, 0.02])
        batcher.flush()
    return workload

def unbatched(stub):
    for key in single_keys:
        stub.Push(communication.make_push([[0.01, 0.02]], keys=[key]))

baseline = run(unbatched)
for size in (10, 50, 200):
    report(f"batching, {size} pushes per message", baseline, run(batching(size)))