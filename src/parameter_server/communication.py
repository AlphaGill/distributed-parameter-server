# Worker-side code for the Part D optimisations: key caching, value compression, batching,
# filtering and request pipelining

import collections
import hashlib
import struct
import zlib
from array import array
import grpc
import parameter_server_pb2 as pb

### Key caching ###

# Short signature of a key list (0 is reserved to mean "no signature")
def key_signature(keys):
    digest = hashlib.sha1(struct.pack(f"<{len(keys)}q", *keys)).digest()
    return int.from_bytes(digest[:8], "little") or 1

# Remembers which key lists the server has already received 
class KeyCache:
    def __init__(self):
        self.sent = set()

    # returns (key list, signature) - the keys are left out once the server has them
    def keys_to_send(self, keys):
        signature = key_signature(keys)
        if signature in self.sent:
            return [], signature
        self.sent.add(signature)
        return keys, signature

# Sends a worker request to the server. If the server doesn't have the key list cached ("UNKNOWN_KEYS"),
# the worker's signature cache is cleared and the request is resent with the full key list.
def call_with_retry(method, build, cache):
    try:
        return method(build())
    except grpc.RpcError as error:
        if cache is None or error.details() != "UNKNOWN_KEYS":
            raise
        cache.sent.clear()
        return method(build())

### Value compression ###

# Turns a 2D list of floats into one flat list of raw 8-byte numbers, then shrinks it with zlib
# to save network bandwidth (keeps exact numbers, does NOT save row length).
def pack_gradients(grads):
    flat = array("d", [value for row in grads for value in row])
    return zlib.compress(flat.tobytes())

# Unzips the bytes back into numbers and cuts them into rows of length `width`.
def unpack_gradients(data, width):
    flat = array("d")
    flat.frombytes(zlib.decompress(data))
    return [list(flat[i:i + width]) for i in range(0, len(flat), width)]

### Building requests ###

# Pull request to fetch weights for `keys`.
# If `cache` is provided, only the signature is sent if the server already has the key list.
def make_pull(keys, cache=None):
    if cache is None:
        return pb.PullRequest(keys=keys)
    keys_to_send, signature = cache.keys_to_send(keys)
    return pb.PullRequest(keys=keys_to_send, key_sig=signature)

# Push `grads` to `keys` or to `key_range` = [start, end).
# Optionally use key caching and/or compression in the push request.
def make_push(grads, keys=None, key_range=None, worker_id=0, cache=None, compress=False):
    request = pb.PushRequest(worker_id=worker_id)
    if key_range is not None:
        request.range.start, request.range.end = key_range
    elif cache is None:
        request.keys.extend(keys)
    else:
        keys_to_send, request.key_sig = cache.keys_to_send(keys)
        request.keys.extend(keys_to_send)
    if compress:
        request.packed_gradients = pack_gradients(grads)
    else:
        for row in grads:
            request.gradients.add(values=row)
    return request

### Batching ###

# Collects single-key pushes and sends them as one Push every `size` keys, instead of one message per key.
class PushBatcher:
    def __init__(self, stub, worker_id=0, size=50):
        self.stub = stub
        self.worker_id = worker_id
        self.size = size
        self.keys = []
        self.grads = []

    def add(self, key, gradient):
        self.keys.append(key)
        self.grads.append(gradient)
        if len(self.keys) >= self.size:
            self.flush()

    # send whatever is waiting
    def flush(self):
        if self.keys:
            self.stub.Push(make_push(self.grads, keys=self.keys, worker_id=self.worker_id))
            self.keys, self.grads = [], []

### Filtering ###

# Only sends keys whose gradient is bigger than threshold
# A gradient that is too small is not thrown away: it is added to that key's "residual" and
# sent later, once the running total passes the threshold.
class GradientFilter:
    def __init__(self, threshold):
        self.threshold = threshold
        self.residual = {} # key -> gradient that has not been sent yet

    # returns (keys, grads) to send, which may be fewer than were given
    def filter(self, keys, grads):
        send_keys, send_grads = [], []
        for key, grad in zip(keys, grads):
            unsent = self.residual.pop(key, [0.0] * len(grad))
            total = [g + u for g, u in zip(grad, unsent)]
            if max(abs(value) for value in total) > self.threshold:
                send_keys.append(key)
                send_grads.append(total)
            else:
                self.residual[key] = total # too small: keep it for next time
        return send_keys, send_grads

    # returns (keys, grads) of every residual still waiting, so nothing is lost at the end
    def flush(self):
        keys, grads = list(self.residual), list(self.residual.values())
        self.residual.clear()
        return keys, grads

### Request pipelining ###

# Keeps up to `depth` requests in flight instead of waiting for each reply before sending the next.
# `send` must start a request without waiting and return a future
# Once `depth` requests are waiting for a reply, submit() first waits for the oldest one.
class Pipeline:
    def __init__(self, send, depth):
        self.send = send
        self.depth = depth
        self.in_flight = collections.deque() # futures of requests still waiting for a reply

    def submit(self, request):
        if len(self.in_flight) >= self.depth:
            self.in_flight.popleft().result()
        future = self.send(request)
        self.in_flight.append(future)
        return future

    # wait for every request still in flight
    def drain(self):
        while self.in_flight:
            self.in_flight.popleft().result()
