# Worker-side code for optimisations D1-D3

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