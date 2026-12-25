import time

import grpc


# A stand-in for the parameter server stub that quietly measures every call going through it.

# Workers never talk to the server directly: worker.pull() and worker.push() just call
# stub.Pull(...) and stub.Push(...). So if we hand a worker one of these instead of the real
# stub, every request passes through here first. We time it, count the bytes in each
# direction, note whether it worked, and log a row in the Collector, then pass the result
# (or the error) straight back. The worker code doesn't change at all and can't tell the
# difference.

# Each worker gets its own MeteredStub, because it keeps track of which worker it belongs
# to and which round that worker is on.

# We don't need the worker to tell us where a round starts and ends: a worker always does
# pull -> compute -> push, so the first call after a successful push must be the start of
# the next round, and a successful push closes the current one.
class MeteredStub:

    def __init__(self, stub, collector, worker_id):
        # The real stub doing the actual work. If a worker reconnects (say, after a server
        # was killed), swap this for the new stub rather than making a new MeteredStub,
        # so the round and retry counts carry on where they left off.
        self.stub = stub
        self.collector = collector
        self.worker_id = worker_id
        self.iteration = 0              # becomes 1 when the first round starts
        self.in_iteration = False
        self.t_start = None
        self.attempts = {}              # how many times each op has been tried this round

    def Pull(self, request):
        return self._call("pull", self.stub.Pull, request)

    def Push(self, request):
        return self._call("push", self.stub.Push, request)

    # A new round has started: remember when, and reset the retry counters.
    def _begin_iteration(self):
        self.iteration += 1
        self.in_iteration = True
        self.t_start = time.time_ns()
        self.attempts = {"pull": 0, "push": 0}

    # The round's push went through, so log how long the whole round took.
    def _end_iteration(self):
        self.collector.add("iterations", {
            "worker": self.worker_id,
            "iteration": self.iteration,
            "t_start": self.t_start,
            "t_end": time.time_ns(),
            # How out of date the weights were that this round worked on. We can only work
            # this out once the server sends its vector clock back with each pull.
            "staleness": "",  # Reserved for staleness experiments
        })
        self.in_iteration = False

    # Does the real call and logs one row about it, whatever happens.
    def _call(self, op, method, request):
        if not self.in_iteration:
            self._begin_iteration()
        # If this op was already tried this round, the earlier attempt failed, so this is a retry.
        retries = self.attempts[op]
        self.attempts[op] += 1

        status = "OK"
        response = None
        # perf_counter only ever moves forward, so it's the right clock for measuring how
        # long something took (the wall clock can jump if the system time is adjusted).
        start = time.perf_counter_ns()
        try:
            response = method(request)
            # The server answered but said no to the push; count it as a failure.
            if op == "push" and not response.success:
                status = "NOT_ACKED"
            return response
        except grpc.RpcError as e:
            # Server down, message dropped by the scenario engine, wrong server, and so on.
            # We note what kind of failure it was, then re-raise so the worker still
            # sees the error and can retry exactly as it would without us.
            status = e.code().name if hasattr(e, "code") else "RPC_ERROR"
            raise
        except Exception as e:
            status = type(e).__name__
            raise
        finally:
            # This runs for successes and failures alike. Failed calls need a row too:
            # they're how a server crash shows up as a dip in throughput afterwards.
            latency_ms = (time.perf_counter_ns() - start) / 1e6
            self.collector.add("ops", {
                # When the call finished, on the wall clock. The scenario engine stamps its
                # events with the same clock, which is what lets the summary line a crash
                # up against the throughput around it.
                "ts_ns": time.time_ns(),
                "worker": self.worker_id,
                "iteration": self.iteration,
                "op": op,
                "n_keys": count_keys(request),
                # Size of the message as protobuf encodes it. The communication experiments
                # count bytes the same way, so the numbers can be compared directly.
                "bytes_out": request.ByteSize(),
                "bytes_in": response.ByteSize() if response is not None else 0,
                "latency_ms": round(latency_ms, 3),
                "status": status,
                "retries": retries,
            })
            if op == "push" and status == "OK":
                self._end_iteration()


# How many keys a request covers: a range [start, end) holds end - start keys,
# otherwise it's just the length of the explicit key list.
def count_keys(request):
    if request.HasField("range"):
        return request.range.end - request.range.start
    return len(request.keys)
