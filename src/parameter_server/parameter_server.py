import grpc
import parameter_server_pb2
import parameter_server_pb2_grpc
import storage
import threading
from concurrent import futures
from custom_rule import Custom_rule
import sys
from range_clocks import RangeClocks, min_clock
import communication

class ParameterServerServicer(parameter_server_pb2_grpc.ParameterServerServicer):
    def __init__(self, storage, custom_rule, owned_range=None):
        self.storage = storage
        self.custom_rule = custom_rule
        self.owned_range = owned_range # (start, end) this server owns (None means it owns every key)
        self.clocks = RangeClocks(*(owned_range or (0, 2**63 - 1))) # vector clocks, starting as one clock for the whole partition
        self.key_cache = {} # Cached key lists, maps signature to keys lists
        self.submitted = set() # handles of every task submitted so far
        self.completed = {} # handles of tasks that have finished; True if it succeeded, False if it failed
        self.handles_cond = threading.Condition() # guards submitted and completed tasks and wakes waiting tasks

    # Reject a request that touches keys outside this server's range with
    # the NOT_OWNER error
    def check_owner(self, request, context):
        if self.owned_range is None or context is None:
            return
        start, end = self.owned_range
        if request.HasField("range"):
            owned = start <= request.range.start and request.range.end <= end
        else:
            owned = all(start <= key < end for key in request.keys)
        if not owned:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, "NOT_OWNER")


    # The (start, end) key spans a request touches: its range, or one span per key
    def spans(self, request):
        if request.HasField("range"):
            return [(request.range.start, request.range.end)]
        return [(key, key + 1) for key in request.keys]


    # Caches new key lists and their signatures, or refills empty key lists 
    # from the server's cache if only the the signature is sent.
    def restore_keys(self, request, context):
        if request.key_sig == 0:
            return
        if request.keys:
            # first time we see this key list, so cache it
            self.key_cache[request.key_sig] = list(request.keys)
        elif request.key_sig in self.key_cache:
            # key list is already in cache
            request.keys.extend(self.key_cache[request.key_sig])
        else:
            # Signature is unknown and no key list included - reject request so
            # worker resends it with the full key list.
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, "UNKNOWN_KEYS")
    
    def Push(self, request, context):

        self.restore_keys(request, context)
        self.check_owner(request, context)


        # unpack gradients that were sent compressed
        if request.packed_gradients:
            for row in communication.unpack_gradients(request.packed_gradients, self.storage.width):
                request.gradients.add(values=row)

        the_gradients = []
        for vector in request.gradients:
            the_gradients.append([list(vector.values)])

        for gradient in the_gradients:
            if len(gradient[0]) != self.storage.width:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"Each gradient length needs to be length {self.storage.width}")

        if request.HasField("range"):
            length = request.range.end - request.range.start
            if length != len(the_gradients):
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Gradient and range length mismatch")
            result = self.storage.range_update([request.range.start, request.range.end], the_gradients)
        else:
            length = len(request.keys)
            if length != len(the_gradients):
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Gradient and key length mismatch")
            result = self.storage.multi_key_update(request.keys, the_gradients)
        
        # record this push in the vector clocks and send the resulting clock back
        clock = min_clock([self.clocks.update(request.worker_id, start, end) for start, end in self.spans(request)])
        return parameter_server_pb2.PushResponse(success=True, clock=clock)

    def Pull(self, request, context):

        self.restore_keys(request, context)
        self.check_owner(request, context)

        with self.storage.lock:
            if request.HasField("range"):
                results = self.storage.getrangeofKeys([request.range.start, request.range.end])
            else:
                results = self.storage.getValueKeys(request.keys)

            the_vector = []
            for result in results:
                the_vector.append(parameter_server_pb2.Vector(values=result))
            
            # attach the current vector clock of the pulled keys
            clock = min_clock([self.clocks.clock_for(start, end) for start, end in self.spans(request)])
            return parameter_server_pb2.PullResponse(values=the_vector, clock=clock)

    def RegisterRule(self, request, context):
        if request.rule == "sgd":
            self.storage.rule = None
        elif request.rule == "add":
            self.storage.rule = self.custom_rule.add
        elif request.rule == "multiply":
            self.storage.rule = self.custom_rule.multiply
        else:
            return parameter_server_pb2.CustomResponse(success=False)
        return parameter_server_pb2.CustomResponse(success=True)

    def SubmitTask(self, request, context):

        # reject tasks whose keys this server does not own
        operation = request.push if request.WhichOneof("op") == "push" else request.pull
        self.restore_keys(operation, context)
        self.check_owner(operation, context)

        with self.handles_cond:

            # reject handles that were already submitted
            if request.handle in self.submitted:
                return parameter_server_pb2.TaskResponse(success = False)

            # reject dependencies on handles not submitted yet
            if any(d not in self.submitted for d in request.depends_on):
                return parameter_server_pb2.TaskResponse(success = False)

            # otherwise accept new task
            self.submitted.add(request.handle)

        # run task in the background so SubmitTask returns immediately, allowing
        # workers to send dependent tasks straight away
        threading.Thread(target=self._run_task, args=(request,), daemon=True).start()
        return parameter_server_pb2.TaskResponse(success = True)

    def _run_task(self, request):
        with self.handles_cond:
            # make task sleep until all its dependencies are complete
            self.handles_cond.wait_for(
                lambda: all(d in self.completed for d in request.depends_on)
            )

            # if a dependency failed, skip this task and record it as failed as well
            if not all(self.completed[d] for d in request.depends_on):
                self.completed[request.handle] = False
                self.handles_cond.notify_all()
                return

        succeeded = False
        try:
            # execute the requested task
            if request.WhichOneof("op") == "push":
                self.Push(request.push, None)
            else:
                self.Pull(request.pull, None)
            succeeded = True
        finally:
            # record task outcome and wake any tasks waiting on this one
            with self.handles_cond:
                self.completed[request.handle] = succeeded
                self.handles_cond.notify_all()

    def WaitTask(self, request, context):
        with self.handles_cond:
            # reject unknown handles (they would block forever)
            if request.handle not in self.submitted:
                return parameter_server_pb2.TaskResponse(success = False)
            # block until the task has finished
            self.handles_cond.wait_for(lambda: request.handle in self.completed)
            return parameter_server_pb2.TaskResponse(success = self.completed[request.handle])

def serve(owned_range=None, port=8000):
    storage_instance = storage.Storage({10: [13.50, 15.0], 20: [10, 10]}, 2, 0.1)
    the_Custom_rule = Custom_rule(storage_instance)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=5))
    parameter_server_pb2_grpc.add_ParameterServerServicer_to_server(
        ParameterServerServicer(storage_instance, the_Custom_rule, owned_range),
        server
    )
    server.add_insecure_port(f'[::]:{port}')
    server.start()
    server.wait_for_termination()

if __name__ == "__main__":
    port = int(sys.argv[1])
    start = int(sys.argv[2])
    end = int(sys.argv[3])
    serve(owned_range=(start, end), port=port)