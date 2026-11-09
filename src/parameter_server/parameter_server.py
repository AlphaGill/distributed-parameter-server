import grpc
import parameter_server_pb2
import parameter_server_pb2_grpc
import storage
import threading
import signal
import sys
from concurrent import futures

class ParameterServerServicer(parameter_server_pb2_grpc.ParameterServerServicer):
    def __init__(self, storage):
        self.storage = storage
        self.submitted = set() # handles of every task submitted so far
        self.completed = {} # handles of tasks that have finished; True if it succeeded, False if it failed
        self.handles_cond = threading.Condition() # guards submitted and completed tasks and wakes waiting tasks

    def Push(self, request, context):
        the_gradients = []
        for vector in request.gradients:
            the_gradients.append([list(vector.values)])
        if request.HasField("range"):
            result = self.storage.range_update([request.range.start, request.range.end], the_gradients)
        else:
            result = self.storage.multi_key_update(request.keys, the_gradients)
        return parameter_server_pb2.PushResponse(success=True)

    def Pull(self, request, context):
        if request.HasField("range"):
            results = self.storage.getrangeofKeys([request.range.start, request.range.end])
        else:
            results = self.storage.getValueKeys(request.keys)
        
        the_vector = []
        for result in results:
            the_vector.append(parameter_server_pb2.Vector(values=result))
        return parameter_server_pb2.PullResponse(values=the_vector)

    def SubmitTask(self, request, context):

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

def serve(port=8000):
    storage_instance = storage.Storage({}, 2, 0.1)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=5))
    parameter_server_pb2_grpc.add_ParameterServerServicer_to_server(ParameterServerServicer(storage_instance), server)
    server.add_insecure_port(f'[::]:{port}')
    server.start()

    # SIGTERM = graceful leave (remove_server): finish in-flight RPCs, then exit.
    # SIGKILL (kill_server) cannot be caught, so that stays abrupt.
    def _graceful_stop(signum, frame):
        server.stop(grace=2)
    signal.signal(signal.SIGTERM, _graceful_stop)

    server.wait_for_termination()

if __name__ == "__main__":
    # optional port argument so the scenario engine can run several servers
    serve(int(sys.argv[1]) if len(sys.argv) > 1 else 8000)