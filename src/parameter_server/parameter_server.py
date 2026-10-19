import grpc
import parameter_server_pb2
import parameter_server_pb2_grpc
import storage
from concurrent import futures

class ParameterServerServicer(parameter_server_pb2_grpc.ParameterServerServicer):
    def __init__(self, storage):
        self.storage = storage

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

def serve():
    storage_instance = storage.Storage({}, 2, 0.1)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=5))
    parameter_server_pb2_grpc.add_ParameterServerServicer_to_server(ParameterServerServicer(storage_instance), server)
    server.add_insecure_port('[::]:8000')
    server.start()
    server.wait_for_termination()

if __name__ == "__main__":
    serve()