import grpc
import parameter_server_pb2
import parameter_server_pb2_grpc
import storage
from concurrent import futures
from custom_rule import Custom_rule

class ParameterServerServicer(parameter_server_pb2_grpc.ParameterServerServicer):
    def __init__(self, storage, custom_rule):
        self.storage = storage
        self.custom_rule = custom_rule

    def Push(self, request, context):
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
        return parameter_server_pb2.PushResponse(success=True)

    def Pull(self, request, context):
        with self.storage.lock:
            if request.HasField("range"):
                results = self.storage.getrangeofKeys([request.range.start, request.range.end])
            else:
                results = self.storage.getValueKeys(request.keys)
        
            the_vector = []
            for result in results:
                the_vector.append(parameter_server_pb2.Vector(values=result))
            return parameter_server_pb2.PullResponse(values=the_vector)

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
    

def serve():
    storage_instance = storage.Storage({10: [13.50, 15.0]}, 2, 0.1)
    the_Custom_rule = Custom_rule(storage_instance) 
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=5))
    parameter_server_pb2_grpc.add_ParameterServerServicer_to_server(ParameterServerServicer(storage_instance, the_Custom_rule), server)
    server.add_insecure_port('[::]:8000')
    server.start()
    server.wait_for_termination()

if __name__ == "__main__":
    serve()