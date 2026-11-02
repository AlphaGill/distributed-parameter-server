import grpc
import parameter_server_pb2
import parameter_server_pb2_grpc
from task import Task

class Client:

    def __init__(self, address):
        self.channel = grpc.insecure_channel(address)
        self.stub = parameter_server_pb2_grpc.ParameterServerStub(self.channel)


    def Push(self,  listofGradients, listofKeys=None, keyRange=None):
        if keyRange is not None and listofKeys is not None:
            raise ValueError("Provide either keys or a range, not both")
        
        list_ofGradients = []
        for gradient in listofGradients:
            list_ofGradients.append(parameter_server_pb2.Vector(values=gradient))
        if keyRange is not None:
            request = parameter_server_pb2.PushRequest(range=parameter_server_pb2.Range(start=keyRange[0], end=keyRange[1]), gradients=list_ofGradients)
    
        elif listofKeys is not None:
            request = parameter_server_pb2.PushRequest(keys=listofKeys, gradients=list_ofGradients)

        else:
            raise ValueError("You must provide either keys or a key range.")

        future = self.stub.Push.future(request)
        return Task(future)

    def Pull(self, keyValues=None, keyRange=None):
        if keyRange is not None and keyValues is not None:
            raise ValueError("Provide either keys or a range, not both")
        
        if keyRange is not None:
            request = parameter_server_pb2.PullRequest(range=parameter_server_pb2.Range(start=keyRange[0], end=keyRange[1]))

        elif keyValues is not None:
            request = parameter_server_pb2.PullRequest(keys=keyValues)
        else:
            raise ValueError("You must provide either keys or a key range.")

        future = self.stub.Pull.future(request)
        return Task(future)

    def RegisterRule(self, rule):
        request = parameter_server_pb2.CustomRequest(rule=rule)
        response = self.stub.RegisterRule(request)
        if not response.success:
            raise ValueError(f"Not a recognised rule:  {rule}")
        
        return response
    
if __name__ == "__main__":
    client_test = Client("localhost:8000")
    client_test.RegisterRule("sgd")

    client_test.Push([[1.0, 2.0]], listofKeys=[100]).wait()

    result = client_test.Pull(keyValues=[100]).wait()

    print("The value:", list(result.values[0].values))