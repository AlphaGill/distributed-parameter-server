import grpc
import parameter_server_pb2
import parameter_server_pb2_grpc
from task import Task
from multiserver import ownership

class Client:

    def __init__(self, address):
        self.channel = grpc.insecure_channel(address)
        self.stub = parameter_server_pb2_grpc.ParameterServerStub(self.channel)

    def Push(self,  listofGradients, listofKeys=None, keyRange=None):
        if keyRange is not None and listofKeys is not None:
            raise ValueError("Provide either keys or a range, not both")
        self.channel = grpc.insecure_channel(self.rightPort(listofKeys))
        self.stub = parameter_server_pb2_grpc.ParameterServerStub(self.channel)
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
        future_list = []
        if keyRange is not None:
            route_list = self.rightPortRange(keyRange)
            print("Routes:", route_list)
            for key in route_list:
                self.channel = grpc.insecure_channel(route_list[key])
                self.stub = parameter_server_pb2_grpc.ParameterServerStub(self.channel)
                request = parameter_server_pb2.PullRequest(range=parameter_server_pb2.Range(start=key[0], end=key[-1] + 1))
                future = self.stub.Pull.future(request)
                future_list.append(future)
        elif keyValues is not None:
            route_list = self.rightPort(keyValues)
            print("Routes:", route_list)
            for key in route_list:
                self.channel = grpc.insecure_channel(route_list[key])
                self.stub = parameter_server_pb2_grpc.ParameterServerStub(self.channel)
                request = parameter_server_pb2.PullRequest(keys=key)
                future = self.stub.Pull.future(request)
                future_list.append(future)
        else:
            raise ValueError("You must provide either keys or a key range.")
        print("Futures:", len(future_list))
        return Task(future_list)

    def RegisterRule(self, rule):
        request = parameter_server_pb2.CustomRequest(rule=rule)
        response = self.stub.RegisterRule(request)
        if not response.success:
            raise ValueError(f"Not a recognised rule:  {rule}")
        
        return response

    def rightPort(self, listofkeys):
        route_list = {}
        for i in range(0, len(listofkeys)):
            for keyrange in ownership:
                if keyrange[0] <= listofkeys[i] and listofkeys[i] < keyrange[1]:
                    route_list[listofkeys[i]] = ownership[keyrange]

        finalRoute = {}
        for key, route in route_list.items():
            keys = tuple(k for k in route_list if route_list[k] == route)
            finalRoute[keys] = route
        return finalRoute

    def rightPortRange(self, the_range):
        route_list = {}
        for i in range(the_range[0], the_range[1]):
            for keyrange in ownership:
                if keyrange[0] <= i and i < keyrange[1]:
                    route_list[i] = ownership[keyrange]

        finalRoute = {}
        for key, route in route_list.items():
            keys = tuple(k for k in route_list if route_list[k] == route)
            finalRoute[keys] = route
        return finalRoute

if __name__ == "__main__":
    client_test = Client("localhost:8002")
    #print(client_test.Pull(keyValues=[10]).wait())
    print(client_test.Pull(keyRange=[10, 21]).wait())