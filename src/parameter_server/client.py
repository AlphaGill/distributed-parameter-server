import grpc
import parameter_server_pb2
import parameter_server_pb2_grpc
from task import Task
import server_manager_pb2_grpc
from map_cache import MapCache

class Client:

    def __init__(self, address):
        self.channel = grpc.insecure_channel(address)
        self.stub = parameter_server_pb2_grpc.ParameterServerStub(self.channel)
        self.manager_channel = grpc.insecure_channel("localhost:9000")
        self.manager_stub = server_manager_pb2_grpc.ServerManagerStub(self.manager_channel)
        self.map_cache = MapCache(self.manager_stub)

    def Push(self,  listofGradients, listofKeys=None, keyRange=None):
        if keyRange is not None and listofKeys is not None:
            raise ValueError("Provide either keys or a range, not both")
        list_ofGradients = []
        future_list = []
        if listofKeys is not None:
            if len(listofKeys) != len(listofGradients):
                raise ValueError("Number of keys must match number of gradients.")
        if keyRange is not None:
            if keyRange[1] - keyRange[0] != len(listofGradients):
                raise ValueError("Number of gradients must match range size.")
        for gradient in listofGradients:
            list_ofGradients.append(parameter_server_pb2.Vector(values=gradient))
        if keyRange is not None:
            route_list = self.rightPortRange(keyRange)
            print("Routes:", route_list)
            for key in route_list:
                start_index = key[0] - keyRange[0]
                end_index = key[-1] - keyRange[0] + 1
                server_gradients = list_ofGradients[start_index:end_index]
                self.channel = grpc.insecure_channel(route_list[key])
                self.stub = parameter_server_pb2_grpc.ParameterServerStub(self.channel)
                request = parameter_server_pb2.PushRequest(range=parameter_server_pb2.Range(start=key[0], end=key[-1] + 1), gradients=server_gradients)
                future = self.stub.Push.future(request)
                future_list.append(future)
        elif listofKeys is not None:
            route_list = self.rightPort(listofKeys)
            print("Routes:", route_list)
            for key in route_list:
                server_gradients = []
                for k in key:
                    index = listofKeys.index(k)
                    server_gradients.append(list_ofGradients[index])
                self.channel = grpc.insecure_channel(route_list[key])
                self.stub = parameter_server_pb2_grpc.ParameterServerStub(self.channel)
                request = parameter_server_pb2.PushRequest(keys=key, gradients=server_gradients)
                future = self.stub.Push.future(request)
                future_list.append(future)

        else:
            raise ValueError("You must provide either keys or a key range.")

        print("Futures:", len(future_list))
        return Task(future_list)

    def Pull(self, keyValues=None, keyRange=None):
        if keyRange is not None and keyValues is not None:
            raise ValueError("Provide either keys or a range, not both")
        future_list = []
        result_keys = []
        if keyRange is not None:
            route_list = self.rightPortRange(keyRange)
            print("Routes:", route_list)
            for key in route_list:
                result_keys.extend(key)
                self.channel = grpc.insecure_channel(route_list[key])
                self.stub = parameter_server_pb2_grpc.ParameterServerStub(self.channel)
                request = parameter_server_pb2.PullRequest(range=parameter_server_pb2.Range(start=key[0], end=key[-1] + 1))
                future = self.stub.Pull.future(request)
                future_list.append(future)
        elif keyValues is not None:
            route_list = self.rightPort(keyValues)
            print("Routes:", route_list)
            for key in route_list:
                result_keys.extend(key)
                self.channel = grpc.insecure_channel(route_list[key])
                self.stub = parameter_server_pb2_grpc.ParameterServerStub(self.channel)
                request = parameter_server_pb2.PullRequest(keys=key)
                future = self.stub.Pull.future(request)
                future_list.append(future)
        else:
            raise ValueError("You must provide either keys or a key range.")
        if keyValues is not None:
            original_keys = list(keyValues)
        else:
            original_keys = list(range(keyRange[0], keyRange[1]))
        return Task(future_list, original_keys=original_keys, result_keys=result_keys)

    def RegisterRule(self, rule):
        request = parameter_server_pb2.CustomRequest(rule=rule)
        response = self.stub.RegisterRule(request)
        if not response.success:
            raise ValueError(f"Not a recognised rule:  {rule}")
        
        return response

    def rightPort(self, listofkeys):
        route_list = {}
        manager_map = self.map_cache.get()
        for i in range(0, len(listofkeys)):
            for server_id, keyrange in manager_map.items():
                if keyrange[0] <= listofkeys[i] and listofkeys[i] < keyrange[1]:
                    route_list[listofkeys[i]] = f'localhost:{8000+server_id}'

        finalRoute = {}
        for key, route in route_list.items():
            keys = tuple(k for k in route_list if route_list[k] == route)
            finalRoute[keys] = route
        return finalRoute

    def rightPortRange(self, the_range):
        route_list = {}
        manager_map = self.map_cache.get()
        for i in range(the_range[0], the_range[1]):
            for server_id, keyrange in manager_map.items():
                if keyrange[0] <= i and i < keyrange[1]:
                    route_list[i] = f'localhost:{8000+server_id}'

        finalRoute = {}
        for key, route in route_list.items():
            keys = tuple(k for k in route_list if route_list[k] == route)
            finalRoute[keys] = route
        return finalRoute

if __name__ == "__main__":
    client_test = Client("localhost:8002")
    print(client_test.Push(
    listofGradients=[[1, 2], [3, 4]],
    listofKeys=[10, 1000]).wait())