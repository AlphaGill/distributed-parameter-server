import sys

import grpc

import parameter_server_pb2 as pb
import parameter_server_pb2_grpc

# connect to the server; exits with a clear message if it isn't running
# returns (channel, stub): close the channel when done, use the stub for pull/push
def connect(addr):
    channel = grpc.insecure_channel(addr)
    try:
        grpc.channel_ready_future(channel).result(timeout=3)
    except grpc.FutureTimeoutError:
        channel.close()
        sys.exit(f"no parameter server at {addr}; start it with: python src/parameter_server/parameter_server.py")
    return channel, parameter_server_pb2_grpc.ParameterServerStub(channel)

# ask the server for the weights in [start, end)
def pull(stub, start, end) -> list[list[float]]:
    response = stub.Pull(pb.PullRequest(range = pb.Range(start = start, end = end)))
    weights = []
    for vector in response.values:
        weights.append(list(vector.values))
    return weights

# compute gradients for the pulled weights
def compute(weights: list[list[float]]) -> list[list[float]]:
    # TODO: compute gradients
    # below is placeholder 
    gradients = []
    for row in weights:
        row_grad = []
        for w in row:
            row_grad.append(w * 0.1)
        gradients.append(row_grad)
    return gradients

# send gradients for [start, end) to the server
def push(stub, start, end, grads: list[list[float]]) -> bool:
    gradients = []
    for row in grads:
        vector = pb.Vector(values=row)
        gradients.append(vector)
    request = pb.PushRequest(range = pb.Range(start = start, end = end), gradients = gradients)
    return stub.Push(request).success

# run rounds of pull, compute, push on [start, end)
# returns False if a push is not acknowledged
def run_worker(stub, start, end, iters) -> bool:
    #TODO: add random sleep if delay is True
    for i in range(iters):
        weights = pull(stub, start, end)
        grads = compute(weights)
        ack = push(stub, start, end, grads)
        print(f"iter {i}: weights={weights} ack={ack}")
        if not ack:
            return False
    return True