from client import Client
client = Client("localhost:8000")
keys = [1000]
client.RegisterRule("sgd")
for i in range(0,5):
    request_pull = client.Pull(keyValues=keys)
    async_wait = request_pull.wait()
    values = list(async_wait.values[0].values)
    gradients = []
    for j in range(0, len(values)):
        gradients.append(values[j] - 1)
    request_push = client.Push([gradients], keyRange=None, listofKeys=keys)
    async_wait_push = request_push.wait()
    print("Iteration ", i, ":", values)
