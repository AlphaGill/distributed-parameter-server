"""Start two loopback shards, exercise them with four workers, then shut down."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import math

import grpc

import parameter_server_pb2 as pb
import parameter_server_pb2_grpc as rpc
from collector import Collector
from metered_stub import MeteredStub
from parameter_server import ParameterServerServicer
from storage import Storage
from summary import summarize


def shard(stack, start, end):
    pool = stack.enter_context(ThreadPoolExecutor(max_workers=4))
    server = grpc.server(pool)
    service = ParameterServerServicer(Storage({}, 2, 0.1), None, (start, end))
    rpc.add_ParameterServerServicer_to_server(service, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    stack.callback(lambda: server.stop(0).wait())
    channel = stack.enter_context(grpc.insecure_channel(f"127.0.0.1:{port}"))
    grpc.channel_ready_future(channel).result(timeout=5)
    return rpc.ParameterServerStub(channel)


def run():
    collector = Collector()
    with ExitStack() as stack:
        shards = [shard(stack, 0, 10), shard(stack, 10, 20)]

        def worker(worker_id):
            index = worker_id % 2
            stub = MeteredStub(shards[index], collector, worker_id)
            key = index * 10
            for _ in range(25):
                stub.Pull(pb.PullRequest(keys=[key]))
                reply = stub.Push(pb.PushRequest(
                    worker_id=worker_id, keys=[key], gradients=[pb.Vector(values=[1., -1.])]
                ))
                if not reply.success:
                    raise RuntimeError("Update was rejected")

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(worker, range(4)))
        for i, stub in enumerate(shards):
            response = stub.Pull(pb.PullRequest(keys=[10 * i]), timeout=5)
            if not all(math.isclose(v, e) for v, e in zip(response.values[0].values, [-5., 5.], strict=True)):
                raise AssertionError("Lost an update")
        return summarize(collector)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
