import argparse
import sys
from pathlib import Path
import grpc

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "parameter_server"))

import parameter_server_pb2_grpc # to talk to the server
import worker # this has pull / compute / push loop from worker.py


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--addr", default="localhost:8000", help="server address (default: localhost:8000)")
    parser.add_argument("--start_key", type=int, default=0, help="the starting key to pull and push (default: 0)")
    parser.add_argument("--end_key", type=int, default=3, help="the ending key to pull and push (default: 3)")
    parser.add_argument("--iters", type=int, default=3, help="number of pull/compute/push rounds (default: 3)")
    args = parser.parse_args()

    with grpc.insecure_channel(args.addr) as channel:
        # try and find server 
        try:
            grpc.channel_ready_future(channel).result(timeout=3)
        except grpc.FutureTimeoutError:
            sys.exit(f"no parameter server at {args.addr}; start it with: python src/parameter_server/parameter_server.py")

        # stub from grpc code 
        stub = parameter_server_pb2_grpc.ParameterServerStub(channel)

        # run_worker on the stub, with start=0, end=args.params, and args.iters rounds
        ok = worker.run_worker(stub, args.start_key, args.end_key, args.iters)

    print("OK" if ok else "FAILED")

if __name__ == "__main__":
    main()
