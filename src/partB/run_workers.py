# run workers against the server and check the results against the formula in oracle.py.
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "parameter_server"))

import oracle
import worker

LR = 0.1 


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--addr", default="localhost:8000", help="server address (default: localhost:8000)")
    parser.add_argument("--workers", type=int, default=1, help="number of workers m (default: 1)")
    parser.add_argument("--iters", type=int, default=10, help="number of rounds (default: 10)")
    parser.add_argument("--start_key", type=int, default=0, help="the starting key to pull and push (default: 0)")
    parser.add_argument("--end_key", type=int, default=3, help="the ending key to pull and push (default: 3)")
    args = parser.parse_args()
    start, end = args.start_key, args.end_key

    # find the server and get a stub from the grpc code (exits if no server)
    channel, stub = worker.connect(args.addr)
    with channel:
        weights = worker.pull(stub, start, end)

        width = len(weights[0])  # floats per key, set by the server
        target = oracle.make_target(end - start, width)
        start_distance = oracle.distance(weights, target)

        print("round   measured       expected       match")

        all_match = True
        for t in range(1, args.iters + 1):
            # every worker pulls the current weights
            pulled = [worker.pull(stub, start, end) for _ in range(args.workers)]

            # every worker pushes g = w - w*
            for w in pulled:
                worker.push(stub, start, end, oracle.gradient(w, target))

            # measure and compare with the formula (allowing for tiny floating-point rounding)
            measured = oracle.distance(worker.pull(stub, start, end), target)
            expected = oracle.expected_distance(start_distance, LR, args.workers, t)
            match = math.isclose(measured, expected, rel_tol=1e-9, abs_tol=1e-12)
            all_match = all_match and match
            print(f"{t:5}   {measured:.6e}   {expected:.6e}   {'yes' if match else 'NO'}")

    print("PASS" if all_match else "FAIL")


if __name__ == "__main__":
    main()
