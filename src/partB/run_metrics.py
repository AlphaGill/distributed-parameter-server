# Runs a group of workers against a server that's already running, measures everything
# they do, and writes the results (CSVs plus summary.json) to an output folder.
# It's the quickest way to check the measuring works, and a template for the real
# experiment runs later.
#
# Start the server first:  python src/parameter_server/parameter_server.py
# Then:                    python src/partB/run_metrics.py --workers 4 --iters 50
import argparse
import sys
from pathlib import Path

# The generated gRPC code lives next to the server, so make it importable from here.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "parameter_server"))

import worker
from collector import Collector
from summary import summarize
from worker_manager import WorkerManager


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--addr", default="localhost:8000", help="server address (default: localhost:8000)")
    parser.add_argument("--workers", type=int, default=4, help="number of workers (default: 4)")
    parser.add_argument("--iters", type=int, default=20, help="iterations per worker (default: 20)")
    parser.add_argument("--keys", type=int, default=100, help="number of keys in the dense range (default: 100)")
    parser.add_argument("--out", default="results/b5_demo", help="output folder (default: results/b5_demo)")
    args = parser.parse_args()

    collector = Collector(args.out)
    channel, stub = worker.connect(args.addr)
    with channel:
        # Passing the collector is what switches measuring on: the manager then wraps
        # each worker's stub so every call gets recorded.
        manager = WorkerManager(stub, args.workers, args.keys, "dense", collector=collector)
        ok = manager.run(args.iters)

    # Workers are done, so crunch the numbers and write everything out in one go.
    summary = summarize(collector)
    for path in collector.write_all(summary):
        print("wrote", path)
    print("all workers succeeded" if ok else "some workers FAILED")
    print("throughput (pushes/s):", summary["throughput_pushes_per_s"])
    print("push latency ms:", summary["push_latency_ms"], " pull latency ms:", summary["pull_latency_ms"])


if __name__ == "__main__":
    main()
