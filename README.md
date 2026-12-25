# Distributed Parameter Server

A Python and gRPC parameter server for experimenting with concurrent model updates, range sharding and communication costs. Four workers can push gradients and pull model weights while a client wrapper records latency and message sizes.

**With 95% sparse gradients, zlib reduced request payloads by 94.9% and preserved the final weights.** On a local connection compression took slightly longer. The benefit here was fewer bytes sent.

## Run locally

Use Python 3.11 or later in a virtual environment. The demo starts two loopback shards on ephemeral ports, runs 25 pull–push iterations per worker, checks both final weight vectors and shuts down.

```sh
python -m pip install -r requirements.txt
python generate.py
python src/parameter_server/demo.py
python -m unittest discover -s src/parameter_server -v
```

Expect 100 acknowledged pushes and zero failed operations. The two final verification reads are outside the measured workload. Latency and throughput depend on the host.

## Communication experiments

```sh
python src/parameter_server/comm_experiment.py
python src/parameter_server/clock_experiment.py
```

| Workload | Baseline request bytes | With optimisation | Reduction |
| --- | ---: | ---: | ---: |
| 20 dense pushes, zlib | 200,100 | 153,380 | 23.3% |
| 20 sparse pushes, zlib | 200,100 | 10,141 | 94.9% |
| 50 pull–push rounds, repeated keys cached | 390,100 | 302,001 | 22.6% |

The compression runs use a fixed random seed, 500 two-value gradients per push and a 0.95 probability of zeroing each gradient in the sparse case. Counts use serialised protobuf requests and exclude replies and transport overhead. The benchmark compares the resulting parameter dictionaries for equality. It also explores batching, pipelining and lossy filtering.

## Implementation

- [Server and ownership checks](src/parameter_server/parameter_server.py) handle explicit keys, contiguous ranges and update dependencies.
- [Range clocks](src/parameter_server/range_clocks.py) track progress over spans of keys. In the seeded experiment, 2,000 pushes produced 21 clocks for repeated ranges and 3,990 for random individual keys.
- [Metered stub](src/parameter_server/metered_stub.py), [collector](src/parameter_server/collector.py) and [summary](src/parameter_server/summary.py) record attempts under a lock, then calculate push throughput and nearest-rank p50/p99 latency for successful calls.

## Scope and credit

University of Edinburgh distributed systems team project. Aryandeep Singh Gill developed the monitoring layer and integrated it with the worker harness. This edition combines the team's server and communication experiments with that instrumentation and a standalone two-shard demo. Live rebalancing and heartbeat-based failover with two replicas per shard remained design proposals. The RPC endpoints are for trusted local experiments.
