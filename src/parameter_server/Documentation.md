# Parameter Server

This is a parameter server using Python and gRPC. It supports asynchronous Push and Pull requests, sparse keys, key ranges, and different update rules.

## Setup

Install the required packages:

```bash
pip install grpcio grpcio-tools
```

## Running

From the `src/parameter_server` folder, start the server:

```bash
python3 parameter_server.py
```

In another terminal, run the training example:

```bash
python3 example.py
```

## Client Usage

- `Client("localhost:8000")` — connects to the server.
- `Push(gradients, listofKeys=keys)` — updates specific keys.
- `Push(gradients, keyRange=[start, end])` — updates a range of keys (end excluded).
- `Pull(keyValues=keys)` — retrieves specific keys.
- `Pull(keyRange=[start, end])` — retrieves a range.
- `RegisterRule("sgd")` — selects an update rule (`sgd`, `add`, or `multiply`).

`Push` and `Pull` return asynchronous tasks. Use `.wait()` to wait for completion or `.done()` to check if finished.

Invalid requests return errors, including incorrect gradient sizes or mismatched key counts.