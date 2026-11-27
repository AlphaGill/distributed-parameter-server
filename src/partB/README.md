# Part B: worker emulator

## 1. Start the server (terminal 1)

```bash
.venv/bin/python src/parameter_server/parameter_server.py
```

## 2. Run the workers (terminal 2)

`run_workers.py` runs B1 and B3. Each round, every worker pulls the weights, computes the
gradient `g = w − w*` (`w*` is a hidden target from `oracle.py`), and pushes it. After each round
the script measures the distance to the target and compares it with the formula
`|1 − lr·m|^t × starting distance` (lr = 0.1, m = number of workers).

**B1: one worker** (distance shrinks ×0.9 each round):

```bash
.venv/bin/python src/partB/run_workers.py --workers 1
```

**B3: several workers checked against the formula:**

```bash
.venv/bin/python src/partB/run_workers.py --workers 5    
.venv/bin/python src/partB/run_workers.py --workers 10  
.venv/bin/python src/partB/run_workers.py --workers 25   
```


## B4: scenario engine

`scenario.py` starts its own parameter servers (from `src/parameter_server/`) and injects faults
and elasticity events from a JSON/YAML config, logging each event to a CSV:

```bash
.venv/bin/python src/partB/scenario.py config.json results/events.csv
```

Tests for the scenario engine and `WorkerManager`:

```bash
.venv/bin/python -m unittest discover -s src/partB -p "test_*.py" -v
```

## Dead code (maybe run by B2 B4 B5?)

- `worker.run_worker` and `worker.compute` in `worker.py`

