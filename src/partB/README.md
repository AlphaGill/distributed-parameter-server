# Part B: worker emulator

## 1. Start the server (terminal 1)

```bash
.venv/bin/python src/parameter_server/parameter_server.py
```

## 2. Run the workers (terminal 2)

**B1 worker loop:** Default is 1 worker, 0-3 keys, 3 iterations. You can change with `--start_key`, `--end_key` and `--iters`:

```bash
.venv/bin/python src/partB/run_workers.py
```
