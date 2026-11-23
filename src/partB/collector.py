import csv
import json
import threading
from pathlib import Path

# The tables we produce for every experiment run, and the column order of each.
# ops         - one row per pull or push a worker makes (filled in by MeteredStub)
# iterations  - one row per pull -> compute -> push round a worker finishes (also MeteredStub)
# convergence - how far the model is from the hidden target over time (filled in by the observer)
# events      - what the scenario engine did and when, e.g. killing or adding a server
SCHEMAS = {
    "ops": ["ts_ns", "worker", "iteration", "op", "n_keys",
            "bytes_out", "bytes_in", "latency_ms", "status", "retries"],
    "iterations": ["worker", "iteration", "t_start", "t_end", "staleness"],
    "convergence": ["ts_ns", "iteration", "dist_to_target"],
    "events": ["ts_ns", "action", "args", "outcome"],
}

# Where all the measurements from a run end up.
# Every worker thread drops its rows in here while it runs, so the lock makes sure two
# workers adding at the same moment can't trip over each other. Nothing touches the disk
# until the run is over, which keeps file I/O from slowing the workers down and skewing
# the very latencies we are trying to measure.
class Collector:

    def __init__(self, out_dir="output"):
        # TODO: take this from the output folder named in the experiment config
        self.out_dir = Path(out_dir)
        self.tables = {name: [] for name in SCHEMAS}  # one list of rows per table
        self.lock = threading.Lock()

    # Record a single row in one of the tables, e.g. add("ops", {...}).
    def add(self, table, row):
        with self.lock:
            self.tables[table].append(row)

    # Hand back a copy of a table's rows. The summary code uses this, and working on a copy
    # means it never sees a half-finished list while workers are still adding to it.
    def rows(self, table):
        with self.lock:
            return list(self.tables[table])

    # Save one table as <table>.csv in the output folder (created if it doesn't exist yet).
    def write_csv(self, table):
        rows = self.rows(table)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"{table}.csv"
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=SCHEMAS[table])
            writer.writeheader()
            writer.writerows(rows)
        return path

    # Save a dictionary as <name>.json; this is how the end-of-run summary gets written.
    def write_json(self, name, data):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"{name}.json"
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        return path

    # Called once at the end of a run: writes every table, plus summary.json if we have one,
    # and returns the paths so the caller can tell the user where to look.
    def write_all(self, summary=None):
        paths = [self.write_csv(table) for table in SCHEMAS]
        if summary is not None:
            paths.append(self.write_json("summary", summary))
        return paths
