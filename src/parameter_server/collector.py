import threading
from pathlib import Path
import csv

OUTPUT_DIR = Path("output")


#Thread-safe store of metric rows; workers add rows during a run, and write_csv saves them to out_dir at the end.
class Collector:
    #classes used to manage and write experiment result
    #used wrapper menthods in workers.py to get metrics such as thoroughput, latency for each worker
    #each worker logs metric using this class methods which are saved as csv. Eg. output/results/run1/ops.csv

    def __init__(self, out_dir = OUTPUT_DIR):
            #result is a list of dicts holding values for each worker
            ##TODO out_dir should be read from config and needs to diff for each operation and experiment
            self.data = []
            self.out_dir = Path(out_dir) #converting string to path
            self.lock = threading.Lock()


    def add(self, row):
          #row is a single dict corresponding to each record used by each worker to process data
          with self.lock:
            self.data.append(row)


    def write_csv(self, fieldnames, file_name):
        with self.lock:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            out_path = self.out_dir/f"{file_name}"
            #new result csv for every config and experiment, written at the end so no need to worry about append/overwrite
            with open(out_path, 'w', newline='') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self.data)


#for testing purposes
def main():
    fieldnames = ['ts_ns', 'worker', 'iteration', 'op', 'n_keys', 'bytes_out', 'bytes_in', 'latency_ms', 'status', 'retries'] 
    file_name = 'ops.csv'

    test_rows = [
    {'ts_ns': 1000000000, 'worker': 0, 'iteration': 1, 'op': 'pull', 'n_keys': 100, 'bytes_out': 6,    'bytes_in': 2300, 'latency_ms': 1.8, 'status': 'OK',          'retries': 0},
    {'ts_ns': 1025000000, 'worker': 0, 'iteration': 1, 'op': 'push', 'n_keys': 100, 'bytes_out': 2306, 'bytes_in': 2,    'latency_ms': 2.4, 'status': 'OK',          'retries': 0},
    {'ts_ns': 1003000000, 'worker': 1, 'iteration': 1, 'op': 'pull', 'n_keys': 100, 'bytes_out': 6,    'bytes_in': 2300, 'latency_ms': 2.1, 'status': 'OK',          'retries': 0},
    {'ts_ns': 1131000000, 'worker': 1, 'iteration': 1, 'op': 'push', 'n_keys': 100, 'bytes_out': 2306, 'bytes_in': 0,    'latency_ms': 5.0, 'status': 'UNKNOWN',     'retries': 0},
    {'ts_ns': 1240000000, 'worker': 1, 'iteration': 1, 'op': 'push', 'n_keys': 100, 'bytes_out': 2306, 'bytes_in': 0,    'latency_ms': 100.0, 'status': 'UNAVAILABLE', 'retries': 1},
    ]

    c = Collector()
    for row in test_rows:
        c.add(row=row)
    c.write_csv(fieldnames=fieldnames, file_name=file_name)

if __name__ == "__main__":
    main()