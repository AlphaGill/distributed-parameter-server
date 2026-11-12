"""
Task C3 experiment: how many vector clocks does a server hold under different workloads?
Run from the the_parameter_server folder with: python src/parameter_server/clock_experiment.py
"""

import random
from range_clocks import RangeClocks

KEY_SPACE = 1000000
WORKERS = 4
PUSHES = 2000
CHECKPOINT = 400
RANGES = 20 # distinct ranges the range-heavy workload uses

random.seed(0)

# range-heavy: every push covers one of a few fixed ranges (e.g. a layer of the model)
boundaries = sorted(random.sample(range(1, KEY_SPACE), RANGES))
boundaries = [0] + boundaries
fixed_ranges = list(zip(boundaries, boundaries[1:] + [KEY_SPACE]))

def range_heavy():
    return random.choice(fixed_ranges)

# random single-key: every push touches one random key
def single_key():
    key = random.randrange(KEY_SPACE)
    return (key, key + 1)

def run(name, workload):
    clocks = RangeClocks(0, KEY_SPACE)
    print(name)
    for i in range(1, PUSHES + 1):
        start, end = workload()
        clocks.update(random.randrange(WORKERS), start, end)
        if i % CHECKPOINT == 0:
            print(f"  after {i} pushes: {clocks.count()} clocks")

run("range-heavy workload", range_heavy)
run("random single-key workload", single_key)
print(f"a clock per key would need {KEY_SPACE} clocks")