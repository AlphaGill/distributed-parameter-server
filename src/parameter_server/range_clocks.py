import threading

# Vector clocks per key range for one server partition.
# The partition [start, end) is kept as a list of segments [seg_start, seg_end, clock]
# where clock = {worker_id: number of updates received from that worker}.
class RangeClocks:
    def __init__(self, start, end):
        self.lock = threading.Lock()
        self.segments = [[start, end, {}]] # begin with one clock for the whole partition

    # split the segment that straddles `point` into two segments with identical clocks
    def _split_at(self, point):
        for i, (seg_start, seg_end, clock) in enumerate(self.segments):
            if seg_start < point < seg_end:
                self.segments[i] = [seg_start, point, clock]
                self.segments.insert(i + 1, [point, seg_end, dict(clock)])
                return

    # record one update from worker_id on [start, end) and return the resulting clock of that range
    def update(self, worker_id, start, end):
        with self.lock:
            # a push splits segments only at its own boundaries
            self._split_at(start)
            self._split_at(end)
            covered = [seg for seg in self.segments if start <= seg[0] and seg[1] <= end]
            for seg in covered:
                seg[2][worker_id] = seg[2].get(worker_id, 0) + 1
            return min_clock([seg[2] for seg in covered])

    # clock of [start, end) without changing anything (used by pulls)
    def clock_for(self, start, end):
        with self.lock:
            overlapping = [seg[2] for seg in self.segments if seg[0] < end and start < seg[1]]
            return min_clock(overlapping)

    # number of clocks currently stored
    def count(self):
        with self.lock:
            return len(self.segments)

# the clock every given clock is at least as late as (entry-wise minimum)
def min_clock(clocks):
    workers = set()
    for clock in clocks:
        workers.update(clock)
    return {w: min(clock.get(w, 0) for clock in clocks) for w in workers}
