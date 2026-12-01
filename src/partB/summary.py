# Turns the raw rows the Collector gathered into the handful of headline numbers we report
# for a run: how fast it went, how long calls took, how much data moved, and how quickly
# things got back to normal after a server was killed or added.
#
# Everything here is a plain function over lists of rows, with no server or threads
# involved, so it can be tested on made-up data where we already know the right answer.
import math
import statistics
from bisect import bisect_right

NS = 1_000_000_000        # nanoseconds in a second
WINDOW_NS = 1 * NS        # throughput at time t = pushes completed in the second leading up to t
STEP_NS = NS // 10        # how often we sample that throughput (every 100 ms)
PRE_NS = 5 * NS           # "normal" throughput = the median over the 5 seconds before an event
RECOVERED = 0.9           # we call it recovered once throughput is back to 90% of normal

# Scenario events that can disturb throughput, so it's worth measuring a recovery time
# after them. Things like adding a link delay are left out.
DISRUPTIVE = {"kill_server", "add_server", "remove_server", "kill_worker", "add_worker"}


# The value below which p% of the values fall (p50 is the median).
# Returns None when there's nothing to measure, rather than crashing on an empty run.
def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[rank - 1]


# When each successful push finished, in order. Throughput counts finished, acknowledged
# pushes, so failed attempts and pulls are ignored here.
def push_times(ops):
    return sorted(int(r["ts_ns"]) for r in ops if r["op"] == "push" and r["status"] == "OK")


# Throughput over time, as a list of (time, pushes per second) samples.
# Every 100 ms we look back one second and count how many pushes finished in that window.
# Plotting this, with the scenario events marked on it, shows exactly what a crash or a
# new server did to the system.
def throughput_series(times, step_ns=STEP_NS, window_ns=WINDOW_NS):
    if not times:
        return []
    series = []
    t = times[0]
    while t <= times[-1] + step_ns:
        count = bisect_right(times, t) - bisect_right(times, t - window_ns)
        series.append((t, count * NS / window_ns))
        t += step_ns
    return series


# Seconds from the event at t_f until throughput is back to 90% of normal.
# TODO: implement once the kill-server script exists and its events reach the Collector.
def recovery_time(series, t_f, pre_ns=PRE_NS, recovered=RECOVERED):
    return -1.0


# Builds the dictionary that gets saved as summary.json at the end of a run.
# Latency percentiles only use successful calls, so a timeout doesn't pass for a slow
# success. Recovery times are worked out for every disruptive event the scenario engine
# fired, which is why its events need copying into the Collector before this is called.
def summarize(collector):
    ops = collector.rows("ops")
    ok = [r for r in ops if r["status"] == "OK"]
    push_lat = [r["latency_ms"] for r in ok if r["op"] == "push"]
    pull_lat = [r["latency_ms"] for r in ok if r["op"] == "pull"]

    times = push_times(ops)
    duration_s = (times[-1] - times[0]) / NS if len(times) > 1 else 0
    series = throughput_series(times)

    recoveries = []
    for event in collector.rows("events"):
        if event["action"] in DISRUPTIVE:
            recoveries.append({
                "action": event["action"],
                "ts_ns": event["ts_ns"],
                "t_rec_s": recovery_time(series, int(event["ts_ns"])),
            })

    convergence = collector.rows("convergence")
    return {
        "throughput_pushes_per_s": len(times) / duration_s if duration_s > 0 else None,
        "pushes_ok": len(times),
        "ops_failed": sum(1 for r in ops if r["status"] != "OK"),
        "push_latency_ms": {"p50": percentile(push_lat, 50), "p99": percentile(push_lat, 99)},
        "pull_latency_ms": {"p50": percentile(pull_lat, 50), "p99": percentile(pull_lat, 99)},
        "bytes_out": sum(r["bytes_out"] for r in ops),
        "bytes_in": sum(r["bytes_in"] for r in ops),
        "total_bytes": sum(r["bytes_out"] + r["bytes_in"] for r in ops),
        "final_distance": convergence[-1]["dist_to_target"] if convergence else None,
        "recoveries": recoveries,
    }
