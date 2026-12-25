import unittest
from demo import run
from summary import percentile


class MetricsTests(unittest.TestCase):
    def test_concurrent_updates(self):
        stats = run()
        self.assertEqual(stats["pushes_ok"], 100)
        self.assertEqual(stats["ops_failed"], 0)
        self.assertGreater(stats["total_bytes"], 0)
        for op in ("push", "pull"):
            latency = stats[f"{op}_latency_ms"]
            self.assertLessEqual(latency["p50"], latency["p99"])

    def test_nearest_rank(self):
        self.assertIsNone(percentile([], 99))
        self.assertEqual(percentile(range(1, 101), 99), 99)
