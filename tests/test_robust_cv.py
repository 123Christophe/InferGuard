"""Robust (MAD-based) cv_pct: one wild row that passes the wide decode_tps sanity
bounds must not inflate the baseline tolerance and silently disable the gate.
Found 2026-11-26 with a pasted onboarding sample (decode 98/100/99/101/9500)."""
import unittest

import inferguard_cli as ig


class TestRobustCV(unittest.TestCase):
    def test_single_outlier_does_not_inflate_cv(self):
        stats = ig._compute_stats([98.0, 100.0, 99.0, 101.0, 9500.0])
        self.assertEqual(stats["median"], 100.0)
        self.assertLess(stats["cv_pct"], 5.0)          # was 4204% with stdev-based CV
        self.assertEqual(stats["outliers"], 1)
        self.assertGreater(stats["stdev"], 1000.0)      # classic stdev still reported

    def test_gate_still_catches_slowdown_after_outlier_baseline(self):
        base = ig._compute_stats([98.0, 100.0, 99.0, 101.0, 9500.0])
        cur = ig._compute_stats([70.0, 70.0, 70.0, 70.0])
        res = ig.evaluate_metric_gate(base, cur, "dip", min_tol_pct=10.0,
                                      cv_multiplier=2.5, min_samples_for_cv=5)
        self.assertTrue(res["breached"])
        self.assertLess(res["effective_tol_pct"], 15.0)

    def test_clean_normal_data_cv_close_to_stdev_cv(self):
        vals = [100.0 + d for d in (-3, -2, -1, -1, 0, 0, 0, 1, 1, 2, 3)]
        stats = ig._compute_stats(vals)
        classic = stats["stdev"] / stats["median"] * 100.0
        self.assertAlmostEqual(stats["cv_pct"], classic, delta=1.0)
        self.assertEqual(stats["outliers"], 0)

    def test_identical_values_zero_cv_falls_back_to_min_tol(self):
        stats = ig._compute_stats([50.0] * 6)
        self.assertEqual(stats["cv_pct"], 0.0)
        self.assertEqual(stats["outliers"], 0)


if __name__ == "__main__":
    unittest.main()
