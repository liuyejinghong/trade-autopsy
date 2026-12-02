"""Unit tests for pure-stdlib statistical primitives in scripts/stats_core.py."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from stats_core import (  # noqa: E402
    fit_predict_logistic,
    purged_kfold_splits,
    roc_auc_exact,
    spearman_corr,
    wald_wolfowitz_runs_test,
)


class TestStatsCore(unittest.TestCase):
    def test_roc_auc_exact_and_ties(self) -> None:
        self.assertAlmostEqual(roc_auc_exact([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0, places=9)
        self.assertAlmostEqual(roc_auc_exact([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 0.0, places=9)
        # All ties -> exactly 0.5
        self.assertAlmostEqual(roc_auc_exact([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]), 0.5, places=9)
        # Partial tie: scores [1, 2, 2, 3], y=[0, 0, 1, 1] -> ranks [1, 2.5, 2.5, 4] -> sum_pos=6.5 -> U=3.5 -> 3.5/4=0.875
        self.assertAlmostEqual(roc_auc_exact([0, 0, 1, 1], [1.0, 2.0, 2.0, 3.0]), 0.875, places=9)
        self.assertIsNone(roc_auc_exact([1, 1, 1], [0.1, 0.2, 0.3]))

    def test_spearman_corr(self) -> None:
        self.assertAlmostEqual(spearman_corr([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]), 1.0, places=9)
        self.assertAlmostEqual(spearman_corr([1, 2, 3, 4, 5], [50, 40, 30, 20, 10]), -1.0, places=9)

    def test_wald_wolfowitz_clustered_vs_alternating(self) -> None:
        clustered = [1] * 20 + [0] * 20
        res_c = wald_wolfowitz_runs_test(clustered)
        self.assertEqual(res_c["observed_runs"], 2)
        self.assertAlmostEqual(res_c["expected_runs"], 21.0, places=3)
        self.assertLess(res_c["z_stat"], -5.0)
        self.assertLess(res_c["p_value"], 1e-6)

        alternating = [1, 0] * 20
        res_a = wald_wolfowitz_runs_test(alternating)
        self.assertEqual(res_a["observed_runs"], 40)
        self.assertGreater(res_a["z_stat"], 5.0)
        self.assertLess(res_a["p_value"], 1e-6)

    def test_purged_kfold_zero_overlap_and_embargo(self) -> None:
        # 20 trades where each holds for 3 hours, entering every 1 hour -> overlapping intervals!
        entries = [float(i * 3600) for i in range(20)]
        exits = [float((i + 3) * 3600) for i in range(20)]
        splits = purged_kfold_splits(entries, exits, n_splits=5, embargo_pct=0.05)
        self.assertEqual(len(splits), 5)
        for tr_idx, te_idx in splits:
            t_min = min(entries[i] for i in te_idx)
            t_max = max(exits[i] for i in te_idx)
            te_end = max(te_idx)
            for i in tr_idx:
                # Zero interval overlap with test fold
                self.assertFalse(entries[i] <= t_max and exits[i] >= t_min)
                # Embargo of ceil(20*0.05) = 1 sample immediately after test fold
                self.assertNotEqual(i, te_end + 1)

    def test_logistic_regression_separates_signal_and_handles_missing(self) -> None:
        x_tr = [[float(i - 25), None if i % 5 == 0 else 1.0] for i in range(50)]
        y_tr = [1 if i >= 25 else 0 for i in range(50)]
        x_te = [[-10.0, 1.0], [10.0, None], [-5.0, 1.0], [5.0, 1.0]]
        preds = fit_predict_logistic(x_tr, y_tr, x_te, l2_reg=1.0)
        self.assertEqual(len(preds), 4)
        self.assertTrue(all(0.0 < p < 1.0 and math.isfinite(p) for p in preds))
        self.assertLess(preds[0], preds[1])
        self.assertLess(preds[2], preds[3])
        self.assertAlmostEqual(roc_auc_exact([0, 1, 0, 1], preds), 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
