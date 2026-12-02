"""Ground-truth recovery tests for all 6 diagnostic modules (M1..M6)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from io_loaders import BarSeries, FeatureTable, TradeRecord  # noqa: E402
from module_meta import run_meta_labeling  # noqa: E402
from modules_price import run_edge_ratio, run_mae_mfe_taxonomy, run_wick_sweep_audit  # noqa: E402
from modules_sequence import run_loss_clustering, run_whipsaw_attribution  # noqa: E402
from trade_autopsy import _ANALYSIS_DEFAULTS, _THRESHOLD_DEFAULTS  # noqa: E402


class TestDiagnosticModules(unittest.TestCase):
    def test_m3_wick_sweep_bar_open_vs_bar_close_conventions(self) -> None:
        # Trade enters at 00:00 (price 100), exits at 01:15 via anchor_stop at stop_price=98 (ret=-0.02).
        # Enclosing 1h bar is 01:00..02:00 with low=97.5, close=99.0 (> 98 -> reclaimed!).
        trade = TradeRecord(
            trade_id="W1",
            domain="primary",
            entry_ts=0.0,
            exit_ts=4500.0,  # 01:15
            side=1,
            entry_price=100.0,
            ret=-0.02,
            rule="rev_rule",
            exit_reason="anchor_stop",
            tp_reached=False,
            stop_price=98.0,
            exit_price=98.0,
            mae=None,
            mfe=None,
        )
        # bar_open convention: bar 01:00..02:00 stamped at 3600
        bars_open = {
            "primary": BarSeries(
                domain="primary",
                ts_convention="bar_open",
                bar_seconds=3600.0,
                ts=[0.0, 3600.0, 7200.0],
                open=[100.0, 99.0, 99.0],
                high=[100.5, 99.5, 102.0],
                low=[99.0, 97.5, 98.8],
                close=[99.0, 99.0, 101.8],
            )
        }
        m3_open, rec_open = run_wick_sweep_audit([trade], bars_open, None, _ANALYSIS_DEFAULTS, _THRESHOLD_DEFAULTS)
        self.assertEqual(m3_open["audited_stop_losses"], 1)
        self.assertEqual(m3_open["reclaimed_count"], 1)
        self.assertEqual(rec_open, {"W1"})

        # bar_close convention: same 01:00..02:00 bar stamped at 7200
        bars_close = {
            "primary": BarSeries(
                domain="primary",
                ts_convention="bar_close",
                bar_seconds=3600.0,
                ts=[3600.0, 7200.0, 10800.0],
                open=[100.0, 99.0, 99.0],
                high=[100.5, 99.5, 102.0],
                low=[99.0, 97.5, 98.8],
                close=[99.0, 99.0, 101.8],
            )
        }
        m3_close, rec_close = run_wick_sweep_audit([trade], bars_close, None, _ANALYSIS_DEFAULTS, _THRESHOLD_DEFAULTS)
        self.assertEqual(m3_close["audited_stop_losses"], 1)
        self.assertEqual(m3_close["reclaimed_count"], 1)
        self.assertEqual(rec_close, {"W1"})

    def test_m1_four_way_taxonomy(self) -> None:
        trades = [
            TradeRecord("T1", "primary", 0, 3600, 1, 100.0, -0.02, "r1", "stop_loss", False, None, None, -0.02, 0.001),  # instant_adverse
            TradeRecord("T2", "primary", 7200, 10800, 1, 100.0, -0.015, "r1", "stop_loss", False, None, None, -0.015, 0.008),  # micro_profit_reversal
            TradeRecord("T3", "primary", 14400, 18000, 1, 100.0, -0.018, "r1", "anchor_stop", False, 98.2, None, -0.02, 0.002),  # wick_sweep_stop
            TradeRecord("T4", "primary", 21600, 25200, 1, 100.0, -0.001, "r1", "be_exit", True, None, None, -0.002, 0.015),  # post_tp_friction
        ]
        m1 = run_mae_mfe_taxonomy(trades, None, {"T3"}, _ANALYSIS_DEFAULTS, _THRESHOLD_DEFAULTS)
        self.assertEqual(m1["losing_trades"], 4)
        for cat in ("instant_adverse", "micro_profit_reversal", "wick_sweep_stop", "post_tp_friction"):
            self.assertEqual(m1["taxonomy"][cat]["count"], 1)

    def test_m2_edge_ratio_flags_adverse_rule(self) -> None:
        # Bars trend upward steadily; long rule gets E-Ratio >> 1, short rule gets E-Ratio << 1
        bars = {
            "primary": BarSeries(
                domain="primary",
                ts_convention="bar_open",
                bar_seconds=3600.0,
                ts=[float(h * 3600) for h in range(120)],
                open=[100.0 + h * 0.5 for h in range(120)],
                high=[100.4 + h * 0.5 for h in range(120)],
                low=[99.8 + h * 0.5 for h in range(120)],
                close=[100.3 + h * 0.5 for h in range(120)],
            )
        }
        trades = []
        for i in range(12):
            h = 10 + i * 3
            p = 100.0 + h * 0.5
            trades.append(TradeRecord(f"G{i}", "primary", h * 3600.0, (h + 2) * 3600.0, 1, p, 0.02, "good_long", "tp", True, None, None, None, None))
            trades.append(TradeRecord(f"B{i}", "primary", h * 3600.0, (h + 2) * 3600.0, -1, p, -0.02, "bad_short", "sl", False, None, None, None, None))
        ana = {**_ANALYSIS_DEFAULTS, "edge_horizons_hours": [3.0, 6.0, 12.0], "min_rule_trades": 5}
        m2 = run_edge_ratio(trades, bars, bars, ana, _THRESHOLD_DEFAULTS)
        self.assertIn("bad_short", m2["adverse_entry_rules"])
        self.assertNotIn("good_long", m2["adverse_entry_rules"])
        self.assertGreater(m2["by_rule"]["good_long"]["raw_edge_ratio"]["6h"], 2.0)
        self.assertLess(m2["by_rule"]["bad_short"]["raw_edge_ratio"]["6h"], 0.5)

    def test_m4_cooldown_harmful_detection(self) -> None:
        # Pattern: after 2 losses, next trade is a big winner (+5%) -> cooldown is harmful!
        trades = []
        t = 0.0
        for cycle in range(12):
            for idx, r in enumerate((-0.01, -0.01, 0.05, 0.01)):
                trades.append(TradeRecord(f"C{cycle}_{idx}", "primary", t, t + 1800, 1, 100.0, r, "r1", "ex", r > 0, None, None, None, None))
                t += 3600.0
        m4 = run_loss_clustering(trades, _ANALYSIS_DEFAULTS, _THRESHOLD_DEFAULTS)
        self.assertFalse(m4["significant_loss_clustering"])
        self.assertTrue(m4["cooldown_likely_harmful"])
        self.assertGreater(
            m4["conditional_by_prior_loss_streak"]["2"]["mean_ret_pct"],
            m4["conditional_by_prior_loss_streak"]["0"]["mean_ret_pct"],
        )

    def test_m5_whipsaw_double_hit_matrix(self) -> None:
        trades = [
            TradeRecord("R1", "primary", 0, 3600, 1, 100.0, -0.015, "trend_a", "reverse_exit", False, None, None, None, None),
            TradeRecord("R2", "primary", 3600, 7200, -1, 98.5, -0.012, "rev_b", "stop_loss", False, None, None, None, None),
            TradeRecord("R3", "primary", 10800, 14400, 1, 100.0, -0.010, "trend_a", "reverse_exit", False, None, None, None, None),
            TradeRecord("R4", "primary", 14400, 18000, -1, 99.0, 0.025, "rev_b", "tp", True, None, None, None, None),
        ]
        m5 = run_whipsaw_attribution(trades, None, _ANALYSIS_DEFAULTS, _THRESHOLD_DEFAULTS)
        self.assertEqual(m5["reverse_losing_exits"], 2)
        self.assertEqual(m5["paired_opposite_entries"], 2)
        self.assertEqual(m5["double_hit_count"], 1)
        self.assertAlmostEqual(m5["double_hit_rate"], 0.5, places=4)
        self.assertEqual(m5["top_toxic_pairs"][0]["pair"], "trend_a -> rev_b")

    def test_m6_meta_labeling_replicated_feature_and_sizing_diagnosis(self) -> None:
        trades = []
        feat_map = {}
        for dom_i, dom in enumerate(("d1", "d2")):
            for i in range(60):
                tid = f"{dom}_{i}"
                sig = 1.0 if i % 2 == 0 else -1.0
                # Even trades always win (+0.03), odd trades mostly win slightly or lose slightly so bottom 20% stays positive overall when mixed
                is_win = (i % 2 == 0) or (i % 5 == 0)
                ret = 0.03 if is_win else -0.01
                trades.append(TradeRecord(tid, dom, i * 7200.0, i * 7200.0 + 3600.0, 1, 100.0, ret, "r1", "ex", is_win, None, None, None, None))
                feat_map[tid] = [sig, float((i * 17) % 7 - 3)]
        ft = FeatureTable(
            feature_names=["good_feat", "noise_feat"],
            feature_groups={"signal": ["good_feat"], "noise": ["noise_feat"]},
            rows_by_trade_id=feat_map,
            lookahead_checked=True,
        )
        m6 = run_meta_labeling(trades, ft, _ANALYSIS_DEFAULTS, _THRESHOLD_DEFAULTS)
        self.assertGreater(m6["purged_cv_oof_auc"], 0.75)
        self.assertIn("good_feat", m6["replicated_features"])


if __name__ == "__main__":
    unittest.main()
