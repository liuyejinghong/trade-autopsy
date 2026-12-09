"""Comprehensive v0.2.0 tests covering M0 hygiene/economics/reconciliation, M7 causal regimes, and M1-M6 guards."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from config_schema import ConfigError, _ANALYSIS_DEFAULTS, _THRESHOLD_DEFAULTS, load_and_validate_config  # noqa: E402
from io_formats import LoaderError  # noqa: E402
from io_loaders import BarSeries, TradeRecord, load_features, load_trades  # noqa: E402
from module_meta import run_meta_labeling  # noqa: E402
from modules_accounting import run_economics_breakdown, run_hygiene_filter, run_reference_reconciliation  # noqa: E402
from modules_price import run_wick_sweep_audit  # noqa: E402
from modules_regime import derive_standard_features, run_regime_and_period_attribution  # noqa: E402
from modules_sequence import run_loss_clustering  # noqa: E402
from price_utils import last_closed_bar_idx, window_hi_lo  # noqa: E402
from stats_core import auc_ci_hanley_mcneil  # noqa: E402
from trade_autopsy import main, run_autopsy  # noqa: E402


def _make_trade(
    tid: str,
    entry_ts: float,
    exit_ts: float,
    side: int = 1,
    entry_price: float = 100.0,
    ret: float = -0.01,
    domain: str = "ETH",
    rule: str = "r1",
    exit_reason: str = "stop",
    **kw,
) -> TradeRecord:
    return TradeRecord(
        trade_id=tid,
        domain=domain,
        entry_ts=entry_ts,
        exit_ts=exit_ts,
        side=side,
        entry_price=entry_price,
        ret=ret,
        rule=rule,
        exit_reason=exit_reason,
        tp_reached=kw.get("tp_reached"),
        stop_price=kw.get("stop_price"),
        exit_price=kw.get("exit_price"),
        mae=kw.get("mae"),
        mfe=kw.get("mfe"),
        gross_ret=kw.get("gross_ret"),
        fee_ret=kw.get("fee_ret"),
        funding_ret=kw.get("funding_ret"),
        pnl_amount=kw.get("pnl_amount"),
        gross_amount=kw.get("gross_amount"),
        fee_amount=kw.get("fee_amount"),
        funding_amount=kw.get("funding_amount"),
        notional=kw.get("notional"),
        leverage=kw.get("leverage"),
        metadata=kw.get("metadata", {}),
    )


class TestV02LiveAndGuards(unittest.TestCase):
    def test_m0a_hygiene_mutual_exclusion_conservation_and_unknown_field_fail(self) -> None:
        trades = [
            _make_trade("T1", 0, 3600, ret=-0.02, pnl_amount=-20.0, metadata={"tag": "Manual ", "ops": True}),
            _make_trade("T2", 3600, 7200, ret=-0.01, pnl_amount=-10.0, metadata={"tag": "clean", "ops": True}),
            _make_trade("T3", 7200, 10800, ret=0.03, pnl_amount=30.0, metadata={"tag": "clean", "ops": False}),
        ]
        hyg_cfg = {
            "exclude_if": [
                {"field": "tag", "op": "in", "values": ["manual", "bug"], "label": "tag_excl"},
                {"field": "ops", "op": "eq", "value": True, "label": "ops_excl"},
            ]
        }
        inc, out = run_hygiene_filter(trades, hyg_cfg)
        self.assertEqual(len(inc), 1)
        self.assertEqual(inc[0].trade_id, "T3")
        # T1 matched both rules but must count only under first rule (mutual exclusion)
        self.assertEqual(out["excluded_by_reason"]["tag_excl"]["count"], 1)
        self.assertEqual(out["excluded_by_reason"]["ops_excl"]["count"], 1)
        self.assertEqual(out["raw_trade_count"], out["included_trade_count"] + out["excluded_trade_count"])
        self.assertAlmostEqual(
            out["raw_pnl"]["sum_pnl_amount"],
            out["included_pnl"]["sum_pnl_amount"] + out["excluded_pnl"]["sum_pnl_amount"],
            places=6,
        )

        # Unknown filter field must fail closed during config validation
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad_hyg.toml"
            p.write_text(
                '[project]\nname="x"\n[inputs.trades]\nfile="t.csv"\n'
                '[hygiene]\nexclude_if = [{ field = "nonexistent", op = "eq", value = 1 }]\n',
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError):
                load_and_validate_config(p)

    def test_m0b_economics_breakeven_friction_flip_and_notional_sizing_drag(self) -> None:
        # 1 substantive win (small notional), 1 breakeven micro-win, 1 gross-positive flipped to net-loss by fees, 1 big-notional loss
        trades = [
            _make_trade("W1", 0, 3600, ret=0.02, gross_ret=0.021, fee_ret=-0.001, pnl_amount=20.0, gross_amount=21.0, fee_amount=-1.0, notional=1000.0),
            _make_trade("BE", 3600, 7200, ret=0.001, gross_ret=0.002, fee_ret=-0.001, pnl_amount=1.0, gross_amount=2.0, fee_amount=-1.0, notional=1000.0),
            _make_trade("FF", 7200, 10800, ret=-0.0005, gross_ret=0.0005, fee_ret=-0.001, pnl_amount=-0.5, gross_amount=0.5, fee_amount=-1.0, notional=1000.0),
            _make_trade("L1", 10800, 14400, ret=-0.015, gross_ret=-0.014, fee_ret=-0.001, pnl_amount=-150.0, gross_amount=-140.0, fee_amount=-10.0, notional=10000.0),
        ]
        eco = run_economics_breakdown(trades, _ANALYSIS_DEFAULTS)
        self.assertAlmostEqual(eco["headline_win_rate"], 0.50)
        self.assertAlmostEqual(eco["substantive_win_rate"], 0.25)
        self.assertEqual(eco["outcome_classes"]["breakeven_micro_win"]["count"], 1)
        self.assertEqual(eco["friction_flipped_to_loss"]["count"], 1)
        # Equal-weight mean is positive (+0.1375%), yet notional-weighted is deeply negative (-0.996%) -> severe sizing drag!
        self.assertTrue(eco["notional_vs_equal_weight"]["available"])
        self.assertGreater(eco["notional_vs_equal_weight"]["equal_weighted_mean_ret_pct"], 0.0)
        self.assertLess(eco["notional_vs_equal_weight"]["notional_weighted_mean_ret_pct"], 0.0)
        self.assertLess(eco["notional_vs_equal_weight"]["sizing_drag_bps_per_trade"], -50.0)

        # Missing notional must NOT fabricate notional-weighted result
        no_notl = [_make_trade("A", 0, 3600, ret=0.01), _make_trade("B", 3600, 7200, ret=-0.01)]
        eco2 = run_economics_breakdown(no_notl, _ANALYSIS_DEFAULTS)
        self.assertFalse(eco2["notional_vs_equal_weight"]["available"])
        self.assertIsNone(eco2["amount_components"]["net_sum"])

    def test_m0c_reconciliation_boundaries_ambiguity_and_conservation(self) -> None:
        live = [
            _make_trade("L1", 3600, 7200, side=1, entry_price=100.2, ret=0.018),  # matches R1 exactly at 3600s boundary
            _make_trade("L2", 20000, 23600, side=1, entry_price=100.0, ret=-0.02),  # 3601s away from R2 -> unmatched
            _make_trade("L3", 40000, 43600, side=-1, entry_price=100.0, ret=-0.01),  # opposite side from R3 -> unmatched
        ]
        ref = [
            _make_trade("R1", 0, 7200, side=1, entry_price=100.0, ret=0.020),
            _make_trade("R2", 16399, 23600, side=1, entry_price=100.0, ret=0.015),  # 3601s gap -> missed opportunity
            _make_trade("R3", 40000, 43600, side=1, entry_price=100.0, ret=0.010),  # opposite side -> missed
        ]
        rec, matched_ids = run_reference_reconciliation(live, ref, {"entry_window_seconds": 3600.0})
        self.assertEqual(matched_ids, {"L1"})
        self.assertEqual(rec["matched_count"], 1)
        self.assertEqual(rec["live_only_count"], 2)
        self.assertEqual(rec["reference_only_count"], 2)
        self.assertEqual(rec["live_included_count"], rec["matched_count"] + rec["live_only_count"])
        self.assertEqual(rec["reference_count"], rec["matched_count"] + rec["reference_only_count"])
        # Default unlabeled live-only key must be live_only_unmatched (not diverged)
        self.assertIn("live_only_unmatched", rec)
        self.assertNotIn("live_only_diverged", rec)
        # Execution gap: live 1.8% - ref 2.0% = -0.20% (-20 bps); entry price 100.2 vs 100.0 on long = -20 bps
        self.assertAlmostEqual(rec["matched_execution_gap"]["sum_ret_gap_pct"], -0.20, places=2)
        self.assertAlmostEqual(rec["matched_execution_gap"]["mean_entry_price_edge_bps"], -20.0, places=1)
        # Missed opportunity (R2+R3 = +2.5%) stays strictly separate from realized live PnL
        self.assertAlmostEqual(rec["missed_reference_only_opportunity"]["sum_ret_pct"], 2.50, places=2)

        # Ambiguous match fail-closed mode
        live_amb = [_make_trade("LA", 1000, 5000, side=1, ret=0.01)]
        ref_amb = [
            _make_trade("RA1", 900, 5000, side=1, ret=0.01),
            _make_trade("RA2", 1100, 5000, side=1, ret=0.01),
        ]
        with self.assertRaises(LoaderError):
            run_reference_reconciliation(live_amb, ref_amb, {"entry_window_seconds": 3600.0, "ambiguous_match": "fail"})

    def test_causal_bar_alignment_and_bar_close_no_pre_entry_leak(self) -> None:
        # 3 hourly bars: [0..3600], [3600..7200], [7200..10800]
        # Bar 0 has a huge spike (high=200) BEFORE trade enters at t=3600!
        bars_close = BarSeries(
            domain="ETH",
            ts_convention="bar_close",
            bar_seconds=3600.0,
            ts=[3600.0, 7200.0, 10800.0],
            open=[100.0, 100.0, 101.0],
            high=[200.0, 102.0, 103.0],
            low=[50.0, 99.0, 100.0],
            close=[100.0, 101.0, 102.0],
        )
        hl = window_hi_lo(bars_close, 3600.0, 7200.0)
        self.assertEqual(hl, (102.0, 99.0))  # Bar 0 (high=200) MUST NOT leak into [3600, 7200]

        # Causal last_closed_bar_idx on bar_open vs bar_close
        bars_open = BarSeries(
            domain="ETH",
            ts_convention="bar_open",
            bar_seconds=3600.0,
            ts=[0.0, 3600.0, 7200.0],
            open=[100.0, 100.0, 101.0],
            high=[101.0, 102.0, 103.0],
            low=[99.0, 99.0, 100.0],
            close=[100.0, 101.0, 102.0],
        )
        # Entry at 5400 (01:30): bar 1 (01:00..02:00) is NOT closed yet -> must return bar 0!
        self.assertEqual(last_closed_bar_idx(bars_open, 5400.0, "closed_at_or_before"), 0)
        # Entry at 7200 (02:00): bar 1 (01:00..02:00) JUST closed -> 1 under closed_at_or_before, 0 under strictly_before
        self.assertEqual(last_closed_bar_idx(bars_open, 7200.0, "closed_at_or_before"), 1)
        self.assertEqual(last_closed_bar_idx(bars_open, 7200.0, "strictly_before"), 0)
        self.assertEqual(last_closed_bar_idx(bars_close, 7200.0, "closed_at_or_before"), 1)
        self.assertEqual(last_closed_bar_idx(bars_close, 7200.0, "strictly_before"), 0)

    def test_m3_candidate_alignment_denominator_stop_price_fallback_and_post_exit(self) -> None:
        # 2 losing trades:
        # S1 matches via stop_price fallback (exit_reason is custom "live_sl"), aligned with bar 1 -> reclaimed!
        # S2 matches via anchor_stop reason, but exits at t=999999 (unaligned with anchor bars!)
        s1 = _make_trade("S1", 0.0, 4500.0, side=-1, entry_price=100.0, ret=-0.02, exit_reason="live_sl", stop_price=102.0, exit_price=102.0)
        s2 = _make_trade("S2", 990000.0, 999999.0, side=1, entry_price=100.0, ret=-0.05, exit_reason="anchor_stop", stop_price=95.0)
        abars = {
            "ETH": BarSeries(
                domain="ETH",
                ts_convention="bar_open",
                bar_seconds=3600.0,
                ts=[0.0, 3600.0, 7200.0, 10800.0, 14400.0, 18000.0],
                open=[100.0, 101.0, 101.0, 99.0, 97.0, 96.5],
                high=[101.0, 103.0, 101.5, 99.5, 98.0, 97.0],
                low=[99.5, 100.5, 98.0, 97.0, 96.0, 96.2],
                close=[101.0, 101.0, 98.5, 97.5, 96.5, 96.8],
            )
        }
        m3, rec = run_wick_sweep_audit([s1, s2], abars, abars, _ANALYSIS_DEFAULTS, _THRESHOLD_DEFAULTS)
        self.assertEqual(m3["candidate_stop_losses"], 2)
        self.assertEqual(m3["matched_by_reason"], 1)
        self.assertEqual(m3["matched_by_stop_price_fallback"], 1)
        self.assertEqual(m3["audited_stop_losses"], 1)
        self.assertEqual(m3["unaligned_stop_losses"], 1)
        # Audited loss must equal S1 (-2.0%), NOT S1+S2 (-7.0%)!
        self.assertAlmostEqual(m3["audited_gross_loss_pct"], -2.0, places=2)
        self.assertAlmostEqual(m3["candidate_gross_loss_pct"], -7.0, places=2)
        self.assertEqual(rec, {"S1"})  # short stop 102, bar close 101 < 102 -> reclaimed
        # Post-exit 4h on short S1: price drops to 96 -> favorable move +4% vs entry 100!
        self.assertEqual(m3["post_exit_horizons"]["4h"]["checked_losers"], 1)
        self.assertAlmostEqual(m3["post_exit_horizons"]["4h"]["rebound_above_entry_rate"], 1.0)
        self.assertGreater(m3["post_exit_horizons"]["4h"]["median_best_vs_entry_pct"], 2.0)

    def test_m4_multidomain_does_not_splice_fake_runs(self) -> None:
        # Two domains each alternating (random/alternating) -> if spliced wrong could distort, default must be per_domain_only
        trades = []
        for dom in ("ETH", "SOL"):
            for i in range(12):
                r = -0.01 if i % 2 == 0 else 0.015
                trades.append(_make_trade(f"{dom}_{i}", i * 7200.0, i * 7200.0 + 3600.0, domain=dom, ret=r))
        m4 = run_loss_clustering(trades, _ANALYSIS_DEFAULTS, _THRESHOLD_DEFAULTS)
        self.assertEqual(m4["overall_runs_test"]["scope"], "per_domain_only")
        self.assertIsNone(m4["overall_runs_test"]["z_stat"])
        self.assertIn("ETH", m4["by_domain_runs_test"])
        self.assertIn("SOL", m4["by_domain_runs_test"])

        # Opt-in chronological pooling
        m4_pool = run_loss_clustering(trades, {**_ANALYSIS_DEFAULTS, "m4_pool_domains": True}, _THRESHOLD_DEFAULTS)
        self.assertEqual(m4_pool["overall_runs_test"]["scope"], "chronological_pooled")
        self.assertIsNotNone(m4_pool["overall_runs_test"]["z_stat"])

    def test_m6_unverified_causality_small_sample_and_composite_domain_key(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            # Same trade_id "T1" across two domains ETH & SOL + missing feature_ts_col
            t_rows = ["trade_id,domain,entry_ts,exit_ts,side,entry_price,return"]
            f_rows = ["trade_id,domain,f1"]
            for dom in ("ETH", "SOL"):
                for i in range(25):
                    r = 0.02 if i % 2 == 0 else -0.01
                    t_rows.append(f"T{i},{dom},{i*7200},{i*7200+3600},long,100,{r}")
                    f_rows.append(f"T{i},{dom},{1.0 if i % 2 == 0 else -1.0}")
            f_rows.append("ORPHAN,ETH,0.5")
            f_rows.append("T0,BTC,0.5")  # domain mismatch
            (p / "t.csv").write_text("\n".join(t_rows) + "\n", encoding="utf-8")
            (p / "f.csv").write_text("\n".join(f_rows) + "\n", encoding="utf-8")

            trades = load_trades({"file": "t.csv", "domain_col": "domain"}, p)
            ft_unv = load_features({"file": "f.csv", "domain_col": "domain"}, p, trades)
            self.assertEqual(ft_unv.audit["orphan_feature_rows"], 1)
            self.assertEqual(ft_unv.audit["domain_mismatch_rows"], 1)
            m6_unv = run_meta_labeling(trades, ft_unv, _ANALYSIS_DEFAULTS, _THRESHOLD_DEFAULTS)
            self.assertEqual(m6_unv["status"], "unverified_causality")

            # Explicit allow_unverified_causality -> runs, but 25 primary trades < 30 min -> insufficient_sample
            ft_ok = load_features({"file": "f.csv", "domain_col": "domain", "allow_unverified_causality": True}, p, trades)
            m6_small = run_meta_labeling(trades, ft_ok, _ANALYSIS_DEFAULTS, _THRESHOLD_DEFAULTS)
            self.assertEqual(m6_small["status"], "insufficient_sample")

            # Lower min_samples -> runs with CI and deterministic MDA
            ana = {**_ANALYSIS_DEFAULTS, "meta_min_samples": 20, "meta_min_class_count": 5, "meta_min_slice_samples": 15}
            m6_a = run_meta_labeling(trades, ft_ok, ana, _THRESHOLD_DEFAULTS)
            m6_b = run_meta_labeling(trades, ft_ok, ana, _THRESHOLD_DEFAULTS)
            self.assertEqual(m6_a["status"], "diagnostic_signal")
            self.assertEqual(m6_a["causality_status"], "user_asserted_static")
            self.assertEqual(m6_a["feature_ranking"][0]["mda_auc_drop"], m6_b["feature_ranking"][0]["mda_auc_drop"])
            ci = m6_a["purged_cv_oof_auc_ci_95"]
            self.assertIsNotNone(ci)
            self.assertTrue(0.0 <= ci[0] <= ci[1] <= 1.0)

    def test_m7_derived_standard_v1_coverage_and_worst_periods_report(self) -> None:
        # 80 hourly uptrending bars; trade 1 at bar 5 (insufficient history for MA50 -> None, not 0!)
        n_bars = 80
        ts = [1767225600.0 + i * 3600.0 for i in range(n_bars)]  # 2026-01-01 00:00Z + i hours
        closes = [100.0 + 0.5 * i for i in range(n_bars)]
        bars = {
            "ETH": BarSeries(
                domain="ETH",
                ts_convention="bar_open",
                bar_seconds=3600.0,
                ts=ts,
                open=[c - 0.2 for c in closes],
                high=[c + 0.6 for c in closes],
                low=[c - 0.6 for c in closes],
                close=closes,
            )
        }
        trades = [
            _make_trade("EARLY", ts[5], ts[6], side=1, entry_price=closes[5], ret=-0.02, pnl_amount=-200.0),
            _make_trade("ALIGNED", ts[60], ts[62], side=1, entry_price=closes[60], ret=0.03, pnl_amount=300.0),
            _make_trade("COUNTER", ts[65], ts[67], side=-1, entry_price=closes[65], ret=-0.03, pnl_amount=-300.0),
        ]
        ft, meta = derive_standard_features(trades, bars, _ANALYSIS_DEFAULTS)
        self.assertIsNotNone(ft)
        assert ft is not None
        # EARLY lacks 50 bars for trend_alignment -> must be None, NOT 0.0
        self.assertIsNone(ft.lookup("ETH", "EARLY")[5])
        # ALIGNED is long in uptrend (+1.0); COUNTER is short in uptrend (-1.0)
        self.assertEqual(ft.lookup("ETH", "ALIGNED")[5], 1.0)
        self.assertEqual(ft.lookup("ETH", "COUNTER")[5], -1.0)
        # Straight-line uptrend -> Kaufman ER == 1.0
        self.assertAlmostEqual(ft.lookup("ETH", "ALIGNED")[3], 1.0, places=4)
        self.assertLess(meta["coverage_rates"]["trend_alignment"], 1.0)

        m7 = run_regime_and_period_attribution(
            trades,
            bars,
            ft,
            meta,
            _ANALYSIS_DEFAULTS,
            {"period": "month", "top_periods_n": 3, "top_losers_n": 2, "include_regime_slices": True},
        )
        self.assertEqual(m7["worst_periods"][0]["period"], "2026-01")
        self.assertEqual(m7["by_trend_alignment"]["slices"]["aligned_trend"]["n"], 1)
        self.assertEqual(m7["by_trend_alignment"]["slices"]["counter_trend"]["n"], 1)
        self.assertEqual(len(m7["top_individual_losers"]), 2)
        self.assertEqual(m7["top_individual_losers"][0]["trade_id"], "COUNTER")  # -300 worst

    def test_hanley_mcneil_ci_bounds(self) -> None:
        ci = auc_ci_hanley_mcneil(0.70, 50, 50)
        self.assertIsNotNone(ci)
        assert ci is not None
        self.assertLess(ci[0], 0.70)
        self.assertGreater(ci[1], 0.70)
        self.assertIsNone(auc_ci_hanley_mcneil(0.70, 1, 50))

    def test_live_cli_end_to_end_json_strict_and_markdown_zh_en(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "live.csv").write_text(
                "trade_id,entry_ts,exit_ts,side,entry_price,exit_price,return,gross_pnl,fee,funding,net_pnl,notional,rule,exit_reason,tag\n"
                "M1,2026-09-01T00:00:00Z,2026-09-01T02:00:00Z,long,100,98,-0.02,-20,0.5,0,-20.5,1000,r1,sl,manual\n"
                "L1,2026-09-02T00:00:00Z,2026-09-02T04:00:00Z,long,100,98,-0.021,-20,1.0,0,-21.0,1000,r1,sl,clean\n"
                "L2,2026-09-03T00:00:00Z,2026-09-03T04:00:00Z,short,100,99.9,0.0005,1.0,0.5,0,0.5,1000,r2,be,clean\n",
                encoding="utf-8",
            )
            (p / "ref.csv").write_text(
                "trade_id,entry_ts,exit_ts,side,entry_price,exit_price,return,rule,exit_reason\n"
                "R1,2026-09-02T00:00:00Z,2026-09-02T04:00:00Z,long,100,98.2,-0.018,r1,sl\n"
                "R2,2026-09-05T00:00:00Z,2026-09-05T04:00:00Z,long,100,103,0.03,r1,tp\n",
                encoding="utf-8",
            )
            (p / "cfg.toml").write_text(
                '[project]\nname = "live-smoke"\n'
                '[inputs.trades]\nfile = "live.csv"\nexit_price_col = "exit_price"\nrule_col = "rule"\nexit_reason_col = "exit_reason"\n'
                'gross_amount_col = "gross_pnl"\nfee_col = "fee"\nfee_unit = "amount"\nfee_sign = "cost_positive"\n'
                'funding_col = "funding"\nfunding_unit = "amount"\nfunding_sign = "signed"\n'
                'pnl_amount_col = "net_pnl"\nnotional_col = "notional"\n'
                '[inputs.trades.metadata_cols]\ntag = "tag"\n'
                '[inputs.reference_trades]\nfile = "ref.csv"\nexit_price_col = "exit_price"\nrule_col = "rule"\nexit_reason_col = "exit_reason"\n'
                '[hygiene]\nexclude_if = [{ field = "tag", op = "eq", value = "manual", label = "manual_ops" }]\n'
                '[report]\nperiod = "month"\ntop_periods_n = 3\ntop_losers_n = 3\n',
                encoding="utf-8",
            )
            out_json = p / "out.json"
            out_zh = p / "out_zh.md"
            out_en = p / "out_en.md"
            self.assertEqual(main(["--config", str(p / "cfg.toml"), "--json", str(out_json), "--markdown", str(out_zh), "--lang", "zh"]), 0)
            self.assertEqual(main(["--config", str(p / "cfg.toml"), "--markdown", str(out_en), "--lang", "en"]), 0)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            expected_version = (Path(__file__).resolve().parents[1] / "VERSION").read_text(encoding="utf-8").strip()
            self.assertEqual(data["version"], expected_version)
            self.assertEqual(data["project"]["raw_trades"], 3)
            self.assertEqual(data["project"]["excluded_trades"], 1)
            self.assertEqual(data["project"]["total_trades"], 2)
            self.assertEqual(data["accounting"]["reconciliation"]["matched_count"], 1)
            self.assertIn("M0 数据卫生", out_zh.read_text(encoding="utf-8"))
            self.assertIn("M0 Accounting", out_en.read_text(encoding="utf-8"))

    def test_regressions_csv_bool_hygiene_bar_open_gap_rebate_er_multidomain_m3_and_oof_ci(self) -> None:
        # 1. CSV boolean/numeric hygiene matching (mirrors examples/live-autopsy.toml)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "t.csv").write_text(
                "trade_id,entry_ts,exit_ts,side,entry_price,return,fee,funding,notional,is_manual,tier\n"
                "T1,2026-01-01T00:00:00Z,2026-01-01T01:00:00Z,long,100,-0.01,-0.5,-1.2,1000,true,1\n"
                "T2,2026-01-01T02:00:00Z,2026-01-01T03:00:00Z,long,100,-0.01,0.5,0.2,1000,True,2\n"
                "T3,2026-01-01T04:00:00Z,2026-01-01T05:00:00Z,long,100,0.02,-0.3,-0.4,1000,false,2\n",
                encoding="utf-8",
            )
            loaded = load_trades(
                {
                    "file": "t.csv",
                    "fee_col": "fee",
                    "fee_unit": "amount",
                    "fee_sign": "cost_positive",
                    "funding_col": "funding",
                    "funding_unit": "amount",
                    "funding_sign": "cost_positive",
                    "notional_col": "notional",
                    "metadata_cols": {"ops": "is_manual", "tier": "tier"},
                },
                p,
            )
            # Negative cost under cost_positive is a rebate/income (+0.5, +1.2)
            self.assertAlmostEqual(loaded[0].fee_amount or 0.0, 0.5)
            self.assertAlmostEqual(loaded[0].funding_amount or 0.0, 1.2)
            inc, hyg = run_hygiene_filter(
                loaded,
                {"exclude_if": [{"field": "ops", "op": "eq", "value": True, "label": "manual"}]},
            )
            self.assertEqual(hyg["excluded_trade_count"], 2)
            self.assertEqual([t.trade_id for t in inc], ["T3"])

        # 2. bar_open gap must NOT leak future bar into window_hi_lo or misalign enclosing bar
        from price_utils import find_enclosing_bar_idx

        gap_bars = BarSeries(
            domain="ETH",
            ts_convention="bar_open",
            bar_seconds=3600.0,
            ts=[0.0, 7200.0],
            open=[100.0, 100.0],
            high=[101.0, 200.0],
            low=[99.0, 50.0],
            close=[100.0, 100.0],
        )
        self.assertIsNone(window_hi_lo(gap_bars, 3600.0, 7200.0))
        self.assertIsNone(find_enclosing_bar_idx(gap_bars, 3600.0))

        # 3. M7 period Kaufman ER bounded strictly in [0, 1]
        er_bars = {
            "ETH": BarSeries(
                domain="ETH",
                ts_convention="bar_open",
                bar_seconds=3600.0,
                ts=[1767225600.0, 1767229200.0],
                open=[100.0, 110.0],
                high=[110.0, 111.0],
                low=[100.0, 110.0],
                close=[110.0, 110.1],
            )
        }
        m7 = run_regime_and_period_attribution(
            [_make_trade("E1", 1767225600.0, 1767229200.0, ret=-0.01)],
            er_bars,
            None,
            {"available": False},
            _ANALYSIS_DEFAULTS,
            {"period": "month", "top_periods_n": 1, "top_losers_n": 0, "include_regime_slices": False},
        )
        er_val = m7["worst_periods"][0]["market_context"]["kaufman_er"]
        self.assertLessEqual(er_val, 1.0)
        self.assertGreaterEqual(er_val, 0.0)

        # 4. M3/M1 multi-domain identical trade_id must NOT collide or yield rebound_rate > 1.0
        b_dom = BarSeries(
            domain="ETH",
            ts_convention="bar_open",
            bar_seconds=3600.0,
            ts=[0.0, 3600.0, 7200.0],
            open=[100.0, 99.0, 99.0],
            high=[100.5, 99.5, 103.0],
            low=[99.0, 97.5, 98.8],
            close=[99.0, 99.0, 102.5],
        )
        b_sol = BarSeries(
            domain="SOL",
            ts_convention="bar_open",
            bar_seconds=3600.0,
            ts=[0.0, 3600.0, 7200.0],
            open=[100.0, 99.0, 99.0],
            high=[100.5, 99.5, 103.0],
            low=[99.0, 97.5, 98.8],
            close=[99.0, 99.0, 102.5],
        )
        t_eth = _make_trade("T1", 0.0, 4500.0, domain="ETH", ret=-0.02, exit_reason="anchor_stop", stop_price=98.0, mae=-0.025, mfe=0.001)
        t_sol = _make_trade("T1", 0.0, 4500.0, domain="SOL", ret=-0.02, exit_reason="anchor_stop", stop_price=98.0, mae=-0.025, mfe=0.001)
        m3_md, rec_keys = run_wick_sweep_audit(
            [t_eth, t_sol],
            {"ETH": b_dom, "SOL": b_sol},
            {"ETH": b_dom, "SOL": b_sol},
            _ANALYSIS_DEFAULTS,
            _THRESHOLD_DEFAULTS,
            return_domain_keys=True,
        )
        self.assertEqual(m3_md["reclaimed_count"], 2)
        self.assertLessEqual(m3_md["reclaimed_rebound_to_tp_rate"], 1.0)
        self.assertEqual(rec_keys, {("ETH", "T1"), ("SOL", "T1")})

        # 5. Config fail-closed on malformed TOML, string-instead-of-list, and be_cap < deadband
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "mal.toml").write_text("[project\nname = 'x'\n", encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_and_validate_config(p / "mal.toml")
            (p / "bad_list.toml").write_text(
                '[project]\nname="x"\n[inputs.trades]\nfile="t.csv"\n[analysis]\nanchor_stop_reasons = "anchor_stop"\n',
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError):
                load_and_validate_config(p / "bad_list.toml")
            (p / "bad_cap.toml").write_text(
                '[project]\nname="x"\n[inputs.trades]\nfile="t.csv"\n[analysis]\nloss_deadband = 0.01\nbreakeven_win_cap_pct = 0.002\n',
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError):
                load_and_validate_config(p / "bad_cap.toml")

        # 6. M6 Purged CV CI uses actual OOF count when overlapping holds skip folds
        overlap_trades = []
        fmap = {}
        for i in range(40):
            # Trade 0 spans [0, 38h], so fold 0's [t_min, t_max] overlaps trades 0..37 (<8 train left -> fold 0 skipped),
            # while folds 1..4 only purge trade 0 and still run -> exact partial OOF (32 < 40).
            ex = 38 * 3600.0 if i == 0 else (i + 0.5) * 3600.0
            r = 0.02 if i % 2 == 0 else -0.02
            overlap_trades.append(_make_trade(f"O{i}", i * 3600.0, ex, ret=r))
            fmap[("ETH", f"O{i}")] = [1.0 if i % 3 == 0 else (-1.0 if i % 2 == 1 else 0.2)]
        from io_loaders import FeatureTable

        ft_ov = FeatureTable(
            feature_names=["f1"],
            feature_groups={},
            rows_by_trade_id={},
            lookahead_checked=True,
            causality_status="verified_timestamp",
            rows_by_key=fmap,
        )
        m6_ov = run_meta_labeling(overlap_trades, ft_ov, _ANALYSIS_DEFAULTS, _THRESHOLD_DEFAULTS)
        self.assertGreater(m6_ov["purged_cv_oof_n"], 0)
        self.assertLess(m6_ov["purged_cv_oof_n"], 40)
        self.assertIsNotNone(m6_ov["purged_cv_oof_auc_ci_95"])
        # Verify CI is strictly wider than what naive full-N (20 pos, 20 neg) would compute
        naive_ci = auc_ci_hanley_mcneil(m6_ov["purged_cv_oof_auc"], 20, 20)
        assert naive_ci is not None
        self.assertGreater(
            m6_ov["purged_cv_oof_auc_ci_95"][1] - m6_ov["purged_cv_oof_auc_ci_95"][0],
            naive_ci[1] - naive_ci[0],
        )

    def test_v021_gross_label_isolation_right_censoring_folds_and_version_fail_closed(self) -> None:
        from io_loaders import FeatureTable
        from modules_price import run_edge_ratio
        from price_utils import compute_post_exit_horizons
        import trade_autopsy as ta_mod

        # 1. M6 gross_above_deadband must exclude trades without gross_ret instead of falling back to net return
        trades_g = []
        fmap_g = {}
        for i in range(40):
            gr = 0.02 if i == 0 else None
            r = 0.02 if i % 2 == 0 else -0.02
            trades_g.append(_make_trade(f"G{i}", i * 7200.0, i * 7200.0 + 3600.0, ret=r, gross_ret=gr))
            fmap_g[("ETH", f"G{i}")] = [1.0 if i % 2 == 0 else -1.0]
        ft_g = FeatureTable(
            feature_names=["f1"],
            feature_groups={},
            rows_by_trade_id={},
            lookahead_checked=True,
            causality_status="verified_timestamp",
            rows_by_key=fmap_g,
        )
        m6_g = run_meta_labeling(
            trades_g, ft_g, {**_ANALYSIS_DEFAULTS, "meta_label_mode": "gross_above_deadband"}, _THRESHOLD_DEFAULTS
        )
        self.assertEqual(m6_g["status"], "insufficient_sample")
        self.assertEqual(m6_g["excluded_missing_gross_ret"], 39)
        self.assertEqual(m6_g["matched_trades"], 1)

        # 2. Right-censored 12h post-exit & M2 horizon (only 1h of bars remaining) must be counted as truncated/censored
        loser = _make_trade("L1", 0.0, 3600.0, side=1, entry_price=100.0, ret=-0.02, exit_price=98.0)
        short_bars = {
            "ETH": BarSeries(
                domain="ETH",
                ts_convention="bar_open",
                bar_seconds=3600.0,
                ts=[0.0, 3600.0],
                open=[100.0, 98.0],
                high=[100.5, 98.5],
                low=[98.0, 97.5],
                close=[98.0, 98.0],
            )
        }
        pe = compute_post_exit_horizons([loser], short_bars, [1.0, 12.0], tp1_pct=0.02)
        self.assertEqual(pe["1h"]["checked_losers"], 1)
        self.assertEqual(pe["1h"]["truncated_losers"], 0)
        self.assertEqual(pe["12h"]["checked_losers"], 0)
        self.assertEqual(pe["12h"]["truncated_losers"], 1)
        self.assertEqual(pe["12h"]["coverage_rate"], 0.0)

        m2_res = run_edge_ratio(
            [loser], short_bars, short_bars, {**_ANALYSIS_DEFAULTS, "edge_horizons_hours": [1.0, 12.0]}, _THRESHOLD_DEFAULTS
        )
        self.assertEqual(m2_res["censored_trades_by_horizon"]["12h"], 1)
        self.assertIsNone(m2_res["overall_raw_edge_ratio"]["12h"])

        # 3. M6 reports requested vs fitted vs skipped folds when all folds are purged below min train size
        all_ov = [_make_trade(f"A{i}", 0.0, 100000.0, ret=(0.02 if i % 2 == 0 else -0.02)) for i in range(40)]
        fmap_a = {("ETH", f"A{i}"): [float(i % 2)] for i in range(40)}
        ft_a = FeatureTable(
            feature_names=["f1"],
            feature_groups={},
            rows_by_trade_id={},
            lookahead_checked=True,
            causality_status="verified_timestamp",
            rows_by_key=fmap_a,
        )
        m6_zero = run_meta_labeling(all_ov, ft_a, {**_ANALYSIS_DEFAULTS, "cv_folds": 5}, _THRESHOLD_DEFAULTS)
        self.assertEqual(m6_zero["status"], "insufficient_sample")
        self.assertEqual(m6_zero["purged_cv_folds_requested"], 5)
        self.assertEqual(m6_zero["purged_cv_folds_fitted"], 0)
        self.assertEqual(m6_zero["purged_cv_folds_skipped"], 5)

        # 4. Missing VERSION file fails closed instead of silently falling back to "0.2.0"
        with tempfile.TemporaryDirectory() as td:
            fake_scripts = Path(td) / "scripts"
            fake_scripts.mkdir()
            (Path(td) / "t.csv").write_text(
                "trade_id,entry_ts,exit_ts,side,entry_price,return\n"
                "T1,2026-01-01T00:00:00Z,2026-01-01T01:00:00Z,long,100,-0.01\n",
                encoding="utf-8",
            )
            orig_dir = ta_mod._SCRIPT_DIR
            try:
                ta_mod._SCRIPT_DIR = fake_scripts
                with self.assertRaises(RuntimeError):
                    ta_mod.run_autopsy(
                        {
                            "project": {"name": "x", "description": ""},
                            "inputs": {"trades": {"file": "t.csv"}},
                            "hygiene": {"exclude_if": []},
                            "reconciliation": {},
                            "analysis": {**_ANALYSIS_DEFAULTS},
                            "thresholds": {**_THRESHOLD_DEFAULTS},
                            "report": {"period": "month", "top_periods_n": 0, "top_losers_n": 0, "include_regime_slices": False},
                        },
                        Path(td),
                    )
            finally:
                ta_mod._SCRIPT_DIR = orig_dir


if __name__ == "__main__":
    unittest.main()
