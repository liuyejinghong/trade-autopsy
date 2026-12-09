"""Sequence forensic modules: M4 Loss Clustering (Wald-Wolfowitz) and M5 Whipsaw Attribution."""

from __future__ import annotations

from collections import deque
from typing import Any

from io_loaders import BarSeries, TradeRecord
from modules_price import _favorable_adverse, window_hi_lo
from stats_core import lag1_autocorr, mean, wald_wolfowitz_runs_test


def _summarize_bucket(items: list[TradeRecord], deadband: float) -> dict[str, Any]:
    if not items:
        return {"n": 0, "win_rate": None, "mean_ret_pct": None, "sum_ret_pct": 0.0}
    wins = sum(1 for t in items if t.ret > deadband)
    return {
        "n": len(items),
        "win_rate": round(wins / len(items), 4),
        "mean_ret_pct": round(mean([t.ret for t in items]) * 100.0, 3),
        "sum_ret_pct": round(sum(t.ret for t in items) * 100.0, 2),
    }


def run_loss_clustering(
    trades: list[TradeRecord],
    analysis: dict[str, Any],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """M4: Wald-Wolfowitz (1940) runs test + conditional post-streak expectancy without false cross-domain splicing."""
    if len(trades) < 6:
        return {"status": "unavailable", "reason": "fewer than 6 trades available"}

    deadband = float(analysis["loss_deadband"])
    win_sec = float(analysis["rolling_loss_window_hours"]) * 3600.0
    runs_alpha = float(thresholds["runs_p_warning"])
    pool_domains = bool(analysis.get("m4_pool_domains", False))

    by_dom: dict[str, list[TradeRecord]] = {}
    for t in trades:
        by_dom.setdefault(t.domain, []).append(t)

    dom_runs: dict[str, Any] = {}
    streak_buckets: dict[str, list[TradeRecord]] = {"0": [], "1": [], "2": [], "3+": []}
    window_buckets: dict[str, list[TradeRecord]] = {"0": [], "1": [], "2+": []}

    isolated_loss_sum = 0.0
    cluster3_loss_sum = 0.0
    total_loss_sum = 0.0
    significant_domains: list[str] = []

    for dom, dtrades in sorted(by_dom.items()):
        dtrades_sorted = sorted(dtrades, key=lambda t: (t.entry_ts, t.exit_ts, t.trade_id))
        bin_seq = [1 if t.ret < -deadband else 0 for t in dtrades_sorted]
        rets = [t.ret for t in dtrades_sorted]
        rt = wald_wolfowitz_runs_test(bin_seq)
        rt["return_lag1_autocorr"] = round(ac, 4) if (ac := lag1_autocorr(rets)) is not None else None
        dom_runs[dom] = rt
        if (
            rt["n"] >= 6
            and rt["z_stat"] is not None
            and rt["p_value"] is not None
            and rt["z_stat"] < 0
            and rt["p_value"] < runs_alpha
        ):
            significant_domains.append(dom)

        cur_streak = 0
        recent_loss_exits: deque[float] = deque()
        for t, is_loss in zip(dtrades_sorted, bin_seq):
            skey = "3+" if cur_streak >= 3 else str(cur_streak)
            streak_buckets[skey].append(t)
            while recent_loss_exits and (t.entry_ts - recent_loss_exits[0]) > win_sec:
                recent_loss_exits.popleft()
            wcnt = len(recent_loss_exits)
            wkey = "2+" if wcnt >= 2 else str(wcnt)
            window_buckets[wkey].append(t)
            if is_loss:
                cur_streak += 1
                recent_loss_exits.append(t.exit_ts)
            else:
                cur_streak = 0

        i = 0
        n_d = len(dtrades_sorted)
        while i < n_d:
            if bin_seq[i] == 0:
                i += 1
                continue
            j = i
            while j < n_d and bin_seq[j] == 1:
                j += 1
            run_len = j - i
            run_loss = sum(dtrades_sorted[k].ret for k in range(i, j))
            total_loss_sum += run_loss
            if run_len == 1:
                isolated_loss_sum += run_loss
            elif run_len >= 3:
                cluster3_loss_sum += run_loss
            i = j

    # Avoid splicing independent domains into a fake contiguous runs sequence
    if len(dom_runs) == 1:
        overall_runs = dict(dom_runs[next(iter(dom_runs))])
        overall_runs["scope"] = "single_domain"
        significant_clustering = bool(significant_domains)
    elif pool_domains:
        chrono = sorted(trades, key=lambda t: (t.entry_ts, t.exit_ts, t.domain, t.trade_id))
        bin_all = [1 if t.ret < -deadband else 0 for t in chrono]
        ret_all = [t.ret for t in chrono]
        overall_runs = wald_wolfowitz_runs_test(bin_all)
        overall_runs["return_lag1_autocorr"] = (
            round(ac, 4) if (ac := lag1_autocorr(ret_all)) is not None else None
        )
        overall_runs["scope"] = "chronological_pooled"
        z_val, p_val = overall_runs.get("z_stat"), overall_runs.get("p_value")
        significant_clustering = bool(z_val is not None and p_val is not None and z_val < 0 and p_val < runs_alpha)
    else:
        total_n = sum(r["n"] for r in dom_runs.values())
        total_losses = sum(r["n_losses"] for r in dom_runs.values())
        overall_runs = {
            "scope": "per_domain_only",
            "n": total_n,
            "n_losses": total_losses,
            "n_non_losses": total_n - total_losses,
            "observed_runs": None,
            "expected_runs": None,
            "z_stat": None,
            "p_value": None,
            "lag1_autocorr": None,
            "return_lag1_autocorr": None,
            "significant_domains": significant_domains,
            "note": (
                "Multi-domain runs are evaluated per domain without concatenating separate assets; "
                "set analysis.m4_pool_domains=true only when domains share a single chronological state."
            ),
        }
        significant_clustering = bool(significant_domains)

    streak_summary = {k: _summarize_bucket(v, deadband) for k, v in streak_buckets.items()}
    window_summary = {k: _summarize_bucket(v, deadband) for k, v in window_buckets.items()}

    m0 = streak_summary["0"]["mean_ret_pct"]
    m2 = streak_summary["2"]["mean_ret_pct"]
    m3 = streak_summary["3+"]["mean_ret_pct"]
    post_streak_stronger = bool(
        m0 is not None and ((m2 is not None and m2 > m0) or (m3 is not None and m3 > m0))
    )
    cooldown_likely_harmful = (not significant_clustering) and post_streak_stronger

    if significant_clustering:
        status = "warning"
    elif cooldown_likely_harmful:
        status = "caution"
    else:
        status = "clear"

    denom = abs(total_loss_sum)
    return {
        "status": status,
        "overall_runs_test": overall_runs,
        "by_domain_runs_test": dom_runs,
        "significant_domains": significant_domains,
        "isolated_loss_share": round(abs(isolated_loss_sum) / denom, 4) if denom > 1e-12 else 0.0,
        "streak3plus_loss_share": round(abs(cluster3_loss_sum) / denom, 4) if denom > 1e-12 else 0.0,
        "conditional_by_prior_loss_streak": streak_summary,
        "conditional_by_rolling_window_losses": {
            "window_hours": float(analysis["rolling_loss_window_hours"]),
            "buckets": window_summary,
        },
        "significant_loss_clustering": significant_clustering,
        "cooldown_likely_harmful": cooldown_likely_harmful,
    }


def run_whipsaw_attribution(
    trades: list[TradeRecord],
    fine_bars_by_domain: dict[str, BarSeries] | None,
    analysis: dict[str, Any],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """M5: Post-trade reverse / whipsaw 'double-hit' attribution matrix."""
    deadband = float(analysis["loss_deadband"])
    rev_reasons = {r.strip().lower() for r in analysis["reverse_exit_reasons"]}
    max_gap = float(analysis["whipsaw_max_gap_seconds"])
    horizon_sec = float(analysis["post_exit_horizon_hours"]) * 3600.0
    rebound_pct = float(analysis["post_exit_rebound_pct"])

    if not rev_reasons:
        return {"status": "unavailable", "reason": "analysis.reverse_exit_reasons is empty"}

    all_losers = [t for t in trades if t.ret < -deadband]
    total_gross_loss = sum(t.ret for t in all_losers)
    if not all_losers or abs(total_gross_loss) <= 1e-12:
        return {"status": "clear", "reverse_losing_exits": 0, "top_toxic_pairs": []}

    by_dom: dict[str, list[TradeRecord]] = {}
    for t in trades:
        by_dom.setdefault(t.domain, []).append(t)

    rev_losers = 0
    rev_loss_sum = 0.0
    pre_tp_known = 0
    pre_tp_count = 0
    paired_count = 0
    double_hit_count = 0
    double_hit_combined_loss = 0.0
    old_dir_rebound_checked = 0
    old_dir_rebound_hits = 0
    pair_stats: dict[str, dict[str, Any]] = {}

    for dom, dtrades in sorted(by_dom.items()):
        ds = sorted(dtrades, key=lambda t: (t.entry_ts, t.exit_ts, t.trade_id))
        fbars = (fine_bars_by_domain or {}).get(dom)
        for i, prev in enumerate(ds):
            if prev.ret >= -deadband or prev.exit_reason.strip().lower() not in rev_reasons:
                continue
            rev_losers += 1
            rev_loss_sum += prev.ret
            if prev.tp_reached is not None:
                pre_tp_known += 1
                if not prev.tp_reached:
                    pre_tp_count += 1

            if fbars is not None:
                hl = window_hi_lo(fbars, prev.exit_ts, prev.exit_ts + horizon_sec)
                if hl is not None:
                    old_dir_rebound_checked += 1
                    fav, _ = _favorable_adverse(prev.side, prev.entry_price, hl[0], hl[1])
                    if fav >= rebound_pct:
                        old_dir_rebound_hits += 1

            if i + 1 < len(ds):
                nxt = ds[i + 1]
                gap = nxt.entry_ts - prev.exit_ts
                if 0.0 <= gap <= max_gap and nxt.side != prev.side:
                    paired_count += 1
                    is_dh = nxt.ret < -deadband
                    if is_dh:
                        double_hit_count += 1
                        double_hit_combined_loss += prev.ret + nxt.ret
                    pkey = f"{prev.rule} -> {nxt.rule}"
                    ps = pair_stats.setdefault(
                        pkey,
                        {"paired_count": 0, "double_hit_count": 0, "prev_loss_pct": 0.0, "combined_dh_loss_pct": 0.0},
                    )
                    ps["paired_count"] += 1
                    ps["prev_loss_pct"] += prev.ret * 100.0
                    if is_dh:
                        ps["double_hit_count"] += 1
                        ps["combined_dh_loss_pct"] += (prev.ret + nxt.ret) * 100.0

    if rev_losers == 0:
        return {"status": "clear", "reverse_losing_exits": 0, "gross_loss_share": 0.0, "top_toxic_pairs": []}

    dh_rate = (double_hit_count / paired_count) if paired_count > 0 else 0.0
    loss_share = abs(rev_loss_sum) / abs(total_gross_loss)

    top_pairs = []
    toxic_items = [(k, ps) for k, ps in pair_stats.items() if ps["double_hit_count"] > 0]
    for pkey, ps in sorted(toxic_items, key=lambda kv: kv[1]["combined_dh_loss_pct"])[:10]:
        top_pairs.append(
            {
                "pair": pkey,
                "paired_count": ps["paired_count"],
                "double_hit_count": ps["double_hit_count"],
                "double_hit_rate": round(ps["double_hit_count"] / ps["paired_count"], 4),
                "prev_loss_pct": round(ps["prev_loss_pct"], 2),
                "combined_double_hit_loss_pct": round(ps["combined_dh_loss_pct"], 2),
            }
        )

    if dh_rate >= thresholds["whipsaw_double_hit_warning"]:
        status = "warning"
    elif dh_rate >= thresholds["whipsaw_double_hit_caution"]:
        status = "caution"
    else:
        status = "clear"

    return {
        "status": status,
        "reverse_losing_exits": rev_losers,
        "reverse_gross_loss_pct": round(rev_loss_sum * 100.0, 2),
        "gross_loss_share": round(loss_share, 4),
        "pre_tp_share": round(pre_tp_count / pre_tp_known, 4) if pre_tp_known > 0 else None,
        "paired_opposite_entries": paired_count,
        "double_hit_count": double_hit_count,
        "double_hit_rate": round(dh_rate, 4),
        "double_hit_combined_loss_pct": round(double_hit_combined_loss * 100.0, 2),
        "old_direction_post_exit_rebound_rate": (
            round(old_dir_rebound_hits / old_dir_rebound_checked, 4) if old_dir_rebound_checked > 0 else None
        ),
        "top_toxic_pairs": top_pairs,
    }
