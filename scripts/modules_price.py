"""Price-path forensic modules: M1 MAE/MFE Taxonomy, M2 Entry Edge Ratio, M3 Wick-Sweep Audit."""

from __future__ import annotations

import bisect
import math
from typing import Any

from io_loaders import BarSeries, TradeRecord
from stats_core import mean, quantile


def _window_hi_lo(bars: BarSeries, t_start: float, t_end: float) -> tuple[float, float] | None:
    """Return (max_high, min_low) for bars overlapping [t_start, t_end] in O(log B + K)."""
    ts = bars.ts
    if not ts or t_end < t_start:
        return None
    if bars.ts_convention == "bar_close":
        # Bar i covers (ts[i] - bar_seconds, ts[i]]
        i0 = bisect.bisect_right(ts, t_start)
        i1 = bisect.bisect_right(ts, t_end + bars.bar_seconds - 1e-6)
        if i0 > 0 and ts[i0 - 1] >= t_start:
            i0 -= 1
    else:
        # bar_open: Bar i covers [ts[i], ts[i] + bar_seconds)
        i0 = bisect.bisect_right(ts, t_start) - 1
        if i0 < 0:
            i0 = 0
        # If bar i0 ended strictly before t_start, advance
        if ts[i0] + bars.bar_seconds <= t_start and i0 + 1 < len(ts):
            i0 += 1
        i1 = bisect.bisect_left(ts, t_end) if t_end > t_start else bisect.bisect_right(ts, t_end)
        if i1 <= i0 and i0 < len(ts) and ts[i0] <= t_end:
            i1 = i0 + 1
    if i0 >= len(ts) or i1 <= i0:
        return None
    hi = max(bars.high[i0:i1])
    lo = min(bars.low[i0:i1])
    return hi, lo


def _find_enclosing_bar_idx(bars: BarSeries, ts_val: float) -> int | None:
    """Locate the anchor bar enclosing ts_val respecting explicit bar_open vs bar_close convention."""
    ts = bars.ts
    if not ts:
        return None
    if bars.ts_convention == "bar_close":
        # Bar i covers (ts[i] - bar_seconds, ts[i]]
        idx = bisect.bisect_left(ts, ts_val)
        if idx < len(ts) and (ts[idx] - bars.bar_seconds) < ts_val <= ts[idx] + 1e-6:
            return idx
        return None
    # bar_open: Bar i covers [ts[i], ts[i] + bar_seconds)
    idx = bisect.bisect_right(ts, ts_val) - 1
    if 0 <= idx < len(ts) and ts[idx] - 1e-6 <= ts_val < ts[idx] + bars.bar_seconds + 1e-6:
        return idx
    return None


def _compute_atr_series(bars: BarSeries, period: int = 14) -> list[float | None]:
    n = len(bars.ts)
    if n < period:
        return [None] * n
    trs: list[float] = []
    for i in range(n):
        hl = bars.high[i] - bars.low[i]
        if i == 0:
            trs.append(hl)
        else:
            pc = bars.close[i - 1]
            trs.append(max(hl, abs(bars.high[i] - pc), abs(bars.low[i] - pc)))
    atrs: list[float | None] = [None] * n
    win_sum = sum(trs[:period])
    atrs[period - 1] = win_sum / period
    for i in range(period, n):
        win_sum += trs[i] - trs[i - period]
        atrs[i] = win_sum / period
    return atrs


def _favorable_adverse(side: int, entry_price: float, hi: float, lo: float) -> tuple[float, float]:
    """Return (mfe >= 0, mae <= 0) as decimals relative to entry_price."""
    if side > 0:
        fav = max(0.0, (hi - entry_price) / entry_price)
        adv = min(0.0, (lo - entry_price) / entry_price)
    else:
        fav = max(0.0, (entry_price - lo) / entry_price)
        adv = min(0.0, (entry_price - hi) / entry_price)
    return fav, adv


def run_wick_sweep_audit(
    trades: list[TradeRecord],
    anchor_bars_by_domain: dict[str, BarSeries] | None,
    fine_bars_by_domain: dict[str, BarSeries] | None,
    analysis: dict[str, Any],
    thresholds: dict[str, float],
) -> tuple[dict[str, Any], set[str]]:
    """M3: Intrabar wick-sweep / stop-run audit on structural/anchor stops.

    Returns (module_dict, reclaimed_trade_ids) so M1 can classify wick_sweep_stop consistently.
    """
    if not anchor_bars_by_domain:
        return {"status": "unavailable", "reason": "inputs.ohlcv_anchor not provided"}, set()

    deadband = float(analysis["loss_deadband"])
    stop_reasons = {r.strip().lower() for r in analysis["anchor_stop_reasons"]}
    horizon_sec = float(analysis["post_exit_horizon_hours"]) * 3600.0
    tp1_pct = float(analysis["tp1_threshold_pct"])
    hard_sl_pct = float(analysis["hard_stop_pct"])
    buf_pcts = [float(b) for b in analysis["buffer_test_pcts"]]

    losers = [t for t in trades if t.ret < -deadband]
    if stop_reasons:
        candidates = [t for t in losers if t.exit_reason.strip().lower() in stop_reasons]
    else:
        candidates = [t for t in losers if t.stop_price is not None]

    if not candidates:
        return {
            "status": "unavailable",
            "reason": "no losing trades matched analysis.anchor_stop_reasons or stop_price_col",
        }, set()

    reclaimed_ids: set[str] = set()
    reclaimed_rebound_tp = 0
    true_break_intrabar_rets: list[float] = []
    true_break_close_rets: list[float] = []
    buf_saved_counts = {b: 0 for b in buf_pcts}
    audited_n = 0
    total_gross_loss = sum(t.ret for t in candidates)

    for t in candidates:
        abars = anchor_bars_by_domain.get(t.domain)
        if abars is None:
            continue
        bidx = _find_enclosing_bar_idx(abars, t.exit_ts)
        if bidx is None:
            continue
        audited_n += 1
        stop_lvl = t.stop_price
        if stop_lvl is None:
            if t.exit_price is not None:
                stop_lvl = t.exit_price
            else:
                stop_lvl = t.entry_price * (1.0 + t.side * t.ret)

        bar_close = abars.close[bidx]
        bar_hi = abars.high[bidx]
        bar_lo = abars.low[bidx]

        reclaimed = (bar_close > stop_lvl) if t.side > 0 else (bar_close < stop_lvl)
        if reclaimed:
            reclaimed_ids.add(t.trade_id)
            # Check post-exit rebound to tp1_pct without breaching hard_sl_pct
            fbars = (fine_bars_by_domain or {}).get(t.domain) or abars
            hl = _window_hi_lo(fbars, t.exit_ts, t.exit_ts + horizon_sec)
            if hl is not None:
                fav, adv = _favorable_adverse(t.side, t.entry_price, hl[0], hl[1])
                if fav >= tp1_pct and abs(adv) < hard_sl_pct:
                    reclaimed_rebound_tp += 1
        else:
            close_ret = t.side * (bar_close - t.entry_price) / t.entry_price
            true_break_intrabar_rets.append(t.ret)
            true_break_close_rets.append(close_ret)

        # Fixed-buffer survival check on enclosing bar extreme
        for b in buf_pcts:
            if t.side > 0:
                buf_lvl = stop_lvl * (1.0 - b)
                if bar_lo > buf_lvl:
                    buf_saved_counts[b] += 1
            else:
                buf_lvl = stop_lvl * (1.0 + b)
                if bar_hi < buf_lvl:
                    buf_saved_counts[b] += 1

    if audited_n == 0:
        return {"status": "unavailable", "reason": "no anchor-stop exits aligned with inputs.ohlcv_anchor"}, set()

    reclaim_rate = len(reclaimed_ids) / audited_n
    rebound_rate = (reclaimed_rebound_tp / len(reclaimed_ids)) if reclaimed_ids else 0.0
    avg_tb_intra = mean(true_break_intrabar_rets)
    avg_tb_close = mean(true_break_close_rets)
    extra_tb_loss = avg_tb_close - avg_tb_intra  # negative when waiting for close loses more

    if reclaim_rate >= thresholds["wick_reclaim_warning"]:
        status = "warning"
    elif reclaim_rate >= thresholds["wick_reclaim_caution"]:
        status = "caution"
    else:
        status = "clear"

    return {
        "status": status,
        "audited_stop_losses": audited_n,
        "gross_loss_pct": round(total_gross_loss * 100.0, 2),
        "reclaimed_count": len(reclaimed_ids),
        "wick_reclaim_rate": round(reclaim_rate, 4),
        "reclaimed_rebound_to_tp_count": reclaimed_rebound_tp,
        "reclaimed_rebound_to_tp_rate": round(rebound_rate, 4),
        "true_breakout_count": len(true_break_intrabar_rets),
        "true_breakout_avg_intrabar_ret_pct": round(avg_tb_intra * 100.0, 3),
        "true_breakout_avg_bar_close_ret_pct": round(avg_tb_close * 100.0, 3),
        "true_breakout_extra_loss_pct": round(extra_tb_loss * 100.0, 3),
        "fixed_buffer_saved_rates": {
            f"{b * 100:.2f}%": round(buf_saved_counts[b] / audited_n, 4) for b in buf_pcts
        },
        "tradeoff_note": (
            "High wick reclaim does NOT guarantee close-confirmed stops win net: "
            "compare reclaimed rebound value against true-breakout extra loss and hard-stop tail risk in a stateful backtester."
        ),
    }, reclaimed_ids


def run_mae_mfe_taxonomy(
    trades: list[TradeRecord],
    fine_bars_by_domain: dict[str, BarSeries] | None,
    reclaimed_ids: set[str],
    analysis: dict[str, Any],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """M1: John Sweeney (1985) intrabar MAE/MFE 4-way loss taxonomy."""
    has_precomputed = any(t.mae is not None and t.mfe is not None for t in trades)
    if not fine_bars_by_domain and not has_precomputed:
        return {
            "status": "unavailable",
            "reason": "neither inputs.ohlcv_fine nor precomputed mae_col/mfe_col provided",
        }

    deadband = float(analysis["loss_deadband"])
    inst_mfe_thr = float(analysis["instant_adverse_mfe_pct"])
    tp1_pct = float(analysis["tp1_threshold_pct"])
    fric_cap = float(analysis["friction_loss_cap_pct"])
    horizon_sec = float(analysis["post_exit_horizon_hours"]) * 3600.0
    rebound_pct = float(analysis["post_exit_rebound_pct"])

    win_mfes: list[float] = []
    win_maes: list[float] = []
    loss_mfes: list[float] = []
    loss_maes: list[float] = []

    buckets: dict[str, dict[str, Any]] = {
        k: {"count": 0, "gross_loss_pct": 0.0, "post_exit_rebound_count": 0, "post_exit_checked": 0}
        for k in ("instant_adverse", "micro_profit_reversal", "wick_sweep_stop", "post_tp_friction")
    }
    by_rule: dict[str, dict[str, Any]] = {}

    total_losers = 0
    total_gross_loss = 0.0
    computed_trades = 0

    for t in trades:
        mfe, mae = t.mfe, t.mae
        fbars = (fine_bars_by_domain or {}).get(t.domain)
        if (mfe is None or mae is None) and fbars is not None:
            hl = _window_hi_lo(fbars, t.entry_ts, t.exit_ts)
            if hl is not None:
                mfe, mae = _favorable_adverse(t.side, t.entry_price, hl[0], hl[1])
        if mfe is None or mae is None:
            continue
        computed_trades += 1
        if t.ret >= -deadband:
            win_mfes.append(mfe)
            win_maes.append(mae)
            continue

        total_losers += 1
        total_gross_loss += t.ret
        loss_mfes.append(mfe)
        loss_maes.append(mae)

        if (t.tp_reached is True) or (t.tp_reached is None and mfe >= tp1_pct and abs(t.ret) <= fric_cap):
            cat = "post_tp_friction"
        elif t.trade_id in reclaimed_ids:
            cat = "wick_sweep_stop"
        elif mfe < inst_mfe_thr:
            cat = "instant_adverse"
        else:
            cat = "micro_profit_reversal"

        b = buckets[cat]
        b["count"] += 1
        b["gross_loss_pct"] += t.ret * 100.0
        if fbars is not None:
            post_hl = _window_hi_lo(fbars, t.exit_ts, t.exit_ts + horizon_sec)
            if post_hl is not None:
                b["post_exit_checked"] += 1
                pfav, _ = _favorable_adverse(t.side, t.entry_price, post_hl[0], post_hl[1])
                if pfav >= rebound_pct:
                    b["post_exit_rebound_count"] += 1

        rr = by_rule.setdefault(
            t.rule,
            {"losing_trades": 0, "gross_loss_pct": 0.0, "instant_adverse": 0, "micro_profit_reversal": 0, "wick_sweep_stop": 0, "post_tp_friction": 0},
        )
        rr["losing_trades"] += 1
        rr["gross_loss_pct"] += t.ret * 100.0
        rr[cat] += 1

    if total_losers == 0:
        return {"status": "clear", "computed_trades": computed_trades, "losing_trades": 0, "taxonomy": {}}

    denom = abs(total_gross_loss * 100.0)
    tax_out: dict[str, Any] = {}
    for k, b in buckets.items():
        share = abs(b["gross_loss_pct"]) / denom if denom > 1e-12 else 0.0
        tax_out[k] = {
            "count": b["count"],
            "count_share": round(b["count"] / total_losers, 4),
            "gross_loss_pct": round(b["gross_loss_pct"], 2),
            "loss_share": round(share, 4),
            "post_exit_rebound_rate": (
                round(b["post_exit_rebound_count"] / b["post_exit_checked"], 4)
                if b["post_exit_checked"] > 0
                else None
            ),
        }

    for rr in by_rule.values():
        rr["gross_loss_pct"] = round(rr["gross_loss_pct"], 2)
    sorted_rules = dict(sorted(by_rule.items(), key=lambda kv: kv[1]["gross_loss_pct"]))

    inst_share = tax_out["instant_adverse"]["loss_share"]
    wick_share = tax_out["wick_sweep_stop"]["loss_share"]
    if wick_share >= thresholds["wick_loss_share_warning"] or inst_share >= thresholds["instant_adverse_warning"]:
        status = "warning"
    elif wick_share >= thresholds["wick_loss_share_caution"] or inst_share >= thresholds["instant_adverse_caution"]:
        status = "caution"
    else:
        status = "clear"

    return {
        "status": status,
        "computed_trades": computed_trades,
        "losing_trades": total_losers,
        "total_gross_loss_pct": round(total_gross_loss * 100.0, 2),
        "taxonomy": tax_out,
        "excursion_quantiles_pct": {
            "winners_mfe": {k: round((quantile(win_mfes, q) or 0.0) * 100.0, 3) for k, q in (("p25", 0.25), ("p50", 0.50), ("p75", 0.75))},
            "winners_mae": {k: round((quantile(win_maes, q) or 0.0) * 100.0, 3) for k, q in (("p25", 0.25), ("p50", 0.50), ("p75", 0.75))},
            "losers_mfe": {k: round((quantile(loss_mfes, q) or 0.0) * 100.0, 3) for k, q in (("p25", 0.25), ("p50", 0.50), ("p75", 0.75))},
            "losers_mae": {k: round((quantile(loss_maes, q) or 0.0) * 100.0, 3) for k, q in (("p25", 0.25), ("p50", 0.50), ("p75", 0.75))},
        },
        "by_rule": sorted_rules,
    }


def run_edge_ratio(
    trades: list[TradeRecord],
    fine_bars_by_domain: dict[str, BarSeries] | None,
    anchor_bars_by_domain: dict[str, BarSeries] | None,
    analysis: dict[str, Any],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """M2: Curtis Faith (2007) Exit-Independent Entry Edge Ratio (raw & ATR-normalized)."""
    bars_map = fine_bars_by_domain or anchor_bars_by_domain
    if not bars_map:
        return {"status": "unavailable", "reason": "neither inputs.ohlcv_fine nor inputs.ohlcv_anchor provided"}

    horizons = [float(h) for h in analysis["edge_horizons_hours"]]
    min_rule_n = int(analysis["min_rule_trades"])
    atr_period = int(analysis["atr_period"])
    er_warn = float(thresholds["edge_ratio_warning"])

    atr_lookup: dict[str, tuple[BarSeries, list[float | None]]] = {}
    if anchor_bars_by_domain:
        for dom, ab in anchor_bars_by_domain.items():
            atr_lookup[dom] = (ab, _compute_atr_series(ab, atr_period))

    def _entry_atr(t: TradeRecord) -> float | None:
        pair = atr_lookup.get(t.domain)
        if pair is None:
            return None
        ab, atrs = pair
        # Strictly causal ATR from last bar closed <= entry_ts
        if ab.ts_convention == "bar_close":
            idx = bisect.bisect_right(ab.ts, t.entry_ts) - 1
        else:
            idx = bisect.bisect_right(ab.ts, t.entry_ts - ab.bar_seconds) - 1
        if 0 <= idx < len(atrs) and atrs[idx] is not None and atrs[idx] > 1e-12:
            return atrs[idx]
        return None

    overall_raw: dict[str, tuple[list[float], list[float]]] = {f"{h:g}h": ([], []) for h in horizons}
    overall_atr: dict[str, tuple[list[float], list[float]]] = {f"{h:g}h": ([], []) for h in horizons}
    rule_raw: dict[str, dict[str, tuple[list[float], list[float]]]] = {}
    rule_counts: dict[str, int] = {}

    for t in trades:
        bars = bars_map.get(t.domain)
        if bars is None:
            continue
        rule_counts[t.rule] = rule_counts.get(t.rule, 0) + 1
        rr = rule_raw.setdefault(t.rule, {f"{h:g}h": ([], []) for h in horizons})
        atr_val = _entry_atr(t)
        for h in horizons:
            hkey = f"{h:g}h"
            hl = _window_hi_lo(bars, t.entry_ts, t.entry_ts + h * 3600.0)
            if hl is None:
                continue
            fav, adv = _favorable_adverse(t.side, t.entry_price, hl[0], hl[1])
            adv_mag = abs(adv)
            overall_raw[hkey][0].append(fav)
            overall_raw[hkey][1].append(adv_mag)
            rr[hkey][0].append(fav)
            rr[hkey][1].append(adv_mag)
            if atr_val is not None:
                atr_pct = atr_val / t.entry_price
                overall_atr[hkey][0].append(fav / atr_pct)
                overall_atr[hkey][1].append(adv_mag / atr_pct)

    def _ratio(favs: list[float], advs: list[float]) -> float | None:
        if not favs or not advs:
            return None
        ma = mean(advs)
        if ma <= 1e-12:
            return None
        return round(mean(favs) / ma, 4)

    overall_raw_er = {hk: _ratio(*overall_raw[hk]) for hk in overall_raw}
    overall_atr_er = {hk: _ratio(*overall_atr[hk]) for hk in overall_atr} if atr_lookup else None

    by_rule_out: dict[str, Any] = {}
    adverse_rules: list[str] = []
    for rname, hmap in sorted(rule_raw.items()):
        cnt = rule_counts.get(rname, 0)
        if cnt < min_rule_n:
            continue
        ers = {hk: _ratio(*hmap[hk]) for hk in hmap}
        valid_ers = [v for v in ers.values() if v is not None]
        below = sum(1 for v in valid_ers if v < er_warn)
        is_adverse = bool(valid_ers and below > len(valid_ers) / 2.0)
        if is_adverse:
            adverse_rules.append(rname)
        by_rule_out[rname] = {"n": cnt, "raw_edge_ratio": ers, "adverse_majority_horizons": is_adverse}

    valid_overall = [v for v in overall_raw_er.values() if v is not None]
    if not valid_overall:
        return {"status": "unavailable", "reason": "no trades overlapped with OHLCV horizon bars"}
    if any(v < er_warn for v in valid_overall):
        status = "warning"
    elif adverse_rules:
        status = "caution"
    else:
        status = "clear"

    return {
        "status": status,
        "horizons_hours": horizons,
        "overall_raw_edge_ratio": overall_raw_er,
        "overall_atr_edge_ratio": overall_atr_er,
        "adverse_entry_rules": adverse_rules,
        "by_rule": by_rule_out,
    }
