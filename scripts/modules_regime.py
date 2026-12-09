"""M7 Period & Market-Regime Attribution + Optional Strictly Causal Standard Feature Layer (standard_v1)."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

from io_formats import format_utc_iso
from io_loaders import BarSeries, FeatureTable, TradeRecord
from modules_price import compute_atr_series, last_closed_bar_idx
from stats_core import mean, quantile

STANDARD_V1_FEATURES = [
    "atr_pct",
    "dist_ma20_atr",
    "boll_width_pct",
    "kaufman_er",
    "ret_24h",
    "trend_alignment",
]

STANDARD_V1_GROUPS = {
    "volatility": ["atr_pct", "boll_width_pct"],
    "price_extension": ["dist_ma20_atr", "ret_24h"],
    "regime_structure": ["kaufman_er", "trend_alignment"],
}


def _period_key(ts_sec: float, period: str) -> str:
    dt = datetime.fromtimestamp(ts_sec, tz=timezone.utc)
    if period == "week":
        iso = dt.isocalendar()
        return f"{iso.year}-W{iso.week:02d}"
    if period == "quarter":
        q = (dt.month - 1) // 3 + 1
        return f"{dt.year}-Q{q}"
    return dt.strftime("%Y-%m")


def _compute_standard_v1_series(
    bars: BarSeries,
    atr_period: int = 14,
    ma_fast: int = 20,
    ma_slow: int = 50,
    er_window: int = 20,
) -> dict[str, list[float | None]]:
    """Precompute strictly causal per-bar standard_v1 indicator series (no lookahead)."""
    n = len(bars.ts)
    cl = bars.close
    atrs = compute_atr_series(bars, atr_period)
    bars_24h = max(1, int(round(86400.0 / max(1.0, bars.bar_seconds))))

    atr_pct: list[float | None] = [None] * n
    dist_ma20_atr: list[float | None] = [None] * n
    boll_w: list[float | None] = [None] * n
    er_ser: list[float | None] = [None] * n
    ret24: list[float | None] = [None] * n
    trend_dir: list[float | None] = [None] * n  # +1 bull stack, 0 chop/mixed, -1 bear stack

    # Prefix sums for O(N) moving averages and ER path length
    ps = [0.0] * (n + 1)
    abs_diff_ps = [0.0] * (n + 1)
    for i in range(n):
        c = cl[i]
        ps[i + 1] = ps[i] + c
        ad = abs(c - cl[i - 1]) if i > 0 else 0.0
        abs_diff_ps[i + 1] = abs_diff_ps[i] + ad

    for i in range(n):
        c = cl[i]
        if c <= 0.0:
            continue
        atr_i = atrs[i]
        if atr_i is not None and atr_i > 1e-12:
            atr_pct[i] = atr_i / c

        if i + 1 >= ma_fast:
            ma20 = (ps[i + 1] - ps[i + 1 - ma_fast]) / ma_fast
            # Centered variance avoids catastrophic cancellation on high-price low-vol series
            var20 = sum((cl[k] - ma20) ** 2 for k in range(i + 1 - ma_fast, i + 1)) / ma_fast
            sd20 = math.sqrt(max(0.0, var20))
            if ma20 > 1e-12:
                boll_w[i] = (4.0 * sd20) / ma20
            if atr_i is not None and atr_i > 1e-12:
                dist_ma20_atr[i] = (c - ma20) / atr_i

            if i + 1 >= ma_slow:
                ma50 = (ps[i + 1] - ps[i + 1 - ma_slow]) / ma_slow
                if c > ma20 and ma20 > ma50:
                    trend_dir[i] = 1.0
                elif c < ma20 and ma20 < ma50:
                    trend_dir[i] = -1.0
                else:
                    trend_dir[i] = 0.0

        if i >= er_window:
            net_move = abs(c - cl[i - er_window])
            path_len = abs_diff_ps[i + 1] - abs_diff_ps[i + 1 - er_window]
            er_ser[i] = (net_move / path_len) if path_len > 1e-12 else 0.0

        if i >= bars_24h and cl[i - bars_24h] > 1e-12:
            ret24[i] = (c / cl[i - bars_24h]) - 1.0

    return {
        "atr_pct": atr_pct,
        "dist_ma20_atr": dist_ma20_atr,
        "boll_width_pct": boll_w,
        "kaufman_er": er_ser,
        "ret_24h": ret24,
        "trend_dir": trend_dir,
    }


def derive_standard_features(
    trades: list[TradeRecord],
    anchor_bars_by_domain: dict[str, BarSeries] | None,
    analysis: dict[str, Any],
) -> tuple[FeatureTable | None, dict[str, Any]]:
    """Derive strictly causal standard_v1 pre-entry features from inputs.ohlcv_anchor."""
    df_cfg = analysis.get("derived_features") or {}
    asof = str(df_cfg.get("asof", "closed_at_or_before"))
    atr_period = int(analysis["atr_period"])
    if not anchor_bars_by_domain:
        return None, {"available": False, "reason": "inputs.ohlcv_anchor not provided"}

    series_by_dom = {
        dom: _compute_standard_v1_series(bars, atr_period=atr_period)
        for dom, bars in anchor_bars_by_domain.items()
    }

    rows_by_key: dict[tuple[str, str], list[float | None]] = {}
    cov_counts = {f: 0 for f in STANDARD_V1_FEATURES}
    n = len(trades)

    for t in trades:
        bars = anchor_bars_by_domain.get(t.domain)
        ser = series_by_dom.get(t.domain)
        if bars is None or ser is None:
            rows_by_key[(t.domain, t.trade_id)] = [None] * len(STANDARD_V1_FEATURES)
            continue
        idx = last_closed_bar_idx(bars, t.entry_ts, asof=asof)
        if idx is None:
            rows_by_key[(t.domain, t.trade_id)] = [None] * len(STANDARD_V1_FEATURES)
            continue
        td = ser["trend_dir"][idx]
        t_align = (float(t.side) * td) if td is not None else None
        vals = [
            ser["atr_pct"][idx],
            ser["dist_ma20_atr"][idx],
            ser["boll_width_pct"][idx],
            ser["kaufman_er"][idx],
            ser["ret_24h"][idx],
            t_align,
        ]
        rows_by_key[(t.domain, t.trade_id)] = vals
        for fname, v in zip(STANDARD_V1_FEATURES, vals):
            if v is not None:
                cov_counts[fname] += 1

    ft = FeatureTable(
        feature_names=list(STANDARD_V1_FEATURES),
        feature_groups=dict(STANDARD_V1_GROUPS),
        rows_by_trade_id={tid: vals for (_, tid), vals in rows_by_key.items()},
        lookahead_checked=True,
        causality_status="verified_derived_anchor_bars",
        rows_by_key=rows_by_key,
        audit={"derived_trades": n, "matched_trades": n},
    )
    meta = {
        "available": True,
        "feature_set": "standard_v1",
        "asof": asof,
        "coverage_rates": {f: round(cov_counts[f] / n, 4) if n > 0 else 0.0 for f in STANDARD_V1_FEATURES},
    }
    return ft, meta


def _period_market_context(
    anchor_bars_by_domain: dict[str, BarSeries] | None,
    primary_domain: str,
    period: str,
) -> dict[str, dict[str, Any]]:
    if not anchor_bars_by_domain or primary_domain not in anchor_bars_by_domain:
        return {}
    bars = anchor_bars_by_domain[primary_domain]
    grouped: dict[str, list[int]] = {}
    bar_shift = (0.5 * bars.bar_seconds) if bars.ts_convention == "bar_close" else 0.0
    for i, ts_val in enumerate(bars.ts):
        pk = _period_key(ts_val - bar_shift, period)
        grouped.setdefault(pk, []).append(i)

    ctx: dict[str, dict[str, Any]] = {}
    for pk, idxs in grouped.items():
        if not idxs:
            continue
        op = bars.open[idxs[0]]
        cl = bars.close[idxs[-1]]
        hi = max(bars.high[i] for i in idxs)
        lo = min(bars.low[i] for i in idxs)
        ret_pct = ((cl / op) - 1.0) * 100.0 if op > 1e-12 else 0.0
        rng_pct = ((hi / lo) - 1.0) * 100.0 if lo > 1e-12 else 0.0
        bar_rngs = [
            ((bars.high[i] - bars.low[i]) / bars.close[i]) * 100.0
            for i in idxs
            if bars.close[i] > 1e-12
        ]
        # Include opening bar displacement |close[0] - open[0]| so ER is strictly bounded in [0, 1]
        abs_moves = abs(bars.close[idxs[0]] - op) + sum(
            abs(bars.close[idxs[k]] - bars.close[idxs[k - 1]]) for k in range(1, len(idxs))
        )
        er = min(1.0, abs(cl - op) / abs_moves) if abs_moves > 1e-12 else None
        ctx[pk] = {
            "bar_count": len(idxs),
            "market_return_pct": round(ret_pct, 2),
            "market_range_pct": round(rng_pct, 2),
            "median_bar_range_pct": round(quantile(bar_rngs, 0.5) or 0.0, 3) if bar_rngs else None,
            "kaufman_er": round(er, 4) if er is not None else None,
        }
    return ctx


def _slice_stats(items: list[TradeRecord], deadband: float, be_cap: float) -> dict[str, Any]:
    if not items:
        return {"n": 0, "losses": 0, "substantive_wins": 0, "breakeven_wins": 0, "sum_ret_pct": 0.0, "mean_ret_pct": None}
    losses = sum(1 for t in items if t.ret < -deadband)
    sub_w = sum(1 for t in items if t.ret > be_cap)
    be_w = sum(1 for t in items if deadband < t.ret <= be_cap)
    out: dict[str, Any] = {
        "n": len(items),
        "losses": losses,
        "loss_rate": round(losses / len(items), 4),
        "substantive_wins": sub_w,
        "breakeven_wins": be_w,
        "sum_ret_pct": round(sum(t.ret for t in items) * 100.0, 2),
        "mean_ret_pct": round(mean([t.ret for t in items]) * 100.0, 3),
    }
    amts = [t.pnl_amount for t in items if t.pnl_amount is not None]
    if len(amts) == len(items):
        out["sum_pnl_amount"] = round(sum(amts), 2)
    fees = [t.fee_amount for t in items if t.fee_amount is not None]
    if len(fees) == len(items):
        out["sum_fee_amount"] = round(sum(fees), 2)
    notls = [t.notional for t in items if t.notional is not None]
    if len(notls) == len(items):
        out["mean_notional"] = round(mean(notls), 2)
    levs = [t.leverage for t in items if t.leverage is not None]
    if len(levs) == len(items):
        out["mean_leverage"] = round(mean(levs), 3)
    return out


def run_regime_and_period_attribution(
    trades: list[TradeRecord],
    anchor_bars_by_domain: dict[str, BarSeries] | None,
    derived_table: FeatureTable | None,
    derived_meta: dict[str, Any],
    analysis: dict[str, Any],
    report_cfg: dict[str, Any],
) -> dict[str, Any]:
    """M7: Worst-N periods with market context, side x trend alignment, volatility buckets, and top individual losers."""
    if not trades:
        return {"status": "unavailable", "reason": "no included trades available"}

    deadband = float(analysis["loss_deadband"])
    be_cap = float(analysis["breakeven_win_cap_pct"])
    period = str(report_cfg.get("period", "month"))
    top_periods_n = int(report_cfg.get("top_periods_n", 0))
    top_losers_n = int(report_cfg.get("top_losers_n", 0))

    dom_counts: dict[str, int] = {}
    for t in trades:
        dom_counts[t.domain] = dom_counts.get(t.domain, 0) + 1
    primary_dom = max(dom_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
    mkt_ctx = _period_market_context(anchor_bars_by_domain, primary_dom, period)

    # 1. Period aggregation
    by_period: dict[str, list[TradeRecord]] = {}
    for t in trades:
        by_period.setdefault(_period_key(t.entry_ts, period), []).append(t)

    period_rows: list[dict[str, Any]] = []
    use_amount_sort = all(t.pnl_amount is not None for t in trades)
    for pk, p_items in sorted(by_period.items()):
        row = {"period": pk, **_slice_stats(p_items, deadband, be_cap)}
        if pk in mkt_ctx:
            row["market_context"] = mkt_ctx[pk]
        period_rows.append(row)

    worst_sorted = sorted(
        period_rows,
        key=lambda r: (r["sum_pnl_amount"] if use_amount_sort else r["sum_ret_pct"], r["period"]),
    )
    n_show_periods = top_periods_n if top_periods_n > 0 else min(5, len(worst_sorted))

    # 2. Direction breakdown
    by_side = {
        "long": _slice_stats([t for t in trades if t.side > 0], deadband, be_cap),
        "short": _slice_stats([t for t in trades if t.side < 0], deadband, be_cap),
    }

    # 3. Trend-alignment & Volatility-bucket slices (strictly from causal derived features when available)
    trend_slices: dict[str, Any] = {"available": False}
    vol_buckets: dict[str, Any] = {"available": False}
    if derived_table is not None:
        idx_atr = STANDARD_V1_FEATURES.index("atr_pct")
        idx_align = STANDARD_V1_FEATURES.index("trend_alignment")
        align_map: dict[str, list[TradeRecord]] = {"aligned_trend": [], "chop_mixed": [], "counter_trend": []}
        atr_pairs: list[tuple[float, TradeRecord]] = []
        align_cov = 0
        for t in trades:
            row = derived_table.lookup(t.domain, t.trade_id)
            if not row:
                continue
            al = row[idx_align]
            if al is not None:
                align_cov += 1
                if al > 0.5:
                    align_map["aligned_trend"].append(t)
                elif al < -0.5:
                    align_map["counter_trend"].append(t)
                else:
                    align_map["chop_mixed"].append(t)
            av = row[idx_atr]
            if av is not None:
                atr_pairs.append((av, t))

        if align_cov > 0:
            trend_slices = {
                "available": True,
                "coverage_rate": round(align_cov / len(trades), 4),
                "slices": {k: _slice_stats(v, deadband, be_cap) for k, v in align_map.items()},
            }

        if len(atr_pairs) >= 9:
            atr_vals = [p[0] for p in atr_pairs]
            n_bins = 4 if len(atr_pairs) >= 24 else 3
            cuts = [quantile(atr_vals, q / n_bins) or 0.0 for q in range(1, n_bins)]
            labels = ["Q1_low", "Q2_mid_low", "Q3_mid_high", "Q4_high"] if n_bins == 4 else ["T1_low", "T2_mid", "T3_high"]
            bin_items: dict[str, list[TradeRecord]] = {lb: [] for lb in labels}
            bin_bounds: dict[str, list[float]] = {lb: [] for lb in labels}
            for av, t in atr_pairs:
                b_idx = 0
                while b_idx < len(cuts) and av > cuts[b_idx]:
                    b_idx += 1
                lb = labels[b_idx]
                bin_items[lb].append(t)
                bin_bounds[lb].append(av * 100.0)
            vol_buckets = {
                "available": True,
                "coverage_rate": round(len(atr_pairs) / len(trades), 4),
                "bucket_count": n_bins,
                "buckets": {
                    lb: {
                        "atr_pct_range": [round(min(bin_bounds[lb]), 3), round(max(bin_bounds[lb]), 3)]
                        if bin_bounds[lb]
                        else None,
                        **_slice_stats(bin_items[lb], deadband, be_cap),
                    }
                    for lb in labels
                },
            }

    # 4. Top-N individual losing trades (sorted by amount when available, else net return)
    losers = [t for t in trades if t.ret < -deadband]
    losers_sorted = sorted(
        losers,
        key=lambda t: (t.pnl_amount if (use_amount_sort and t.pnl_amount is not None) else t.ret, t.entry_ts),
    )
    n_show_losers = top_losers_n if top_losers_n > 0 else 0
    top_losers = []
    for t in losers_sorted[:n_show_losers]:
        item: dict[str, Any] = {
            "trade_id": t.trade_id,
            "domain": t.domain,
            "entry_utc": format_utc_iso(t.entry_ts),
            "exit_utc": format_utc_iso(t.exit_ts),
            "side": "long" if t.side > 0 else "short",
            "rule": t.rule,
            "exit_reason": t.exit_reason,
            "ret_pct": round(t.ret * 100.0, 3),
        }
        if t.pnl_amount is not None:
            item["pnl_amount"] = round(t.pnl_amount, 2)
        if t.notional is not None:
            item["notional"] = round(t.notional, 2)
        if t.mfe is not None:
            item["mfe_pct"] = round(t.mfe * 100.0, 3)
        if t.mae is not None:
            item["mae_pct"] = round(t.mae * 100.0, 3)
        top_losers.append(item)

    # Status highlights whether losses concentrate heavily in one worst period or adverse regime
    status = "clear"
    if worst_sorted:
        w0 = worst_sorted[0]
        w_loss = w0["sum_pnl_amount"] if use_amount_sort else w0["sum_ret_pct"]
        if w_loss < 0 and w0["loss_rate"] >= 0.60 and w0["n"] >= 5:
            status = "caution"

    return {
        "status": status,
        "period_granularity": period,
        "primary_domain_for_market_context": primary_dom,
        "total_periods": len(period_rows),
        "worst_periods": worst_sorted[:n_show_periods],
        "all_periods": period_rows,
        "by_side": by_side,
        "by_trend_alignment": trend_slices,
        "by_volatility_bucket": vol_buckets,
        "derived_features_meta": derived_meta,
        "top_individual_losers": top_losers,
    }
