"""Strictly causal OHLCV window queries, ATR calculation, and multi-horizon post-exit trajectory helpers."""

from __future__ import annotations

import bisect
from typing import Any

from io_loaders import BarSeries, TradeRecord
from stats_core import quantile


def window_hi_lo_status(
    bars: BarSeries,
    t_start: float,
    t_end: float,
    *,
    require_full_coverage: bool = True,
) -> tuple[tuple[float, float] | None, str]:
    """Return ((max_high, min_low) | None, status) where status is 'ok', 'no_overlap', or 'truncated'."""
    ts = bars.ts
    if not ts or t_end < t_start:
        return None, "no_overlap"
    if bars.ts_convention == "bar_close":
        # Bar i covers (ts[i] - bar_seconds, ts[i]].
        # A bar closing at t_start ended before [t_start, t_end]; start at first bar with ts[i] > t_start.
        i0 = bisect.bisect_right(ts, t_start + 1e-6)
        i1 = bisect.bisect_left(ts, t_end + bars.bar_seconds - 1e-6)
        if t_end == t_start and i1 <= i0 and i0 < len(ts) and (ts[i0] - bars.bar_seconds) <= t_end <= ts[i0] + 1e-6:
            i1 = i0 + 1
    else:
        # bar_open: Bar i covers [ts[i], ts[i] + bar_seconds)
        i0 = bisect.bisect_right(ts, t_start + 1e-6) - 1
        if i0 < 0:
            i0 = 0
        if ts[i0] + bars.bar_seconds <= t_start + 1e-6:
            i0 += 1
        if i0 >= len(ts):
            return None, "no_overlap"
        if t_end > t_start:
            if ts[i0] >= t_end - 1e-6:
                return None, "no_overlap"
            i1 = bisect.bisect_left(ts, t_end - 1e-6)
        else:
            if ts[i0] > t_end + 1e-6:
                return None, "no_overlap"
            i1 = bisect.bisect_right(ts, t_end + 1e-6)
            if i1 <= i0 and ts[i0] <= t_end + 1e-6:
                i1 = i0 + 1
    if i0 >= len(ts) or i1 <= i0:
        return None, "no_overlap"
    if require_full_coverage:
        if bars.ts_convention == "bar_close":
            covered_start = (ts[i0] - bars.bar_seconds) <= t_start + 1e-6
            covered_end = ts[i1 - 1] >= t_end - 1e-6
        else:
            covered_start = ts[i0] <= t_start + 1e-6
            covered_end = (ts[i1 - 1] + bars.bar_seconds) >= t_end - 1e-6
        if not (covered_start and covered_end):
            return None, "truncated"
    return (max(bars.high[i0:i1]), min(bars.low[i0:i1])), "ok"


def window_hi_lo(
    bars: BarSeries,
    t_start: float,
    t_end: float,
    *,
    require_full_coverage: bool = False,
) -> tuple[float, float] | None:
    """Return (max_high, min_low) for bars overlapping [t_start, t_end] in O(log B + K) without pre-entry leak."""
    hl, _ = window_hi_lo_status(bars, t_start, t_end, require_full_coverage=require_full_coverage)
    return hl


def last_closed_bar_idx(
    bars: BarSeries,
    ts_val: float,
    asof: str = "closed_at_or_before",
) -> int | None:
    """Strictly causal index of the last bar whose close timestamp satisfies <= ts_val (or < ts_val)."""
    ts = bars.ts
    if not ts:
        return None
    eps = 1e-6
    if bars.ts_convention == "bar_close":
        idx = bisect.bisect_left(ts, ts_val - eps) - 1 if asof == "strictly_before" else bisect.bisect_right(ts, ts_val + eps) - 1
    else:
        cutoff = ts_val - bars.bar_seconds
        idx = bisect.bisect_left(ts, cutoff - eps) - 1 if asof == "strictly_before" else bisect.bisect_right(ts, cutoff + eps) - 1
    return idx if 0 <= idx < len(ts) else None


def find_enclosing_bar_idx(bars: BarSeries, ts_val: float) -> int | None:
    """Locate the anchor bar enclosing ts_val respecting explicit bar_open vs bar_close convention."""
    ts = bars.ts
    if not ts:
        return None
    if bars.ts_convention == "bar_close":
        idx = bisect.bisect_left(ts, ts_val - 1e-6)
        if idx < len(ts) and (ts[idx] - bars.bar_seconds) < ts_val <= ts[idx] + 1e-6:
            return idx
        return None
    idx = bisect.bisect_right(ts, ts_val + 1e-6) - 1
    if 0 <= idx < len(ts) and ts[idx] - 1e-6 <= ts_val < ts[idx] + bars.bar_seconds - 1e-6:
        return idx
    return None


def compute_atr_series(bars: BarSeries, period: int = 14) -> list[float | None]:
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


def favorable_adverse(side: int, ref_price: float, hi: float, lo: float) -> tuple[float, float]:
    """Return direction-normalized (max_favorable >= 0, max_adverse <= 0) relative to ref_price."""
    if side > 0:
        return max(0.0, (hi - ref_price) / ref_price), min(0.0, (lo - ref_price) / ref_price)
    return max(0.0, (ref_price - lo) / ref_price), min(0.0, (ref_price - hi) / ref_price)


def signed_move(side: int, ref_price: float, target_price: float) -> float:
    return side * (target_price - ref_price) / ref_price


def compute_post_exit_horizons(
    losers: list[TradeRecord],
    bars_by_domain: dict[str, BarSeries],
    horizons_hours: list[float],
    tp1_pct: float,
) -> dict[str, Any]:
    """Multi-horizon direction-normalized post-exit trajectory across all losing trades."""
    out: dict[str, Any] = {}
    total_losers = len(losers)
    for h in horizons_hours:
        hkey = f"{h:g}h"
        h_sec = h * 3600.0
        checked = 0
        truncated = 0
        from_entry_favs: list[float] = []
        from_exit_favs: list[float] = []
        from_exit_advs: list[float] = []
        rebound_above_entry = 0
        rebound_to_tp1 = 0
        continued_adverse = 0
        derived_exit_px_n = 0

        for t in losers:
            bars = bars_by_domain.get(t.domain)
            if bars is None:
                continue
            hl, wstatus = window_hi_lo_status(bars, t.exit_ts, t.exit_ts + h_sec, require_full_coverage=True)
            if hl is None:
                if wstatus == "truncated":
                    truncated += 1
                continue
            checked += 1
            hi, lo = hl
            best_px = hi if t.side > 0 else lo
            worst_px = lo if t.side > 0 else hi
            best_vs_entry = signed_move(t.side, t.entry_price, best_px)
            from_entry_favs.append(best_vs_entry)
            if best_vs_entry > 0.0:
                rebound_above_entry += 1
            if best_vs_entry >= tp1_pct:
                rebound_to_tp1 += 1

            exit_px = t.exit_price
            if exit_px is None or exit_px <= 0.0:
                exit_px = max(1e-9, t.entry_price * (1.0 + t.side * t.ret))
                derived_exit_px_n += 1
            best_vs_exit = signed_move(t.side, exit_px, best_px)
            worst_vs_exit = signed_move(t.side, exit_px, worst_px)
            from_exit_favs.append(best_vs_exit)
            from_exit_advs.append(worst_vs_exit)
            if best_vs_entry <= 0.0 and worst_vs_exit < 0.0:
                continued_adverse += 1

        out[hkey] = {
            "checked_losers": checked,
            "truncated_losers": truncated,
            "coverage_rate": round(checked / total_losers, 4) if total_losers > 0 else 0.0,
            "derived_exit_price_count": derived_exit_px_n,
            "rebound_above_entry_rate": round(rebound_above_entry / checked, 4) if checked > 0 else None,
            "rebound_to_tp1_rate": round(rebound_to_tp1 / checked, 4) if checked > 0 else None,
            "continued_adverse_rate": round(continued_adverse / checked, 4) if checked > 0 else None,
            "median_best_vs_entry_pct": round((quantile(from_entry_favs, 0.5) or 0.0) * 100.0, 3) if checked > 0 else None,
            "median_best_vs_exit_pct": round((quantile(from_exit_favs, 0.5) or 0.0) * 100.0, 3) if checked > 0 else None,
            "median_worst_vs_exit_pct": round((quantile(from_exit_advs, 0.5) or 0.0) * 100.0, 3) if checked > 0 else None,
        }
    return out
