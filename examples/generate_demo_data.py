"""Deterministic synthetic dataset generator for trade-autopsy examples (seed=42).

Generates two domains (`asset_primary` and `asset_secondary`) with:
- 240 closed trades across 3 generic rules (`trend_breakout`, `pullback_entry`, `band_reversion`)
- Planted wick-sweep anchor stops (~55% bar-close reclaim)
- Planted adverse entry rule (`band_reversion` with Edge Ratio < 1.0)
- Planted reverse whipsaw pairs (`trend_breakout -> band_reversion`)
- Planted replicated pre-entry feature (`dist_ma20_atr`) + pure noise feature (`noise_feature`)
"""

from __future__ import annotations

import csv
import math
import random
from datetime import datetime, timezone
from pathlib import Path


def _iso(ts_sec: int) -> str:
    return datetime.fromtimestamp(ts_sec, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def generate(out_dir: Path, seed: int = 42) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    base_ts = int(datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp())

    fine_rows: list[dict[str, object]] = []
    anchor_rows: list[dict[str, object]] = []
    trade_rows: list[dict[str, object]] = []
    feat_rows: list[dict[str, object]] = []

    tid_counter = 1
    for dom_idx, dom in enumerate(("asset_primary", "asset_secondary")):
        n_hours = 1600
        price = 100.0 if dom_idx == 0 else 50.0
        # Generate 15m fine bars (4 per hour) and aggregate to 1h anchor bars
        hour_bars: list[tuple[int, float, float, float, float]] = []
        fine_by_hour: dict[int, list[tuple[int, float, float, float, float]]] = {}
        for h in range(n_hours):
            h_ts = base_ts + h * 3600
            h_open = price
            h_hi = price
            h_lo = price
            flist = []
            for q in range(4):
                f_ts = h_ts + q * 900
                o = price
                drift = rng.gauss(0.0, 0.0045)
                c = max(5.0, o * (1.0 + drift))
                wick_up = abs(rng.gauss(0.0, 0.003))
                wick_dn = abs(rng.gauss(0.0, 0.003))
                hi = max(o, c) * (1.0 + wick_up)
                lo = min(o, c) * (1.0 - wick_dn)
                flist.append((f_ts, o, hi, lo, c))
                h_hi = max(h_hi, hi)
                h_lo = min(h_lo, lo)
                price = c
            hour_bars.append((h_ts, h_open, h_hi, h_lo, price))
            fine_by_hour[h] = flist

        # Plant 120 trades per domain spaced across hours 30..1520
        n_trades = 120
        h_cursor = 30
        for k in range(n_trades):
            if h_cursor >= n_hours - 60:
                break
            rule_pick = k % 3
            rule = ("trend_breakout", "pullback_entry", "band_reversion")[rule_pick]
            side = 1 if (k % 2 == 0) else -1
            entry_h = h_cursor
            entry_ts = base_ts + entry_h * 3600
            entry_p = hour_bars[entry_h][1]

            # Causal features at entry_ts - 3600 (last closed bar)
            dist_ma20 = rng.gauss(0.0, 1.0)
            trend_str = rng.gauss(0.0, 1.0)
            vol_reg = abs(rng.gauss(1.0, 0.3))
            noise_f = rng.gauss(0.0, 1.0)

            # Determine win/loss with planted positive edge for dist_ma20 > 0
            logit = 0.25 + 0.55 * dist_ma20 + 0.15 * trend_str + (-0.45 if rule == "band_reversion" else 0.15)
            p_win = 1.0 / (1.0 + math.exp(-logit))
            is_win = rng.random() < p_win
            dur_h = rng.randint(3, 10)
            exit_h = min(n_hours - 30, entry_h + dur_h)
            exit_ts = base_ts + exit_h * 3600

            # Shape fine & anchor bars during trade so M1/M2/M3 see realistic excursions
            stop_p = ""
            tp_reached = False
            if is_win:
                ret = round(rng.uniform(0.012, 0.045), 5)
                exit_reason = "trailing_tp"
                tp_reached = True
                # Nudge bars favorably
                for hh in range(entry_h, exit_h + 1):
                    ts_h, o, hi, lo, cl = hour_bars[hh]
                    target_hi = entry_p * (1.0 + ret * 1.15) if side > 0 else entry_p * (1.0 - ret * 1.15)
                    if side > 0:
                        hi = max(hi, target_hi)
                        cl = max(cl, entry_p * (1.0 + ret * 0.7))
                    else:
                        lo = min(lo, target_hi)
                        cl = min(cl, entry_p * (1.0 - ret * 0.7))
                    hour_bars[hh] = (ts_h, o, hi, lo, cl)
                    fine_by_hour[hh][0] = (fine_by_hour[hh][0][0], o, max(fine_by_hour[hh][0][2], hi), min(fine_by_hour[hh][0][3], lo), cl)
            else:
                # Assign realistic loss types: anchor_stop (wick reclaim ~55%), reverse_exit, or stop_loss
                r_draw = rng.random()
                if rule == "band_reversion" and r_draw < 0.65:
                    exit_reason = "anchor_stop"
                    ret = round(-rng.uniform(0.010, 0.024), 5)
                    stop_lvl = entry_p * (1.0 + side * ret)
                    stop_p = f"{stop_lvl:.4f}"
                    reclaim = rng.random() < 0.58
                    ts_h, o, hi, lo, cl = hour_bars[exit_h]
                    if side > 0:
                        lo = min(lo, stop_lvl * 0.996)
                        cl = stop_lvl * (1.006 if reclaim else 0.992)
                        hi = max(hi, cl * 1.003)
                    else:
                        hi = max(hi, stop_lvl * 1.004)
                        cl = stop_lvl * (0.994 if reclaim else 1.008)
                        lo = min(lo, cl * 0.997)
                    hour_bars[exit_h] = (ts_h, o, hi, lo, cl)
                    fine_by_hour[exit_h][1] = (fine_by_hour[exit_h][1][0], o, hi, lo, cl)
                    exit_ts = ts_h + 900  # intrabar exit at +15m
                elif r_draw < 0.35:
                    exit_reason = "reverse_exit"
                    ret = round(-rng.uniform(0.008, 0.022), 5)
                else:
                    exit_reason = "stop_loss"
                    ret = round(-rng.uniform(0.012, 0.032), 5)
                    # Adverse move for band_reversion so M2 Edge Ratio < 1.0
                    for hh in range(entry_h, min(n_hours - 1, entry_h + 12)):
                        ts_h, o, hi, lo, cl = hour_bars[hh]
                        if side > 0:
                            lo = min(lo, entry_p * (1.0 + ret * 1.4))
                            hi = min(hi, entry_p * 1.003)
                        else:
                            hi = max(hi, entry_p * (1.0 - ret * 1.4))
                            lo = max(lo, entry_p * 0.997)
                        hour_bars[hh] = (ts_h, o, hi, lo, cl)
                        fine_by_hour[hh][0] = (fine_by_hour[hh][0][0], o, hi, lo, cl)

            tid = f"T{tid_counter:04d}"
            tid_counter += 1
            trade_rows.append(
                {
                    "trade_id": tid,
                    "domain": dom,
                    "entry_ts": _iso(entry_ts),
                    "exit_ts": _iso(exit_ts),
                    "side": "long" if side > 0 else "short",
                    "entry_price": f"{entry_p:.4f}",
                    "return": f"{ret:.6f}",
                    "rule": rule,
                    "exit_reason": exit_reason,
                    "tp_reached": "true" if tp_reached else "false",
                    "stop_price": stop_p,
                }
            )
            feat_rows.append(
                {
                    "trade_id": tid,
                    "domain": dom,
                    "feature_ts": _iso(entry_ts - 3600),
                    "dist_ma20_atr": f"{dist_ma20:.4f}",
                    "trend_strength": f"{trend_str:.4f}",
                    "vol_regime": f"{vol_reg:.4f}",
                    "noise_feature": f"{noise_f:.4f}",
                }
            )
            # If reverse_exit, advance tightly so next trade pairs cleanly as opposite-side reversal
            if exit_reason == "reverse_exit":
                h_cursor = exit_h
            else:
                h_cursor = exit_h + rng.randint(2, 6)

        for h in range(n_hours):
            ts_h, o, hi, lo, cl = hour_bars[h]
            anchor_rows.append({"domain": dom, "ts": _iso(ts_h), "open": f"{o:.4f}", "high": f"{hi:.4f}", "low": f"{lo:.4f}", "close": f"{cl:.4f}"})
            for f_ts, fo, fhi, flo, fcl in fine_by_hour[h]:
                fine_rows.append({"domain": dom, "ts": _iso(f_ts), "open": f"{fo:.4f}", "high": f"{fhi:.4f}", "low": f"{flo:.4f}", "close": f"{fcl:.4f}"})

    def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    _write_csv(out_dir / "trades.csv", trade_rows)
    _write_csv(out_dir / "bars_fine.csv", fine_rows)
    _write_csv(out_dir / "bars_anchor.csv", anchor_rows)
    _write_csv(out_dir / "features.csv", feat_rows)
    print(f"Generated {len(trade_rows)} trades, {len(anchor_rows)} anchor bars, {len(fine_rows)} fine bars in {out_dir}")


if __name__ == "__main__":
    generate(Path(__file__).resolve().parent / "data")
