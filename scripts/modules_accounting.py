"""M0 Accounting & Live Forensics: Hygiene filtering, trade economics breakdown, and reference reconciliation."""

from __future__ import annotations

import math
from typing import Any

from io_formats import LoaderError, to_bool
from io_loaders import TradeRecord
from stats_core import mean

_BUILTIN_FILTER_FIELDS = {"trade_id", "domain", "rule", "exit_reason", "side"}


def _field_value(t: TradeRecord, field_name: str) -> Any:
    if field_name == "trade_id":
        return t.trade_id
    if field_name == "domain":
        return t.domain
    if field_name == "rule":
        return t.rule
    if field_name == "exit_reason":
        return t.exit_reason
    if field_name == "side":
        return "long" if t.side > 0 else "short"
    return t.metadata.get(field_name)


def _norm_cmp(val: Any) -> Any:
    if isinstance(val, str):
        return val.strip().lower()
    return val


def _scalar_matches(raw_val: Any, target: Any) -> bool:
    if isinstance(target, bool):
        try:
            return to_bool(raw_val) == target
        except LoaderError:
            return False
    if isinstance(target, (int, float)) and not isinstance(target, bool):
        if isinstance(raw_val, bool):
            return False
        try:
            num = float(raw_val)
            return math.isfinite(num) and num == float(target)
        except (TypeError, ValueError):
            return False
    return _norm_cmp(raw_val) == _norm_cmp(target)


def _rule_matches(t: TradeRecord, rule: dict[str, Any]) -> bool:
    val = _field_value(t, rule["field"])
    op = rule["op"]
    if op == "exists":
        return val is not None and (not isinstance(val, str) or val.strip() != "")
    if op == "missing":
        return val is None or (isinstance(val, str) and val.strip() == "")
    if val is None:
        return op == "neq" or op == "not_in"
    if op == "eq":
        return _scalar_matches(val, rule["value"])
    if op == "neq":
        return not _scalar_matches(val, rule["value"])
    if op == "in":
        return any(_scalar_matches(val, target) for target in rule["values"])
    if op == "not_in":
        return not any(_scalar_matches(val, target) for target in rule["values"])
    raise LoaderError(f"Unsupported hygiene operator: {op!r}")


def _pnl_summary(items: list[TradeRecord]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "count": len(items),
        "sum_ret_pct": round(sum(t.ret for t in items) * 100.0, 2),
        "mean_ret_pct": round(mean([t.ret for t in items]) * 100.0, 3) if items else None,
    }
    amts = [t.pnl_amount for t in items if t.pnl_amount is not None]
    if len(amts) == len(items) and items:
        out["sum_pnl_amount"] = round(sum(amts), 2)
    elif amts:
        out["sum_pnl_amount"] = round(sum(amts), 2)
        out["pnl_amount_coverage"] = round(len(amts) / len(items), 4)
    return out


def run_hygiene_filter(
    raw_trades: list[TradeRecord],
    hygiene_cfg: dict[str, Any] | None,
) -> tuple[list[TradeRecord], dict[str, Any]]:
    """M0a: Filter non-strategy trades (manual/bug/probe/ops) with full accounting trail."""
    rules: list[dict[str, Any]] = list((hygiene_cfg or {}).get("exclude_if") or [])
    if not rules:
        return list(raw_trades), {
            "status": "clear",
            "applied": False,
            "raw_trade_count": len(raw_trades),
            "included_trade_count": len(raw_trades),
            "excluded_trade_count": 0,
            "excluded_share": 0.0,
            "raw_pnl": _pnl_summary(raw_trades),
            "included_pnl": _pnl_summary(raw_trades),
            "excluded_pnl": _pnl_summary([]),
            "excluded_by_reason": {},
        }

    included: list[TradeRecord] = []
    excluded: list[TradeRecord] = []
    by_reason: dict[str, list[TradeRecord]] = {}

    for t in raw_trades:
        matched_label: str | None = None
        for idx, r in enumerate(rules, start=1):
            if _rule_matches(t, r):
                matched_label = r.get("label") or f"rule_{idx}:{r['field']}_{r['op']}"
                break
        if matched_label is not None:
            excluded.append(t)
            by_reason.setdefault(matched_label, []).append(t)
        else:
            included.append(t)

    excl_share = len(excluded) / len(raw_trades) if raw_trades else 0.0
    if not included:
        status = "warning"
    elif excl_share >= 0.25:
        status = "warning"
    elif excluded:
        status = "caution"
    else:
        status = "clear"

    return included, {
        "status": status,
        "applied": True,
        "raw_trade_count": len(raw_trades),
        "included_trade_count": len(included),
        "excluded_trade_count": len(excluded),
        "excluded_share": round(excl_share, 4),
        "raw_pnl": _pnl_summary(raw_trades),
        "included_pnl": _pnl_summary(included),
        "excluded_pnl": _pnl_summary(excluded),
        "excluded_by_reason": {k: _pnl_summary(v) for k, v in sorted(by_reason.items())},
    }


def run_economics_breakdown(
    trades: list[TradeRecord],
    analysis: dict[str, Any],
) -> dict[str, Any]:
    """M0b: Separate substantive wins, breakeven micro-wins, losses, friction bleed, and notional-weighted PnL."""
    if not trades:
        return {"status": "unavailable", "reason": "no included trades available"}

    deadband = float(analysis["loss_deadband"])
    be_cap = float(analysis["breakeven_win_cap_pct"])

    cls_buckets: dict[str, list[TradeRecord]] = {
        "substantive_win": [],
        "breakeven_micro_win": [],
        "flat": [],
        "loss": [],
    }
    for t in trades:
        if t.ret > be_cap:
            cls_buckets["substantive_win"].append(t)
        elif t.ret > deadband:
            cls_buckets["breakeven_micro_win"].append(t)
        elif t.ret < -deadband:
            cls_buckets["loss"].append(t)
        else:
            cls_buckets["flat"].append(t)

    n = len(trades)
    raw_wins = len(cls_buckets["substantive_win"]) + len(cls_buckets["breakeven_micro_win"])
    sub_wins = len(cls_buckets["substantive_win"])
    be_wins = len(cls_buckets["breakeven_micro_win"])

    # Price-only Alpha return when exit_price is supplied
    price_rets = [
        t.side * (t.exit_price - t.entry_price) / t.entry_price
        for t in trades
        if t.exit_price is not None
    ]

    # Friction & gross/net decomposition (only from explicitly provided fields; never fabricated)
    gross_rets = [t.gross_ret for t in trades if t.gross_ret is not None]
    fee_rets = [t.fee_ret for t in trades if t.fee_ret is not None]
    fund_rets = [t.funding_ret for t in trades if t.funding_ret is not None]
    pnl_amts = [t.pnl_amount for t in trades if t.pnl_amount is not None]
    gross_amts = [t.gross_amount for t in trades if t.gross_amount is not None]
    fee_amts = [t.fee_amount for t in trades if t.fee_amount is not None]
    fund_amts = [t.funding_amount for t in trades if t.funding_amount is not None]
    notionals = [t.notional for t in trades if t.notional is not None]

    # Count trades that were gross-positive (price or gross_ret > deadband) yet flipped net-negative by costs
    friction_flipped = 0
    friction_checked = 0
    for t in trades:
        g_ref = t.gross_ret
        if g_ref is None and t.gross_amount is not None and t.notional:
            g_ref = t.gross_amount / t.notional
        elif g_ref is None and t.exit_price is not None:
            g_ref = t.side * (t.exit_price - t.entry_price) / t.entry_price
        if g_ref is not None:
            friction_checked += 1
            if g_ref > deadband and t.ret < -deadband:
                friction_flipped += 1

    # Notional-weighted vs equal-weighted return comparison (only when notional & pnl_amount exist)
    notional_weighted: dict[str, Any] = {"available": False}
    if len(pnl_amts) == n and len(notionals) == n:
        tot_notl = sum(notionals)
        tot_pnl = sum(pnl_amts)
        nw_mean = (tot_pnl / tot_notl) if tot_notl > 1e-12 else 0.0
        ew_mean = mean([t.ret for t in trades])
        notional_weighted = {
            "available": True,
            "total_notional": round(tot_notl, 2),
            "total_net_pnl_amount": round(tot_pnl, 2),
            "notional_weighted_mean_ret_pct": round(nw_mean * 100.0, 4),
            "equal_weighted_mean_ret_pct": round(ew_mean * 100.0, 4),
            "sizing_drag_bps_per_trade": round((nw_mean - ew_mean) * 10000.0, 2),
        }

    # Concentration check: ex-top-1 and ex-top-2 winner net sum
    sorted_rets = sorted([t.ret for t in trades], reverse=True)
    concentration: dict[str, Any] = {
        "sum_ret_pct": round(sum(sorted_rets) * 100.0, 2),
        "ex_top1_ret_pct": round(sum(sorted_rets[1:]) * 100.0, 2) if n > 1 else 0.0,
        "ex_top2_ret_pct": round(sum(sorted_rets[2:]) * 100.0, 2) if n > 2 else 0.0,
    }
    if len(pnl_amts) == n:
        sorted_amts = sorted(pnl_amts, reverse=True)
        concentration["sum_pnl_amount"] = round(sum(sorted_amts), 2)
        concentration["ex_top1_pnl_amount"] = round(sum(sorted_amts[1:]), 2) if n > 1 else 0.0
        concentration["ex_top2_pnl_amount"] = round(sum(sorted_amts[2:]), 2) if n > 2 else 0.0

    # Status flags notable economic distortion (high breakeven illusion, friction flip, or sizing drag)
    be_share_of_wins = (be_wins / raw_wins) if raw_wins > 0 else 0.0
    sizing_drag = notional_weighted.get("sizing_drag_bps_per_trade", 0.0) if notional_weighted["available"] else 0.0
    if (friction_checked >= 5 and friction_flipped / friction_checked >= 0.10) or sizing_drag <= -30.0:
        status = "warning"
    elif be_share_of_wins >= 0.40 or (friction_flipped >= 2):
        status = "caution"
    else:
        status = "clear"

    return {
        "status": status,
        "total_trades": n,
        "breakeven_win_cap_pct": round(be_cap * 100.0, 3),
        "headline_win_rate": round(raw_wins / n, 4),
        "substantive_win_rate": round(sub_wins / n, 4),
        "breakeven_share_of_wins": round(be_share_of_wins, 4),
        "outcome_classes": {k: _pnl_summary(v) for k, v in cls_buckets.items()},
        "return_components_pct": {
            "net_sum_pct": round(sum(t.ret for t in trades) * 100.0, 2),
            "price_only_sum_pct": round(sum(price_rets) * 100.0, 2) if len(price_rets) == n else None,
            "gross_sum_pct": round(sum(gross_rets) * 100.0, 2) if len(gross_rets) == n else None,
            "fee_sum_pct": round(sum(fee_rets) * 100.0, 2) if len(fee_rets) == n else None,
            "funding_sum_pct": round(sum(fund_rets) * 100.0, 2) if len(fund_rets) == n else None,
        },
        "amount_components": {
            "available": bool(pnl_amts),
            "coverage": round(len(pnl_amts) / n, 4),
            "net_sum": round(sum(pnl_amts), 2) if pnl_amts else None,
            "gross_sum": round(sum(gross_amts), 2) if len(gross_amts) == n else None,
            "fee_sum": round(sum(fee_amts), 2) if len(fee_amts) == n else None,
            "funding_sum": round(sum(fund_amts), 2) if len(fund_amts) == n else None,
        },
        "friction_flipped_to_loss": {
            "checked_trades": friction_checked,
            "count": friction_flipped,
            "rate": round(friction_flipped / friction_checked, 4) if friction_checked > 0 else None,
        },
        "notional_vs_equal_weight": notional_weighted,
        "winner_concentration": concentration,
    }


def run_reference_reconciliation(
    live_trades: list[TradeRecord],
    ref_trades: list[TradeRecord] | None,
    recon_cfg: dict[str, Any] | None,
) -> tuple[dict[str, Any], set[str]]:
    """M0c: Deterministic 1-to-1 live vs reference backtest reconciliation (Perold Implementation Shortfall)."""
    if ref_trades is None:
        return {"status": "unavailable", "reason": "inputs.reference_trades not provided"}, set()
    if not live_trades and not ref_trades:
        return {"status": "unavailable", "reason": "both live and reference trade sets are empty"}, set()

    cfg = recon_cfg or {}
    entry_win = float(cfg.get("entry_window_seconds", 3600.0))
    exit_win = cfg.get("exit_window_seconds")
    exit_win_f = float(exit_win) if exit_win is not None else None
    price_tol = cfg.get("price_tolerance_pct")
    price_tol_f = float(price_tol) if price_tol is not None else None
    req_dom = bool(cfg.get("require_same_domain", True))
    req_side = bool(cfg.get("require_same_side", True))
    ambig_mode = str(cfg.get("ambiguous_match", "best_cost"))
    has_version_label = bool(cfg.get("version_divergence_labeled", False))

    # Build all feasible (cost, live_idx, ref_idx) pairs and detect ambiguity
    live_cands: dict[int, list[tuple[float, int]]] = {}
    ref_cands: dict[int, list[tuple[float, int]]] = {}
    all_edges: list[tuple[float, int, int]] = []

    for li, lt in enumerate(live_trades):
        for ri, rt in enumerate(ref_trades):
            if req_dom and lt.domain != rt.domain:
                continue
            if req_side and lt.side != rt.side:
                continue
            e_gap = abs(lt.entry_ts - rt.entry_ts)
            if e_gap > entry_win + 1e-6:
                continue
            x_gap = abs(lt.exit_ts - rt.exit_ts)
            if exit_win_f is not None and x_gap > exit_win_f + 1e-6:
                continue
            p_gap = abs(lt.entry_price - rt.entry_price) / rt.entry_price
            if price_tol_f is not None and p_gap > price_tol_f + 1e-9:
                continue
            norm_e = e_gap / max(1.0, entry_win)
            norm_x = x_gap / max(1.0, exit_win_f if exit_win_f is not None else max(3600.0, entry_win))
            norm_p = p_gap / max(1e-4, price_tol_f if price_tol_f is not None else 0.01)
            cost = norm_e + 0.15 * norm_x + 0.25 * norm_p
            live_cands.setdefault(li, []).append((cost, ri))
            ref_cands.setdefault(ri, []).append((cost, li))
            all_edges.append((cost, li, ri))

    ambiguous_live = sum(1 for c in live_cands.values() if len(c) > 1)
    ambiguous_ref = sum(1 for c in ref_cands.values() if len(c) > 1)
    if ambig_mode == "fail" and (ambiguous_live > 0 or ambiguous_ref > 0):
        raise LoaderError(
            f"Ambiguous live-vs-reference matches detected (live={ambiguous_live}, ref={ambiguous_ref}) "
            "while reconciliation.ambiguous_match='fail'"
        )

    # Deterministic 1-to-1 minimum-cost matching
    all_edges.sort(key=lambda e: (e[0], live_trades[e[1]].entry_ts, live_trades[e[1]].trade_id, ref_trades[e[2]].trade_id))
    used_live: set[int] = set()
    used_ref: set[int] = set()
    matched_pairs: list[tuple[TradeRecord, TradeRecord]] = []
    for _, li, ri in all_edges:
        if li in used_live or ri in used_ref:
            continue
        used_live.add(li)
        used_ref.add(ri)
        matched_pairs.append((live_trades[li], ref_trades[ri]))

    matched_live = [lt for lt, _ in matched_pairs]
    matched_ref = [rt for _, rt in matched_pairs]
    live_only = [live_trades[i] for i in range(len(live_trades)) if i not in used_live]
    ref_only = [ref_trades[i] for i in range(len(ref_trades)) if i not in used_ref]
    matched_ids = {t.trade_id for t in matched_live}

    # Execution shortfall on matched trades (live - ref)
    ret_gaps = [lt.ret - rt.ret for lt, rt in matched_pairs]
    entry_slips = [
        -lt.side * (lt.entry_price - rt.entry_price) / rt.entry_price
        for lt, rt in matched_pairs
    ]  # negative = unfavorable entry fill vs reference
    exit_slips = [
        lt.side * (lt.exit_price - rt.exit_price) / rt.entry_price
        for lt, rt in matched_pairs
        if lt.exit_price is not None and rt.exit_price is not None
    ]
    amt_gaps = [
        lt.pnl_amount - rt.pnl_amount
        for lt, rt in matched_pairs
        if lt.pnl_amount is not None and rt.pnl_amount is not None
    ]

    unmatched_key = "live_only_diverged" if has_version_label else "live_only_unmatched"
    match_rate = len(matched_pairs) / len(live_trades) if live_trades else 0.0
    if match_rate < 0.50 or (ret_gaps and mean(ret_gaps) < -0.0025):
        status = "warning"
    elif match_rate < 0.80 or (ret_gaps and mean(ret_gaps) < -0.0008):
        status = "caution"
    else:
        status = "clear"

    return {
        "status": status,
        "live_included_count": len(live_trades),
        "reference_count": len(ref_trades),
        "matched_count": len(matched_pairs),
        "live_only_count": len(live_only),
        "reference_only_count": len(ref_only),
        "live_match_rate": round(match_rate, 4),
        "reference_coverage_rate": round(len(matched_pairs) / len(ref_trades), 4) if ref_trades else 0.0,
        "ambiguous_candidates": {"live": ambiguous_live, "reference": ambiguous_ref},
        "matched_live": _pnl_summary(matched_live),
        "matched_reference": _pnl_summary(matched_ref),
        unmatched_key: _pnl_summary(live_only),
        "missed_reference_only_opportunity": _pnl_summary(ref_only),
        "matched_execution_gap": {
            "sum_ret_gap_pct": round(sum(ret_gaps) * 100.0, 2),
            "mean_ret_gap_bps": round(mean(ret_gaps) * 10000.0, 2) if ret_gaps else None,
            "mean_entry_price_edge_bps": round(mean(entry_slips) * 10000.0, 2) if entry_slips else None,
            "mean_exit_price_edge_bps": round(mean(exit_slips) * 10000.0, 2) if exit_slips else None,
            "sum_pnl_amount_gap": round(sum(amt_gaps), 2) if len(amt_gaps) == len(matched_pairs) and matched_pairs else None,
        },
        "accounting_note": (
            "included_live = matched_live + live_only; matched_execution_gap = matched_live - matched_reference. "
            "missed_reference_only_opportunity is opportunity cost and is NEVER added to realized live PnL."
        ),
    }, matched_ids
