"""Schema-validated loaders for trades, reference trades, OHLCV bars, and causal pre-entry features."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from io_formats import (
    LoaderError,
    parse_side,
    parse_timestamp_sec,
    read_records,
    resolve_data_path,
    to_bool,
    to_float,
    to_optional_float,
)


@dataclass(frozen=True, slots=True)
class TradeRecord:
    trade_id: str
    domain: str
    entry_ts: float
    exit_ts: float
    side: int  # +1 long, -1 short
    entry_price: float
    ret: float  # net decimal return (e.g., -0.015 = -1.5%)
    rule: str
    exit_reason: str
    tp_reached: bool | None
    stop_price: float | None
    exit_price: float | None
    mae: float | None  # decimal <= 0
    mfe: float | None  # decimal >= 0
    # Optional v0.2 economics & metadata fields (never fabricated when absent)
    gross_ret: float | None = None
    fee_ret: float | None = None  # trader-perspective signed decimal (usually <= 0)
    funding_ret: float | None = None  # trader-perspective signed decimal
    pnl_amount: float | None = None  # net quote-currency PnL
    gross_amount: float | None = None
    fee_amount: float | None = None  # trader-perspective signed amount (usually <= 0)
    funding_amount: float | None = None  # trader-perspective signed amount
    notional: float | None = None
    leverage: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BarSeries:
    domain: str
    ts_convention: str  # "bar_open" or "bar_close"
    bar_seconds: float
    ts: list[float]
    open: list[float]
    high: list[float]
    low: list[float]
    close: list[float]


@dataclass(frozen=True, slots=True)
class FeatureTable:
    feature_names: list[str]
    feature_groups: dict[str, list[str]]
    rows_by_trade_id: dict[str, list[float | None]]
    lookahead_checked: bool
    causality_status: str = "verified_timestamp"
    rows_by_key: dict[tuple[str, str], list[float | None]] = field(default_factory=dict)
    audit: dict[str, int] = field(default_factory=dict)

    def lookup(self, domain: str, trade_id: str) -> list[float | None] | None:
        if self.rows_by_key:
            hit = self.rows_by_key.get((domain, trade_id))
            if hit is not None:
                return hit
        return self.rows_by_trade_id.get(trade_id)


def _require_col(row: dict[str, Any], col: str, label: str) -> None:
    if col not in row:
        raise LoaderError(f"Required column {col!r} missing in {label}; available: {sorted(row.keys())}")


def _parse_cost_pair(
    raw_val: float | None,
    sign_mode: str,
    unit: str,
    notional: float | None,
) -> tuple[float | None, float | None]:
    """Return (amount, return_decimal) in trader-perspective sign without fabricating missing fields."""
    if raw_val is None:
        return None, None
    signed = -raw_val if sign_mode == "cost_positive" else raw_val
    if unit == "amount":
        return signed, (signed / notional if notional is not None else None)
    ret_dec = signed * (0.01 if unit == "percent" else 1.0)
    return (ret_dec * notional if notional is not None else None), ret_dec


def load_trades(cfg: dict[str, Any], base_dir: Path, label: str = "inputs.trades") -> list[TradeRecord]:
    path = resolve_data_path(cfg["file"], base_dir)
    rows = read_records(path)
    if not rows:
        raise LoaderError(f"Trades dataset is empty ({label}): {path}")

    id_col = cfg.get("id_col", "trade_id")
    entry_ts_col = cfg.get("entry_ts_col", "entry_ts")
    exit_ts_col = cfg.get("exit_ts_col", "exit_ts")
    side_col = cfg.get("side_col", "side")
    entry_price_col = cfg.get("entry_price_col", "entry_price")
    return_col = cfg.get("return_col", "return")
    return_unit = cfg.get("return_unit", "decimal")
    scale = 0.01 if return_unit == "percent" else 1.0

    rule_col = cfg.get("rule_col")
    exit_reason_col = cfg.get("exit_reason_col")
    tp_reached_col = cfg.get("tp_reached_col")
    stop_price_col = cfg.get("stop_price_col")
    exit_price_col = cfg.get("exit_price_col")
    mae_col = cfg.get("mae_col")
    mfe_col = cfg.get("mfe_col")
    domain_col = cfg.get("domain_col")
    default_domain = str(cfg.get("default_domain", "primary"))

    # Optional v0.2 economics & metadata mappings
    gross_return_col = cfg.get("gross_return_col")
    fee_col = cfg.get("fee_col")
    funding_col = cfg.get("funding_col")
    pnl_amount_col = cfg.get("pnl_amount_col")
    gross_amount_col = cfg.get("gross_amount_col")
    notional_col = cfg.get("notional_col")
    leverage_col = cfg.get("leverage_col")
    fee_unit = cfg.get("fee_unit")  # "amount" | "decimal" | "percent" | None
    fee_sign = cfg.get("fee_sign", "cost_positive")
    funding_unit = cfg.get("funding_unit")  # "amount" | "decimal" | "percent" | None
    funding_sign = cfg.get("funding_sign", "signed")
    metadata_cols: dict[str, str] = dict(cfg.get("metadata_cols") or {})

    first = rows[0]
    for col in (id_col, entry_ts_col, exit_ts_col, side_col, entry_price_col, return_col):
        _require_col(first, col, label)
    for opt_col in (
        gross_return_col,
        fee_col,
        funding_col,
        pnl_amount_col,
        gross_amount_col,
        notional_col,
        leverage_col,
    ):
        if opt_col:
            _require_col(first, opt_col, label)
    for logical_k, raw_c in metadata_cols.items():
        if raw_c not in first:
            raise LoaderError(
                f"Configured metadata column {raw_c!r} (for {logical_k!r}) missing in {label}; "
                f"available: {sorted(first.keys())}"
            )

    # Resolve default fee/funding units transparently (amount when pnl_amount/notional is supplied, else return_unit)
    inferred_unit = "amount" if (pnl_amount_col or gross_amount_col or notional_col) else return_unit
    eff_fee_unit = fee_unit or inferred_unit
    eff_funding_unit = funding_unit or inferred_unit

    out: list[TradeRecord] = []
    seen_keys: set[tuple[str, str]] = set()
    for idx, row in enumerate(rows, start=1):
        raw_tid = row.get(id_col)
        tid = "" if raw_tid is None else str(raw_tid).strip()
        if not tid:
            raise LoaderError(f"Empty trade id in {label} at row {idx}")
        raw_dom = row.get(domain_col) if (domain_col and domain_col in row) else None
        domain = str(raw_dom).strip() if (raw_dom not in (None, "") and str(raw_dom).strip()) else default_domain
        key = (domain, tid)
        if key in seen_keys:
            raise LoaderError(f"Duplicate (domain, trade_id)={key!r} in {label} at row {idx}")
        seen_keys.add(key)

        entry_ts = parse_timestamp_sec(row.get(entry_ts_col), entry_ts_col, idx)
        exit_ts = parse_timestamp_sec(row.get(exit_ts_col), exit_ts_col, idx)
        if exit_ts < entry_ts:
            raise LoaderError(
                f"Trade {tid!r} has exit_ts ({exit_ts}) < entry_ts ({entry_ts}) in {label} at row {idx}"
            )
        side = parse_side(row.get(side_col), idx)
        entry_price = to_float(row.get(entry_price_col), entry_price_col, idx)
        if entry_price <= 0.0:
            raise LoaderError(f"Trade {tid!r} has non-positive entry_price={entry_price} in {label} at row {idx}")
        ret = to_float(row.get(return_col), return_col, idx) * scale

        rule = (
            str(row.get(rule_col, "all")).strip()
            if (rule_col and rule_col in row and row.get(rule_col) not in (None, ""))
            else "all"
        )
        exit_reason = (
            str(row.get(exit_reason_col, "unknown")).strip()
            if (exit_reason_col and exit_reason_col in row and row.get(exit_reason_col) not in (None, ""))
            else "unknown"
        )
        tp_reached = (
            to_bool(row.get(tp_reached_col))
            if (tp_reached_col and tp_reached_col in row and row.get(tp_reached_col) not in (None, ""))
            else None
        )
        stop_price = (
            to_optional_float(row.get(stop_price_col), stop_price_col, idx)
            if (stop_price_col and stop_price_col in row)
            else None
        )
        exit_price = (
            to_optional_float(row.get(exit_price_col), exit_price_col, idx)
            if (exit_price_col and exit_price_col in row)
            else None
        )
        mae_raw = (
            to_optional_float(row.get(mae_col), mae_col, idx) if (mae_col and mae_col in row) else None
        )
        mfe_raw = (
            to_optional_float(row.get(mfe_col), mfe_col, idx) if (mfe_col and mfe_col in row) else None
        )
        mae = (-abs(mae_raw * scale)) if mae_raw is not None else None
        mfe = (abs(mfe_raw * scale)) if mfe_raw is not None else None

        notional = to_optional_float(row.get(notional_col), notional_col, idx) if notional_col else None
        if notional is not None and notional <= 0.0:
            raise LoaderError(f"Trade {tid!r} has non-positive notional={notional} in {label} at row {idx}")
        leverage = to_optional_float(row.get(leverage_col), leverage_col, idx) if leverage_col else None
        if leverage is not None and leverage <= 0.0:
            raise LoaderError(f"Trade {tid!r} has non-positive leverage={leverage} in {label} at row {idx}")

        pnl_amount = to_optional_float(row.get(pnl_amount_col), pnl_amount_col, idx) if pnl_amount_col else None
        gross_amount = to_optional_float(row.get(gross_amount_col), gross_amount_col, idx) if gross_amount_col else None
        gross_ret_raw = (
            to_optional_float(row.get(gross_return_col), gross_return_col, idx) if gross_return_col else None
        )
        gross_ret = (gross_ret_raw * scale) if gross_ret_raw is not None else None
        if gross_ret is None and gross_amount is not None and notional is not None:
            gross_ret = gross_amount / notional

        fee_raw = to_optional_float(row.get(fee_col), fee_col, idx) if fee_col else None
        fee_amount, fee_ret = _parse_cost_pair(fee_raw, fee_sign, eff_fee_unit, notional)
        fund_raw = to_optional_float(row.get(funding_col), funding_col, idx) if funding_col else None
        funding_amount, funding_ret = _parse_cost_pair(fund_raw, funding_sign, eff_funding_unit, notional)

        meta: dict[str, Any] = {}
        for logical_k, raw_c in metadata_cols.items():
            val = row.get(raw_c)
            if isinstance(val, str):
                val = val.strip()
                if val == "":
                    val = None
            meta[logical_k] = val

        out.append(
            TradeRecord(
                trade_id=tid,
                domain=domain,
                entry_ts=entry_ts,
                exit_ts=exit_ts,
                side=side,
                entry_price=entry_price,
                ret=ret,
                rule=rule,
                exit_reason=exit_reason,
                tp_reached=tp_reached,
                stop_price=stop_price,
                exit_price=exit_price,
                mae=mae,
                mfe=mfe,
                gross_ret=gross_ret,
                fee_ret=fee_ret,
                funding_ret=funding_ret,
                pnl_amount=pnl_amount,
                gross_amount=gross_amount,
                fee_amount=fee_amount,
                funding_amount=funding_amount,
                notional=notional,
                leverage=leverage,
                metadata=meta,
            )
        )

    out.sort(key=lambda t: (t.domain, t.entry_ts, t.exit_ts, t.trade_id))
    return out


def _infer_bar_seconds(ts_list: list[float]) -> float:
    if len(ts_list) < 2:
        return 3600.0
    diffs = sorted(
        ts_list[i + 1] - ts_list[i]
        for i in range(min(len(ts_list) - 1, 500))
        if ts_list[i + 1] > ts_list[i]
    )
    if not diffs:
        raise LoaderError("OHLCV timestamps are not strictly increasing")
    return diffs[len(diffs) // 2]


def load_ohlcv(cfg: dict[str, Any], base_dir: Path, label: str) -> dict[str, BarSeries]:
    path = resolve_data_path(cfg["file"], base_dir)
    ts_col = cfg.get("ts_col", "ts")
    open_col = cfg.get("open_col", "open")
    high_col = cfg.get("high_col", "high")
    low_col = cfg.get("low_col", "low")
    close_col = cfg.get("close_col", "close")
    domain_col = cfg.get("domain_col")
    default_domain = str(cfg.get("default_domain", "primary"))
    ts_convention = str(cfg.get("ts_convention", "bar_open"))
    explicit_bar_sec = cfg.get("bar_seconds")

    cols = [ts_col, open_col, high_col, low_col, close_col]
    if domain_col:
        cols.append(domain_col)
    rows = read_records(path, columns=cols if path.suffix.lower() == ".parquet" else None)
    if not rows:
        raise LoaderError(f"OHLCV dataset is empty ({label}): {path}")
    first = rows[0]
    for col in (ts_col, open_col, high_col, low_col, close_col):
        _require_col(first, col, label)

    grouped: dict[str, list[tuple[float, float, float, float, float]]] = {}
    for idx, row in enumerate(rows, start=1):
        ts = parse_timestamp_sec(row.get(ts_col), ts_col, idx)
        op = to_float(row.get(open_col), open_col, idx)
        hi = to_float(row.get(high_col), high_col, idx)
        lo = to_float(row.get(low_col), low_col, idx)
        cl = to_float(row.get(close_col), close_col, idx)
        if hi < lo:
            raise LoaderError(f"Invalid OHLCV bar (high {hi} < low {lo}) in {label} at row {idx}")
        dom = (
            str(row.get(domain_col, default_domain)).strip()
            if (domain_col and domain_col in row and row.get(domain_col) not in (None, ""))
            else default_domain
        )
        grouped.setdefault(dom, []).append((ts, op, hi, lo, cl))

    result: dict[str, BarSeries] = {}
    for dom, items in grouped.items():
        items.sort(key=lambda x: x[0])
        dedup: list[tuple[float, float, float, float, float]] = []
        for item in items:
            if dedup and dedup[-1][0] == item[0]:
                dedup[-1] = item
            else:
                dedup.append(item)
        ts_list = [x[0] for x in dedup]
        bar_sec = float(explicit_bar_sec) if explicit_bar_sec is not None else _infer_bar_seconds(ts_list)
        result[dom] = BarSeries(
            domain=dom,
            ts_convention=ts_convention,
            bar_seconds=bar_sec,
            ts=ts_list,
            open=[x[1] for x in dedup],
            high=[x[2] for x in dedup],
            low=[x[3] for x in dedup],
            close=[x[4] for x in dedup],
        )
    return result


def load_features(cfg: dict[str, Any], base_dir: Path, trades: list[TradeRecord]) -> FeatureTable:
    path = resolve_data_path(cfg["file"], base_dir)
    rows = read_records(path)
    if not rows:
        raise LoaderError(f"Features dataset is empty: {path}")

    id_col = cfg.get("id_col", "trade_id")
    feature_ts_col = cfg.get("feature_ts_col")
    domain_col = cfg.get("domain_col")
    default_domain = str(cfg.get("default_domain", "primary"))
    explicit_cols = cfg.get("feature_cols")
    feature_groups = cfg.get("feature_groups") or {}
    allow_unverified = bool(cfg.get("allow_unverified_causality", False))

    first = rows[0]
    _require_col(first, id_col, "inputs.features")
    if feature_ts_col:
        _require_col(first, feature_ts_col, "inputs.features")
    if domain_col:
        _require_col(first, domain_col, "inputs.features")

    meta_cols = {id_col}
    if feature_ts_col:
        meta_cols.add(feature_ts_col)
    if domain_col:
        meta_cols.add(domain_col)

    if explicit_cols is not None:
        feature_names = [str(c) for c in explicit_cols]
        for col in feature_names:
            _require_col(first, col, "inputs.features")
    else:
        feature_names = [k for k in first.keys() if k not in meta_cols]
    if not feature_names:
        raise LoaderError("No numeric feature columns found in inputs.features")

    trades_by_key = {(t.domain, t.trade_id): t for t in trades}
    trades_by_tid: dict[str, list[TradeRecord]] = {}
    for t in trades:
        trades_by_tid.setdefault(t.trade_id, []).append(t)

    rows_by_tid: dict[str, list[float | None]] = {}
    rows_by_key: dict[tuple[str, str], list[float | None]] = {}
    lookahead_checked = bool(feature_ts_col)
    if lookahead_checked:
        causality_status = "verified_timestamp"
    elif allow_unverified:
        causality_status = "user_asserted_static"
    else:
        causality_status = "unverified_causality"

    orphan_feature_rows = 0
    domain_mismatch_rows = 0

    for idx, row in enumerate(rows, start=1):
        raw_tid = row.get(id_col)
        tid = "" if raw_tid is None else str(raw_tid).strip()
        if not tid:
            raise LoaderError(f"Empty trade id in inputs.features at row {idx}")
        if domain_col:
            raw_dom = row.get(domain_col)
            dom = str(raw_dom).strip() if (raw_dom not in (None, "") and str(raw_dom).strip()) else default_domain
            key = (dom, tid)
            if key in rows_by_key:
                raise LoaderError(f"Duplicate (domain, trade_id)={key!r} in inputs.features at row {idx}")
            matched_trade = trades_by_key.get(key)
            if matched_trade is None:
                if tid in trades_by_tid:
                    domain_mismatch_rows += 1
                else:
                    orphan_feature_rows += 1
        else:
            if tid in rows_by_tid:
                raise LoaderError(f"Duplicate trade_id {tid!r} in inputs.features at row {idx}")
            cands = trades_by_tid.get(tid, [])
            if len(cands) > 1:
                raise LoaderError(
                    f"Ambiguous trade_id {tid!r} spans multiple domains in inputs.trades; "
                    "add domain_col to inputs.features"
                )
            matched_trade = cands[0] if cands else None
            if matched_trade is None:
                orphan_feature_rows += 1
            key = (matched_trade.domain, tid) if matched_trade is not None else (default_domain, tid)

        if feature_ts_col and matched_trade is not None:
            fts = parse_timestamp_sec(row.get(feature_ts_col), feature_ts_col, idx)
            if fts > matched_trade.entry_ts + 1e-6:
                raise LoaderError(
                    f"Lookahead violation in inputs.features for trade {key!r}: "
                    f"feature_ts ({fts}) > entry_ts ({matched_trade.entry_ts})"
                )

        vals = [to_optional_float(row.get(c), c, idx) for c in feature_names]
        rows_by_key[key] = vals
        if not domain_col:
            rows_by_tid[tid] = vals

    clean_groups: dict[str, list[str]] = {}
    name_set = set(feature_names)
    for gname, gcols in feature_groups.items():
        unknown = [c for c in gcols if c not in name_set]
        if unknown:
            raise LoaderError(f"feature_groups[{gname!r}] references unknown feature(s): {unknown}")
        clean_groups[str(gname)] = [str(c) for c in gcols]

    matched_trades_n = sum(1 for t in trades if (t.domain, t.trade_id) in rows_by_key)
    audit = {
        "feature_rows": len(rows),
        "matched_trades": matched_trades_n,
        "trades_missing_features": len(trades) - matched_trades_n,
        "orphan_feature_rows": orphan_feature_rows,
        "domain_mismatch_rows": domain_mismatch_rows,
    }
    return FeatureTable(
        feature_names=feature_names,
        feature_groups=clean_groups,
        rows_by_trade_id=rows_by_tid,
        lookahead_checked=lookahead_checked,
        causality_status=causality_status,
        rows_by_key=rows_by_key,
        audit=audit,
    )
