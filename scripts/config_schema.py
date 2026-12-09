"""Strict fail-closed TOML/JSON configuration schema and validation for trade-autopsy."""

from __future__ import annotations

import json
import math
import tomllib
from pathlib import Path
from typing import Any

from io_formats import parse_timestamp_sec
from modules_accounting import _BUILTIN_FILTER_FIELDS


class ConfigError(ValueError):
    """Raised when configuration contains unknown keys, invalid types, or out-of-range values."""


_TOP_KEYS = {"project", "inputs", "analysis", "thresholds", "hygiene", "reconciliation", "report"}
_PROJECT_KEYS = {"name", "description"}

_TRADE_INPUT_KEYS = {
    "file",
    "id_col",
    "entry_ts_col",
    "exit_ts_col",
    "side_col",
    "entry_price_col",
    "return_col",
    "return_unit",
    "rule_col",
    "exit_reason_col",
    "tp_reached_col",
    "stop_price_col",
    "exit_price_col",
    "mae_col",
    "mfe_col",
    "domain_col",
    "default_domain",
    "gross_return_col",
    "fee_col",
    "funding_col",
    "pnl_amount_col",
    "gross_amount_col",
    "notional_col",
    "leverage_col",
    "fee_unit",
    "fee_sign",
    "funding_unit",
    "funding_sign",
    "metadata_cols",
}

_OHLCV_INPUT_KEYS = {
    "file",
    "ts_col",
    "open_col",
    "high_col",
    "low_col",
    "close_col",
    "domain_col",
    "default_domain",
    "ts_convention",
    "bar_seconds",
}

_INPUT_SECTIONS: dict[str, set[str]] = {
    "trades": _TRADE_INPUT_KEYS,
    "reference_trades": _TRADE_INPUT_KEYS,
    "ohlcv_fine": _OHLCV_INPUT_KEYS,
    "ohlcv_anchor": _OHLCV_INPUT_KEYS,
    "features": {
        "file",
        "id_col",
        "feature_ts_col",
        "domain_col",
        "default_domain",
        "feature_cols",
        "feature_groups",
        "allow_unverified_causality",
    },
}

_DERIVED_FEATURE_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "feature_set": "standard_v1",
    "asof": "closed_at_or_before",
    "feed_meta": False,
}

_ANALYSIS_DEFAULTS: dict[str, Any] = {
    "loss_deadband": 0.0001,
    "breakeven_win_cap_pct": 0.0025,
    "instant_adverse_mfe_pct": 0.005,
    "tp1_threshold_pct": 0.011,
    "friction_loss_cap_pct": 0.004,
    "hard_stop_pct": 0.05,
    "post_exit_horizon_hours": 24.0,
    "post_exit_horizons_hours": [1.0, 4.0, 12.0],
    "post_exit_rebound_pct": 0.018,
    "edge_horizons_hours": [3.0, 6.0, 12.0, 24.0, 48.0, 72.0],
    "atr_period": 14,
    "min_rule_trades": 10,
    "anchor_stop_reasons": ["anchor_stop", "structural_stop"],
    "buffer_test_pcts": [0.0015, 0.003, 0.005],
    "rolling_loss_window_hours": 48.0,
    "m4_pool_domains": False,
    "reverse_exit_reasons": ["reverse_flat", "reverse_exit", "flip"],
    "whipsaw_max_gap_seconds": 3600.0,
    "cv_folds": 5,
    "embargo_pct": 0.01,
    "meta_l2_reg": 1.0,
    "meta_min_samples": 30,
    "meta_min_class_count": 8,
    "meta_min_slice_samples": 15,
    "meta_label_mode": "net_above_deadband",
    "discovery_ratio": 0.70,
    "split_ts": None,
    "mda_repeats": 3,
    "seed": 42,
    "derived_features": dict(_DERIVED_FEATURE_DEFAULTS),
}

_THRESHOLD_DEFAULTS: dict[str, float] = {
    "instant_adverse_caution": 0.45,
    "instant_adverse_warning": 0.65,
    "wick_loss_share_caution": 0.12,
    "wick_loss_share_warning": 0.25,
    "edge_ratio_warning": 1.0,
    "wick_reclaim_caution": 0.35,
    "wick_reclaim_warning": 0.50,
    "runs_p_warning": 0.05,
    "whipsaw_double_hit_caution": 0.25,
    "whipsaw_double_hit_warning": 0.35,
    "meta_auc_signal_min": 0.54,
}

_RECON_DEFAULTS: dict[str, Any] = {
    "entry_window_seconds": 3600.0,
    "exit_window_seconds": None,
    "price_tolerance_pct": None,
    "require_same_domain": True,
    "require_same_side": True,
    "ambiguous_match": "best_cost",
    "version_divergence_labeled": False,
}

_REPORT_DEFAULTS: dict[str, Any] = {
    "period": "month",
    "top_periods_n": 0,
    "top_losers_n": 0,
    "include_regime_slices": False,
}

_HYGIENE_OPS = {"eq", "neq", "in", "not_in", "exists", "missing"}


def _reject_unknown_keys(section: dict[str, Any], allowed: set[str], label: str) -> None:
    unknown = sorted(set(section.keys()) - allowed)
    if unknown:
        raise ConfigError(f"Unknown key(s) in [{label}]: {', '.join(unknown)}")


def _as_pos_float(val: Any, name: str, allow_zero: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ConfigError(f"{name} must be a finite number, got {val!r}")
    num = float(val)
    if (allow_zero and num < 0.0) or (not allow_zero and num <= 0.0):
        raise ConfigError(f"{name} must be {'non-negative' if allow_zero else 'positive'}, got {num}")
    return num


def _as_int(val: Any, name: str, min_val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise ConfigError(f"{name} must be an integer >= {min_val}, got {val!r}")
    return val


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ConfigError(f"{name} must be a boolean, got {val!r}")
    return val


def _validate_trade_input(sec_val: dict[str, Any], sec_name: str) -> None:
    unit = sec_val.get("return_unit", "decimal")
    if unit not in ("decimal", "percent"):
        raise ConfigError(f"[inputs.{sec_name}].return_unit must be 'decimal' or 'percent', got {unit!r}")
    for key in ("fee_unit", "funding_unit"):
        if key in sec_val and sec_val[key] not in ("amount", "decimal", "percent"):
            raise ConfigError(f"[inputs.{sec_name}].{key} must be 'amount', 'decimal', or 'percent'")
    for key in ("fee_sign", "funding_sign"):
        if key in sec_val and sec_val[key] not in ("cost_positive", "signed"):
            raise ConfigError(f"[inputs.{sec_name}].{key} must be 'cost_positive' or 'signed'")
    if "metadata_cols" in sec_val:
        mc = sec_val["metadata_cols"]
        if not isinstance(mc, dict) or not all(
            isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip() for k, v in mc.items()
        ):
            raise ConfigError(f"[inputs.{sec_name}].metadata_cols must map non-empty strings to column names")


def _as_str_list(val: Any, name: str) -> list[str]:
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        raise ConfigError(f"{name} must be a list of strings, got {val!r}")
    return [str(x) for x in val]


def _is_scalar(val: Any) -> bool:
    return isinstance(val, (str, int, float, bool))


def _validate_hygiene(raw_hyg: Any, trades_cfg: dict[str, Any]) -> dict[str, Any]:
    if raw_hyg is None:
        return {"exclude_if": []}
    if not isinstance(raw_hyg, dict):
        raise ConfigError("[hygiene] must be a table/object")
    _reject_unknown_keys(raw_hyg, {"exclude_if"}, "hygiene")
    rules = raw_hyg.get("exclude_if", [])
    if not isinstance(rules, list):
        raise ConfigError("[hygiene].exclude_if must be a list of filter rule tables")
    known_fields = set(_BUILTIN_FILTER_FIELDS) | set((trades_cfg.get("metadata_cols") or {}).keys())
    clean_rules: list[dict[str, Any]] = []
    for i, r in enumerate(rules, start=1):
        if not isinstance(r, dict):
            raise ConfigError(f"[hygiene].exclude_if[{i}] must be a table/object")
        _reject_unknown_keys(r, {"field", "op", "value", "values", "label"}, f"hygiene.exclude_if[{i}]")
        fld, op = r.get("field"), r.get("op")
        if not isinstance(fld, str) or fld not in known_fields:
            raise ConfigError(
                f"[hygiene].exclude_if[{i}].field {fld!r} is unknown; expected one of {sorted(known_fields)}"
            )
        if not isinstance(op, str) or op not in _HYGIENE_OPS:
            raise ConfigError(f"[hygiene].exclude_if[{i}].op {op!r} must be one of {sorted(_HYGIENE_OPS)}")
        if "label" in r and (not isinstance(r["label"], str) or not r["label"].strip()):
            raise ConfigError(f"[hygiene].exclude_if[{i}].label must be a non-empty string")
        if op in ("eq", "neq"):
            if "value" not in r or not _is_scalar(r["value"]):
                raise ConfigError(f"[hygiene].exclude_if[{i}] with op={op!r} requires scalar 'value'")
        if op in ("in", "not_in"):
            vals = r.get("values")
            if not isinstance(vals, list) or not vals or not all(_is_scalar(v) for v in vals):
                raise ConfigError(f"[hygiene].exclude_if[{i}] with op={op!r} requires non-empty scalar list 'values'")
        clean_rules.append(dict(r))
    return {"exclude_if": clean_rules}


def _validate_reconciliation(raw_rec: Any) -> dict[str, Any]:
    if raw_rec is None:
        return dict(_RECON_DEFAULTS)
    if not isinstance(raw_rec, dict):
        raise ConfigError("[reconciliation] must be a table/object")
    _reject_unknown_keys(raw_rec, set(_RECON_DEFAULTS.keys()), "reconciliation")
    rec = {**_RECON_DEFAULTS, **raw_rec}
    rec["entry_window_seconds"] = _as_pos_float(rec["entry_window_seconds"], "reconciliation.entry_window_seconds", allow_zero=True)
    if rec["exit_window_seconds"] is not None:
        rec["exit_window_seconds"] = _as_pos_float(rec["exit_window_seconds"], "reconciliation.exit_window_seconds", allow_zero=True)
    if rec["price_tolerance_pct"] is not None:
        rec["price_tolerance_pct"] = _as_pos_float(rec["price_tolerance_pct"], "reconciliation.price_tolerance_pct", allow_zero=True)
    rec["require_same_domain"] = _as_bool(rec["require_same_domain"], "reconciliation.require_same_domain")
    rec["require_same_side"] = _as_bool(rec["require_same_side"], "reconciliation.require_same_side")
    rec["version_divergence_labeled"] = _as_bool(rec["version_divergence_labeled"], "reconciliation.version_divergence_labeled")
    if rec["ambiguous_match"] not in ("best_cost", "fail"):
        raise ConfigError("reconciliation.ambiguous_match must be 'best_cost' or 'fail'")
    return rec


def _validate_report(raw_rep: Any) -> dict[str, Any]:
    if raw_rep is None:
        return dict(_REPORT_DEFAULTS)
    if not isinstance(raw_rep, dict):
        raise ConfigError("[report] must be a table/object")
    _reject_unknown_keys(raw_rep, set(_REPORT_DEFAULTS.keys()), "report")
    rep = {**_REPORT_DEFAULTS, **raw_rep}
    if rep["period"] not in ("month", "week", "quarter"):
        raise ConfigError("report.period must be 'month', 'week', or 'quarter'")
    rep["top_periods_n"] = _as_int(rep["top_periods_n"], "report.top_periods_n", 0)
    rep["top_losers_n"] = _as_int(rep["top_losers_n"], "report.top_losers_n", 0)
    rep["include_regime_slices"] = _as_bool(rep["include_regime_slices"], "report.include_regime_slices")
    return rep


def load_and_validate_config(config_path: Path) -> dict[str, Any]:
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")
    suffix = config_path.suffix.lower()
    raw_text = config_path.read_text(encoding="utf-8")
    if suffix == ".toml":
        try:
            raw = tomllib.loads(raw_text)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"Invalid TOML syntax in {config_path}: {exc}") from exc
    elif suffix == ".json":
        try:
            raw = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"Invalid JSON syntax in {config_path}: {exc}") from exc
    else:
        raise ConfigError(f"Unsupported config format {suffix!r}; expected .toml or .json")
    if not isinstance(raw, dict):
        raise ConfigError("Top-level config must be a table/object")
    _reject_unknown_keys(raw, _TOP_KEYS, "root")

    proj = raw.get("project")
    if not isinstance(proj, dict) or not str(proj.get("name", "")).strip():
        raise ConfigError("[project].name is required")
    _reject_unknown_keys(proj, _PROJECT_KEYS, "project")

    inputs = raw.get("inputs")
    if not isinstance(inputs, dict) or "trades" not in inputs:
        raise ConfigError("[inputs.trades] section is required")
    _reject_unknown_keys(inputs, set(_INPUT_SECTIONS.keys()), "inputs")
    clean_inputs: dict[str, dict[str, Any]] = {}
    for sec_name, sec_val in inputs.items():
        if not isinstance(sec_val, dict):
            raise ConfigError(f"[inputs.{sec_name}] must be a table/object")
        _reject_unknown_keys(sec_val, _INPUT_SECTIONS[sec_name], f"inputs.{sec_name}")
        if not str(sec_val.get("file", "")).strip():
            raise ConfigError(f"[inputs.{sec_name}].file is required")
        if sec_name in ("trades", "reference_trades"):
            _validate_trade_input(sec_val, sec_name)
        if sec_name in ("ohlcv_fine", "ohlcv_anchor"):
            conv = sec_val.get("ts_convention", "bar_open")
            if conv not in ("bar_open", "bar_close"):
                raise ConfigError(f"[inputs.{sec_name}].ts_convention must be 'bar_open' or 'bar_close', got {conv!r}")
            if "bar_seconds" in sec_val:
                _as_pos_float(sec_val["bar_seconds"], f"inputs.{sec_name}.bar_seconds")
        if sec_name == "features":
            if "allow_unverified_causality" in sec_val:
                _as_bool(sec_val["allow_unverified_causality"], "inputs.features.allow_unverified_causality")
            if "feature_cols" in sec_val:
                _as_str_list(sec_val["feature_cols"], "inputs.features.feature_cols")
            if "feature_groups" in sec_val:
                fg = sec_val["feature_groups"]
                if not isinstance(fg, dict) or not all(isinstance(k, str) for k in fg.keys()):
                    raise ConfigError("inputs.features.feature_groups must be a table mapping group names to lists of feature names")
                for gk, gv in fg.items():
                    _as_str_list(gv, f"inputs.features.feature_groups.{gk}")
        clean_inputs[sec_name] = dict(sec_val)

    analysis_raw = raw.get("analysis", {})
    if not isinstance(analysis_raw, dict):
        raise ConfigError("[analysis] must be a table/object")
    _reject_unknown_keys(analysis_raw, set(_ANALYSIS_DEFAULTS.keys()), "analysis")
    analysis = {**_ANALYSIS_DEFAULTS, **analysis_raw}
    for k, allow_z in (
        ("loss_deadband", True),
        ("breakeven_win_cap_pct", True),
        ("instant_adverse_mfe_pct", True),
        ("tp1_threshold_pct", False),
        ("friction_loss_cap_pct", True),
        ("hard_stop_pct", False),
        ("post_exit_horizon_hours", False),
        ("post_exit_rebound_pct", False),
        ("rolling_loss_window_hours", False),
        ("whipsaw_max_gap_seconds", True),
        ("meta_l2_reg", False),
        ("embargo_pct", True),
        ("discovery_ratio", False),
    ):
        analysis[k] = _as_pos_float(analysis[k], f"analysis.{k}", allow_zero=allow_z)
    if analysis["breakeven_win_cap_pct"] < analysis["loss_deadband"]:
        raise ConfigError("analysis.breakeven_win_cap_pct must be >= analysis.loss_deadband")
    if analysis["embargo_pct"] >= 0.5:
        raise ConfigError("analysis.embargo_pct must be < 0.5")
    if not (0.1 <= analysis["discovery_ratio"] <= 0.9):
        raise ConfigError("analysis.discovery_ratio must be in [0.1, 0.9]")
    for k, mv in (
        ("cv_folds", 2),
        ("atr_period", 2),
        ("min_rule_trades", 1),
        ("mda_repeats", 1),
        ("meta_min_samples", 10),
        ("meta_min_class_count", 2),
        ("meta_min_slice_samples", 10),
        ("seed", 0),
    ):
        analysis[k] = _as_int(analysis[k], f"analysis.{k}", mv)
    analysis["anchor_stop_reasons"] = _as_str_list(analysis["anchor_stop_reasons"], "analysis.anchor_stop_reasons")
    analysis["reverse_exit_reasons"] = _as_str_list(analysis["reverse_exit_reasons"], "analysis.reverse_exit_reasons")
    analysis["m4_pool_domains"] = _as_bool(analysis["m4_pool_domains"], "analysis.m4_pool_domains")
    if analysis["meta_label_mode"] not in ("net_above_deadband", "substantive_win", "gross_above_deadband"):
        raise ConfigError("analysis.meta_label_mode must be 'net_above_deadband', 'substantive_win', or 'gross_above_deadband'")
    for list_k in ("edge_horizons_hours", "post_exit_horizons_hours"):
        if not isinstance(analysis[list_k], list) or not analysis[list_k]:
            raise ConfigError(f"analysis.{list_k} must be a non-empty list")
        analysis[list_k] = [_as_pos_float(h, f"analysis.{list_k}[]") for h in analysis[list_k]]
    if not isinstance(analysis["buffer_test_pcts"], list):
        raise ConfigError("analysis.buffer_test_pcts must be a list")
    analysis["buffer_test_pcts"] = [_as_pos_float(b, "analysis.buffer_test_pcts[]") for b in analysis["buffer_test_pcts"]]
    if analysis["split_ts"] is not None:
        analysis["split_ts"] = parse_timestamp_sec(analysis["split_ts"], "analysis.split_ts", 0)

    df_raw = analysis_raw.get("derived_features", {})
    if not isinstance(df_raw, dict):
        raise ConfigError("[analysis.derived_features] must be a table/object")
    _reject_unknown_keys(df_raw, set(_DERIVED_FEATURE_DEFAULTS.keys()), "analysis.derived_features")
    df_clean = {**_DERIVED_FEATURE_DEFAULTS, **df_raw}
    df_clean["enabled"] = _as_bool(df_clean["enabled"], "analysis.derived_features.enabled")
    df_clean["feed_meta"] = _as_bool(df_clean["feed_meta"], "analysis.derived_features.feed_meta")
    if df_clean["feature_set"] != "standard_v1":
        raise ConfigError(f"Unsupported analysis.derived_features.feature_set: {df_clean['feature_set']!r}")
    if df_clean["asof"] not in ("closed_at_or_before", "strictly_before"):
        raise ConfigError("analysis.derived_features.asof must be 'closed_at_or_before' or 'strictly_before'")
    analysis["derived_features"] = df_clean

    thr_raw = raw.get("thresholds", {})
    if not isinstance(thr_raw, dict):
        raise ConfigError("[thresholds] must be a table/object")
    _reject_unknown_keys(thr_raw, set(_THRESHOLD_DEFAULTS.keys()), "thresholds")
    thresholds = {k: _as_pos_float(thr_raw.get(k, v), f"thresholds.{k}", allow_zero=True) for k, v in _THRESHOLD_DEFAULTS.items()}

    return {
        "project": {"name": str(proj["name"]).strip(), "description": str(proj.get("description", "")).strip()},
        "inputs": clean_inputs,
        "analysis": analysis,
        "thresholds": thresholds,
        "hygiene": _validate_hygiene(raw.get("hygiene"), clean_inputs["trades"]),
        "reconciliation": _validate_reconciliation(raw.get("reconciliation")),
        "report": _validate_report(raw.get("report")),
    }
