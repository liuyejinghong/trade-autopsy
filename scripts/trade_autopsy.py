"""trade-autopsy CLI: 6-module quantitative trade loss forensics (pure Python 3.11+ stdlib).

Usage:
    python3 scripts/trade_autopsy.py --config examples/trade-autopsy.toml \
        --json out/autopsy.json --markdown out/autopsy.md
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from io_formats import LoaderError, parse_timestamp_sec  # noqa: E402
from io_loaders import load_features, load_ohlcv, load_trades  # noqa: E402
from module_meta import run_meta_labeling  # noqa: E402
from modules_price import run_edge_ratio, run_mae_mfe_taxonomy, run_wick_sweep_audit  # noqa: E402
from modules_sequence import run_loss_clustering, run_whipsaw_attribution  # noqa: E402
from reporting import build_definition_metadata, build_definitions, embed_json_in_html, render_markdown  # noqa: E402


class ConfigError(ValueError):
    """Raised when configuration contains unknown keys, invalid types, or out-of-range values."""


_TOP_KEYS = {"project", "inputs", "analysis", "thresholds"}
_PROJECT_KEYS = {"name", "description"}
_INPUT_SECTIONS: dict[str, set[str]] = {
    "trades": {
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
    },
    "ohlcv_fine": {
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
    },
    "ohlcv_anchor": {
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
    },
    "features": {
        "file",
        "id_col",
        "feature_ts_col",
        "domain_col",
        "feature_cols",
        "feature_groups",
    },
}

_ANALYSIS_DEFAULTS: dict[str, Any] = {
    "loss_deadband": 0.0001,
    "instant_adverse_mfe_pct": 0.005,
    "tp1_threshold_pct": 0.011,
    "friction_loss_cap_pct": 0.004,
    "hard_stop_pct": 0.05,
    "post_exit_horizon_hours": 24.0,
    "post_exit_rebound_pct": 0.018,
    "edge_horizons_hours": [3.0, 6.0, 12.0, 24.0, 48.0, 72.0],
    "atr_period": 14,
    "min_rule_trades": 10,
    "anchor_stop_reasons": ["anchor_stop", "structural_stop"],
    "buffer_test_pcts": [0.0015, 0.003, 0.005],
    "rolling_loss_window_hours": 48.0,
    "reverse_exit_reasons": ["reverse_flat", "reverse_exit", "flip"],
    "whipsaw_max_gap_seconds": 3600.0,
    "cv_folds": 5,
    "embargo_pct": 0.01,
    "meta_l2_reg": 1.0,
    "discovery_ratio": 0.70,
    "split_ts": None,
    "mda_repeats": 3,
    "seed": 42,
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


def load_and_validate_config(config_path: Path) -> dict[str, Any]:
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")
    suffix = config_path.suffix.lower()
    raw_text = config_path.read_text(encoding="utf-8")
    if suffix == ".toml":
        raw = tomllib.loads(raw_text)
    elif suffix == ".json":
        raw = json.loads(raw_text)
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
        if sec_name == "trades":
            unit = sec_val.get("return_unit", "decimal")
            if unit not in ("decimal", "percent"):
                raise ConfigError(f"[inputs.trades].return_unit must be 'decimal' or 'percent', got {unit!r}")
        if sec_name in ("ohlcv_fine", "ohlcv_anchor"):
            conv = sec_val.get("ts_convention", "bar_open")
            if conv not in ("bar_open", "bar_close"):
                raise ConfigError(f"[inputs.{sec_name}].ts_convention must be 'bar_open' or 'bar_close', got {conv!r}")
            if "bar_seconds" in sec_val:
                _as_pos_float(sec_val["bar_seconds"], f"inputs.{sec_name}.bar_seconds")
        clean_inputs[sec_name] = dict(sec_val)

    analysis_raw = raw.get("analysis", {})
    if not isinstance(analysis_raw, dict):
        raise ConfigError("[analysis] must be a table/object")
    _reject_unknown_keys(analysis_raw, set(_ANALYSIS_DEFAULTS.keys()), "analysis")
    analysis = {**_ANALYSIS_DEFAULTS, **analysis_raw}
    analysis["loss_deadband"] = _as_pos_float(analysis["loss_deadband"], "analysis.loss_deadband", allow_zero=True)
    analysis["instant_adverse_mfe_pct"] = _as_pos_float(analysis["instant_adverse_mfe_pct"], "analysis.instant_adverse_mfe_pct", allow_zero=True)
    analysis["tp1_threshold_pct"] = _as_pos_float(analysis["tp1_threshold_pct"], "analysis.tp1_threshold_pct")
    analysis["friction_loss_cap_pct"] = _as_pos_float(analysis["friction_loss_cap_pct"], "analysis.friction_loss_cap_pct", allow_zero=True)
    analysis["hard_stop_pct"] = _as_pos_float(analysis["hard_stop_pct"], "analysis.hard_stop_pct")
    analysis["post_exit_horizon_hours"] = _as_pos_float(analysis["post_exit_horizon_hours"], "analysis.post_exit_horizon_hours")
    analysis["post_exit_rebound_pct"] = _as_pos_float(analysis["post_exit_rebound_pct"], "analysis.post_exit_rebound_pct")
    analysis["rolling_loss_window_hours"] = _as_pos_float(analysis["rolling_loss_window_hours"], "analysis.rolling_loss_window_hours")
    analysis["whipsaw_max_gap_seconds"] = _as_pos_float(analysis["whipsaw_max_gap_seconds"], "analysis.whipsaw_max_gap_seconds", allow_zero=True)
    analysis["meta_l2_reg"] = _as_pos_float(analysis["meta_l2_reg"], "analysis.meta_l2_reg")
    analysis["embargo_pct"] = _as_pos_float(analysis["embargo_pct"], "analysis.embargo_pct", allow_zero=True)
    if analysis["embargo_pct"] >= 0.5:
        raise ConfigError("analysis.embargo_pct must be < 0.5")
    analysis["discovery_ratio"] = _as_pos_float(analysis["discovery_ratio"], "analysis.discovery_ratio")
    if not (0.1 <= analysis["discovery_ratio"] <= 0.9):
        raise ConfigError("analysis.discovery_ratio must be in [0.1, 0.9]")
    if isinstance(analysis["cv_folds"], bool) or not isinstance(analysis["cv_folds"], int) or analysis["cv_folds"] < 2:
        raise ConfigError("analysis.cv_folds must be an integer >= 2")
    if isinstance(analysis["atr_period"], bool) or not isinstance(analysis["atr_period"], int) or analysis["atr_period"] < 2:
        raise ConfigError("analysis.atr_period must be an integer >= 2")
    if isinstance(analysis["min_rule_trades"], bool) or not isinstance(analysis["min_rule_trades"], int) or analysis["min_rule_trades"] < 1:
        raise ConfigError("analysis.min_rule_trades must be an integer >= 1")
    if isinstance(analysis["mda_repeats"], bool) or not isinstance(analysis["mda_repeats"], int) or analysis["mda_repeats"] < 1:
        raise ConfigError("analysis.mda_repeats must be an integer >= 1")
    if not isinstance(analysis["edge_horizons_hours"], list) or not analysis["edge_horizons_hours"]:
        raise ConfigError("analysis.edge_horizons_hours must be a non-empty list")
    analysis["edge_horizons_hours"] = [_as_pos_float(h, "analysis.edge_horizons_hours[]") for h in analysis["edge_horizons_hours"]]
    if not isinstance(analysis["buffer_test_pcts"], list):
        raise ConfigError("analysis.buffer_test_pcts must be a list")
    analysis["buffer_test_pcts"] = [_as_pos_float(b, "analysis.buffer_test_pcts[]") for b in analysis["buffer_test_pcts"]]
    if analysis["split_ts"] is not None:
        analysis["split_ts"] = parse_timestamp_sec(analysis["split_ts"], "analysis.split_ts", 0)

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
    }


def run_autopsy(config: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    inputs = config["inputs"]
    analysis = config["analysis"]
    thresholds = config["thresholds"]

    trades = load_trades(inputs["trades"], base_dir)
    fine_bars = load_ohlcv(inputs["ohlcv_fine"], base_dir, "inputs.ohlcv_fine") if "ohlcv_fine" in inputs else None
    anchor_bars = load_ohlcv(inputs["ohlcv_anchor"], base_dir, "inputs.ohlcv_anchor") if "ohlcv_anchor" in inputs else None
    features = load_features(inputs["features"], base_dir, trades) if "features" in inputs else None

    m3, reclaimed_ids = run_wick_sweep_audit(trades, anchor_bars, fine_bars, analysis, thresholds)
    m1 = run_mae_mfe_taxonomy(trades, fine_bars, reclaimed_ids, analysis, thresholds)
    m2 = run_edge_ratio(trades, fine_bars, anchor_bars, analysis, thresholds)
    m4 = run_loss_clustering(trades, analysis, thresholds)
    m5 = run_whipsaw_attribution(trades, fine_bars, analysis, thresholds)
    m6 = run_meta_labeling(trades, features, analysis, thresholds)

    deadband = float(analysis["loss_deadband"])
    losers = [t for t in trades if t.ret < -deadband]
    version_file = _SCRIPT_DIR.parent / "VERSION"
    version = version_file.read_text(encoding="utf-8").strip() if version_file.is_file() else "0.1.0"

    return {
        "tool": "trade-autopsy",
        "version": version,
        "generated_at_utc": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "project": {
            "name": config["project"]["name"],
            "description": config["project"]["description"],
            "total_trades": len(trades),
            "losing_trades": len(losers),
            "gross_loss_pct": round(sum(t.ret for t in losers) * 100.0, 2),
            "domains": sorted({t.domain for t in trades}),
        },
        "modules": {
            "module1_mae_mfe_taxonomy": m1,
            "module2_edge_ratio": m2,
            "module3_wick_sweep_audit": m3,
            "module4_loss_clustering": m4,
            "module5_whipsaw_attribution": m5,
            "module6_meta_labeling": m6,
        },
        "definitions": build_definitions(config),
        "definition_metadata": build_definition_metadata(config),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="trade-autopsy: 6-module quantitative trade loss forensics CLI.")
    parser.add_argument("--config", required=True, help="Path to TOML or JSON config file.")
    parser.add_argument("--json", dest="out_json", help="Path to write strict RFC 8259 JSON report.")
    parser.add_argument("--markdown", dest="out_md", help="Path to write 1-page Markdown report.")
    parser.add_argument("--lang", choices=["zh", "en"], default="zh", help="Markdown report language (default: zh).")
    parser.add_argument("--embed", dest="embed_html", help="Existing HTML file whose JSON script block will be updated.")
    parser.add_argument("--embed-id", default="trade-autopsy-data", help="Script element id for --embed.")
    args = parser.parse_args(argv)

    try:
        cfg_path = Path(args.config).resolve()
        config = load_and_validate_config(cfg_path)
        report = run_autopsy(config, cfg_path.parent)
    except (ConfigError, LoaderError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    json_text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json_text, encoding="utf-8")
    if args.out_md:
        md_p = Path(args.out_md)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(render_markdown(report, lang=args.lang), encoding="utf-8")
    if args.embed_html:
        embed_json_in_html(Path(args.embed_html), report, element_id=args.embed_id)
    if not args.out_json and not args.out_md and not args.embed_html:
        sys.stdout.write(json_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
