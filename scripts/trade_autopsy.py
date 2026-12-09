"""trade-autopsy CLI: Quantitative trade loss forensics for backtest & live ledgers (pure Python 3.11+ stdlib).

Usage:
    python3 scripts/trade_autopsy.py --config examples/trade-autopsy.toml \
        --json out/autopsy.json --markdown out/autopsy.md
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from config_schema import (  # noqa: E402, F401
    ConfigError,
    _ANALYSIS_DEFAULTS,
    _RECON_DEFAULTS,
    _REPORT_DEFAULTS,
    _THRESHOLD_DEFAULTS,
    load_and_validate_config,
)
from io_formats import LoaderError  # noqa: E402
from io_loaders import load_features, load_ohlcv, load_trades  # noqa: E402
from module_meta import run_meta_labeling  # noqa: E402
from modules_accounting import (  # noqa: E402
    run_economics_breakdown,
    run_hygiene_filter,
    run_reference_reconciliation,
)
from modules_price import run_edge_ratio, run_mae_mfe_taxonomy, run_wick_sweep_audit  # noqa: E402
from modules_regime import derive_standard_features, run_regime_and_period_attribution  # noqa: E402
from modules_sequence import run_loss_clustering, run_whipsaw_attribution  # noqa: E402
from reporting import embed_json_in_html, render_markdown  # noqa: E402
from reporting_defs import build_definition_metadata, build_definitions  # noqa: E402


def run_autopsy(config: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    inputs = config["inputs"]
    analysis = config["analysis"]
    thresholds = config["thresholds"]
    hygiene_cfg = config.get("hygiene", {"exclude_if": []})
    recon_cfg = config.get("reconciliation", dict(_RECON_DEFAULTS))
    report_cfg = config.get("report", dict(_REPORT_DEFAULTS))

    raw_trades = load_trades(inputs["trades"], base_dir, "inputs.trades")
    ref_trades = (
        load_trades(inputs["reference_trades"], base_dir, "inputs.reference_trades")
        if "reference_trades" in inputs
        else None
    )
    fine_bars = load_ohlcv(inputs["ohlcv_fine"], base_dir, "inputs.ohlcv_fine") if "ohlcv_fine" in inputs else None
    anchor_bars = load_ohlcv(inputs["ohlcv_anchor"], base_dir, "inputs.ohlcv_anchor") if "ohlcv_anchor" in inputs else None

    # M0: Hygiene -> Economics -> Reference Reconciliation
    trades, hygiene_out = run_hygiene_filter(raw_trades, hygiene_cfg)
    economics_out = run_economics_breakdown(trades, analysis)
    recon_out, _ = run_reference_reconciliation(trades, ref_trades, recon_cfg)

    # Optional standard_v1 strictly causal derived features
    df_cfg = analysis.get("derived_features") or {}
    derived_table, derived_meta = (
        derive_standard_features(trades, anchor_bars, analysis)
        if df_cfg.get("enabled")
        else (None, {"available": False, "reason": "analysis.derived_features.enabled is false"})
    )

    user_features = load_features(inputs["features"], base_dir, trades) if "features" in inputs else None
    meta_features = user_features if user_features is not None else (derived_table if df_cfg.get("feed_meta") else None)

    m3, reclaimed_ids = run_wick_sweep_audit(trades, anchor_bars, fine_bars, analysis, thresholds, return_domain_keys=True)
    m1 = run_mae_mfe_taxonomy(trades, fine_bars, reclaimed_ids, analysis, thresholds)
    m2 = run_edge_ratio(trades, fine_bars, anchor_bars, analysis, thresholds)
    m4 = run_loss_clustering(trades, analysis, thresholds)
    m5 = run_whipsaw_attribution(trades, fine_bars, analysis, thresholds)
    m6 = run_meta_labeling(trades, meta_features, analysis, thresholds)
    m7 = run_regime_and_period_attribution(trades, anchor_bars, derived_table, derived_meta, analysis, report_cfg)

    deadband = float(analysis["loss_deadband"])
    losers = [t for t in trades if t.ret < -deadband]
    version_file = _SCRIPT_DIR.parent / "VERSION"
    if not version_file.is_file():
        raise RuntimeError(f"Missing VERSION file: {version_file}")
    version = version_file.read_text(encoding="utf-8").strip()
    if not version:
        raise RuntimeError(f"Empty VERSION file: {version_file}")

    return {
        "tool": "trade-autopsy",
        "version": version,
        "generated_at_utc": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "project": {
            "name": config["project"]["name"],
            "description": config["project"]["description"],
            "raw_trades": len(raw_trades),
            "excluded_trades": hygiene_out["excluded_trade_count"],
            "total_trades": len(trades),
            "losing_trades": len(losers),
            "net_ret_pct": round(sum(t.ret for t in trades) * 100.0, 2),
            "gross_loss_pct": round(sum(t.ret for t in losers) * 100.0, 2),
            "domains": sorted({t.domain for t in trades}),
        },
        "accounting": {
            "hygiene": hygiene_out,
            "economics": economics_out,
            "reconciliation": recon_out,
        },
        "modules": {
            "module1_mae_mfe_taxonomy": m1,
            "module2_edge_ratio": m2,
            "module3_wick_sweep_audit": m3,
            "module4_loss_clustering": m4,
            "module5_whipsaw_attribution": m5,
            "module6_meta_labeling": m6,
        },
        "regime_and_periods": m7,
        "definitions": build_definitions(config),
        "definition_metadata": build_definition_metadata(config),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="trade-autopsy: quantitative trade loss forensics CLI (backtest & live).")
    parser.add_argument("--config", required=True, help="Path to TOML or JSON config file.")
    parser.add_argument("--json", dest="out_json", help="Path to write strict RFC 8259 JSON report.")
    parser.add_argument("--markdown", dest="out_md", help="Path to write compact Markdown report.")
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
        md_p.write_text(render_markdown(report, lang=args.lang, report_cfg=config["report"]), encoding="utf-8")
    if args.embed_html:
        embed_json_in_html(Path(args.embed_html), report, element_id=args.embed_id)
    if not args.out_json and not args.out_md and not args.embed_html:
        sys.stdout.write(json_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
