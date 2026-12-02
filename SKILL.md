---
name: trade-autopsy
description: Pre-optimization quantitative trade loss forensics and strategy diagnosis. Run a 6-module standard-library diagnostic (MAE/MFE loss taxonomy, Curtis Faith exit-independent Edge Ratio, intrabar wick-sweep stop-run audit, Wald-Wolfowitz loss-clustering & cooldown check, reverse whipsaw double-hit matrix, and Lopez de Prado Purged K-Fold meta-labeling SFI/MDA with multi-domain replication) producing literature-cited JSON and a 1-page Chinese or English Markdown report. Use before modifying strategy rules or parameters to separate structural leaks from irreducible market noise.
---

# Trade Autopsy

Run a 6-module quantitative loss forensics audit on closed trade records before changing any strategy rules or parameters. Uses Python 3.11+ standard library only (`.csv`, `.json`, `.jsonl` native; optional lazy `pyarrow` for `.parquet`), validates config and pre-entry causality fail-closed, and reports all 6 modules independently without a composite score.

Consult [`references/formulas.md`](references/formulas.md) whenever checking mathematical formulas, `bar_open` vs `bar_close` alignment conventions, Purged K-Fold seam removal, or primary literature citations.

## Workflow

1. **Inventory exported strategy artifacts.**
   - Locate closed trade cycles (`trades`), optional fine-grained OHLCV bars (`ohlcv_fine`), optional decision-timeframe bars (`ohlcv_anchor`), and optional strictly causal pre-entry feature table (`features`).
   - Confirm timestamp convention (`bar_open` vs `bar_close`) for OHLCV bars and return unit (`decimal` vs `percent`) for trades before writing config.
   - *Done when*: every available table path, column mapping, return unit, and bar timestamp convention is verified.

2. **Author a strict TOML/JSON config.**
   - Copy [`examples/trade-autopsy.toml`](examples/trade-autopsy.toml) and populate `[project]`, `[inputs.*]`, `[analysis]`, and `[thresholds]`.
   - Omit uncollected optional `[inputs.*]` sections cleanly; dependent modules report `unavailable` instead of fabricating zeros.
   - Include `feature_ts_col` in `[inputs.features]` whenever available so the loader enforces `feature_ts <= entry_ts` fail-closed.
   - *Done when*: config parses with zero unknown keys (`scripts/trade_autopsy.py` fails closed on typos, bad ranges, or lookahead).

3. **Execute the CLI and capture outputs.**
   ```bash
   python3 scripts/trade_autopsy.py \
     --config path/to/trade-autopsy.toml \
     --json out/autopsy.json \
     --markdown out/autopsy.md \
     --lang zh
   ```
   - Pass `--lang en` for English Markdown, or `--embed page.html [--embed-id trade-autopsy-data]` to safely replace an existing JSON `<script>` block.
   - *Done when*: command exits 0 and JSON/Markdown files exist on disk.

4. **Interpret all 6 modules independently and separate actionable leads from traps.**
   - **M1 (MAE/MFE Taxonomy)**: Quantify `instant_adverse`, `micro_profit_reversal`, `wick_sweep_stop`, and `post_tp_friction` loss shares to establish how much loss is irreducible entry noise.
   - **M2 (Entry Edge Ratio)**: Inspect exit-independent `E-Ratio` across horizons; flag rules with `E-Ratio < 1.0` across a majority of horizons without blindly deleting rules that also perform exit/reversal duties.
   - **M3 (Wick-Sweep Audit)**: Weigh `wick_reclaim_rate` and `reclaimed_rebound_to_tp_rate` against `true_breakout_extra_loss_pct`; treat close-confirmed stops as a hypothesis to test statefully, never a guaranteed win.
   - **M4 (Loss Clustering & Cooldown Trap)**: Check Wald-Wolfowitz `z_stat`/`p_value` and conditional post-streak expectancy; when `cooldown_likely_harmful` is true, reject naive loss-streak pauses.
   - **M5 (Whipsaw Double-Hit Matrix)**: Identify pre-TP reverse exits and top toxic `(old_rule -> new_rule)` pairs.
   - **M6 (Purged CV Meta-Labeling & Replication)**: Check `purged_cv_oof_auc`, walk-forward `action_diagnosis` (`prefer_confidence_sizing_over_binary_block` vs `filter_or_downsize_candidate` vs `near_noise_ceiling`), and `replicated_features` that hold the same sign across domains/eras.
   - *Done when*: every finding is categorized as either irreducible noise, an anti-pattern to avoid, or a testable hypothesis queued for stateful backtesting and post-optimization `overfit-guard` verification.

## Input Schemas

| Config section | Required / optional columns | Formats |
| --- | --- | --- |
| `[inputs.trades]` (required) | Required: `trade_id, entry_ts, exit_ts, side, entry_price, return`; Optional: `rule, exit_reason, tp_reached, stop_price, exit_price, mae, mfe, domain` | `.csv`, `.json`, `.jsonl`, `.parquet`* |
| `[inputs.ohlcv_fine]` (optional) | `ts, open, high, low, close` (+ optional `domain`, `ts_convention`, `bar_seconds`) | `.csv`, `.json`, `.jsonl`, `.parquet`* |
| `[inputs.ohlcv_anchor]` (optional) | `ts, open, high, low, close` (+ optional `domain`, `ts_convention`, `bar_seconds`) | `.csv`, `.json`, `.jsonl`, `.parquet`* |
| `[inputs.features]` (optional) | `trade_id` + numeric feature columns (+ optional `feature_ts` for fail-closed causality check, `domain`, `feature_groups`) | `.csv`, `.json`, `.jsonl`, `.parquet`* |

`*` Parquet requires optional `pyarrow`; CSV/JSON/JSONL run on pure Python 3.11+ standard library.

## Scope Boundaries

- **Pre-optimization diagnosis only**: diagnoses where losses come from and surfaces hypotheses; it never runs a stateful strategy simulator or replaces post-optimization anti-overfitting checks (pair with `overfit-guard` after testing any hypothesis).
- **Reports independent modules, never a composite score**: every module emits `definitions` + `definition_metadata` (primary literature URL and limitations) so human reviewers weigh trade-offs explicitly.
