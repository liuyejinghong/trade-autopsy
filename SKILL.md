---
name: trade-autopsy
description: Quantitative trade loss forensics for BOTH backtest diagnosis and live-trading postmortems. Runs pure-stdlib Python diagnostics across live hygiene filtering, gross/fee/funding & notional-weighted economics, live-vs-reference Implementation Shortfall reconciliation (M0), MAE/MFE loss taxonomy (M1), Curtis Faith Edge Ratio (M2), wick-sweep & multi-horizon post-exit audit (M3), per-domain Wald-Wolfowitz loss clustering (M4), whipsaw double-hit matrix (M5), causality-gated Purged K-Fold meta-labeling leads with Hanley-McNeil CIs (M6), and worst-period / causal regime slices (M7). Use before changing strategy rules or parameters, or whenever auditing live losing months, execution drift, or friction bleed.
---

# Trade Autopsy

Diagnose where closed trades lose money before modifying strategy rules, sizing, or execution. Works identically for **backtest ledgers** and **live-trading ledgers** using Python 3.11+ standard library only (`.csv`, `.json`, `.jsonl` native; lazy `pyarrow` for `.parquet`), with fail-closed config/causality checks and independent modules (no composite score).

Read [`references/formulas.md`](references/formulas.md) when checking exact equations, `bar_open` vs `bar_close` zero-lookahead guards, reconciliation conservation laws, or primary literature citations.

## Choose Your Mode

- **Backtest diagnosis**: Start from [`examples/trade-autopsy.toml`](examples/trade-autopsy.toml). Supply `trades` + optional `ohlcv_fine`, `ohlcv_anchor`, and timestamped `features`.
- **Live-trading postmortem**: Start from [`examples/live-autopsy.toml`](examples/live-autopsy.toml). Add `[inputs.trades]` economics/metadata columns (`pnl_amount_col`, `fee_col`, `funding_col`, `notional_col`, `metadata_cols`), `[hygiene].exclude_if` to isolate manual/bug/probe trades with full PnL audit trail, optional `[inputs.reference_trades]` + `[reconciliation]` to separate matched execution shortfall from unmatched/diverged live trades and missed opportunity cost, `[analysis.derived_features]` (`enabled = true`) for strictly causal regime slices, and `[report]` (`top_periods_n`, `top_losers_n`, `include_regime_slices`).

## Workflow

1. **Inventory and verify data conventions before writing config.**
   - Confirm return unit (`decimal` vs `percent`), fee/funding unit and sign (`cost_positive` vs `signed`), OHLCV timestamp convention (`bar_open` vs `bar_close`), and whether partial live fills have already been aggregated to closed trade cycles.
   - Never fabricate missing gross/fee/funding/notional columns; omit uncollected columns so dependent sub-reports report `unavailable`.
   - *Done when*: every path, column mapping, sign convention, and bar timestamp convention is verified.

2. **Author a fail-closed TOML/JSON config.**
   - Validate hygiene exclusions strictly against objective pre-existing metadata (manual ops, known bugs, tiny probes) — never exclude normal losing strategy trades retroactively.
   - Include `feature_ts_col` in `[inputs.features]` so `feature_ts <= entry_ts` is enforced fail-closed. Without `feature_ts_col`, M6 refuses to run (`unverified_causality`) unless `allow_unverified_causality = true` is explicitly declared for static pre-entry tables.
   - Relative input data paths inside `[inputs.*]` resolve against the config file's parent directory, whereas CLI output flags (`--json`, `--markdown`, `--embed`) resolve against the current working directory.
   - *Done when*: config has zero unknown keys or type errors.

3. **Run the CLI.**
   ```bash
   python3 <skill-dir>/scripts/trade_autopsy.py \
     --config path/to/config.toml \
     --json out/autopsy.json \
     --markdown out/autopsy.md \
     --lang zh
   ```
   - `<skill-dir>` is the directory containing this `SKILL.md` (e.g. `~/.gemini/config/skills/trade-autopsy` or `~/.claude/skills/trade-autopsy`); when invoked from another strategy workspace, always run `<skill-dir>/scripts/trade_autopsy.py` rather than assuming `scripts/trade_autopsy.py` exists in the current working directory.
   - Use `--lang en` for English Markdown, or `--embed page.html [--embed-id trade-autopsy-data]` to safely update an existing JSON `<script>` block.
   - *Done when*: command exits 0 and emits strict RFC 8259 JSON (`NaN`/`Infinity` forbidden) plus Markdown.

4. **Interpret modules independently without collapsing into a single verdict.**
   - **M0 (Hygiene / Economics / Reconciliation)**: Read raw vs excluded PnL, headline vs **substantive win rate** (separating breakeven micro-wins), friction-flipped trades, equal-weight 1x vs notional-weighted sizing drag, and `matched_execution_gap` vs `live_only_unmatched`. Never add `missed_reference_only_opportunity` to realized live PnL.
   - **M1–M3 (Price Path)**: Separate irreducible `instant_adverse` noise from `post_tp_friction` and `wick_sweep_stop`; weigh M2 `E-Ratio` against exit/reversal roles; weigh M3 reclaim rates and multi-horizon post-exit rebounds (`1h/4h/12h`) against true-breakout close extra loss.
   - **M4–M5 (Sequence)**: Inspect per-domain Wald-Wolfowitz runs (multi-domain runs are never concatenated by default); reject loss-streak pauses when `cooldown_likely_harmful` is true; inspect M5 toxic reverse pairs.
   - **M6 (Meta-Labeling Leads)**: Treat M6 strictly as a **research lead generator**, never a final rule verdict. Respect `unverified_causality`, `insufficient_sample`, and 95% Hanley-McNeil confidence intervals; `near_noise` does not prove absence of nonlinear edge.
   - **M7 (Worst Periods & Regimes)**: Combine worst-period PnL with market return/range/Kaufman ER, trend alignment, and volatility buckets; verify any single-month clue across multi-year and cross-asset data before touching parameters.
   - *Done when*: every finding is classified as (a) ops/version/friction fix, (b) irreducible style tax, (c) trap to avoid, or (d) falsifiable hypothesis queued for stateful backtesting + `overfit-guard`.

## Input & Config Sections

| Section | Purpose & Key Options |
| --- | --- |
| `[inputs.trades]` (required) | Closed trade cycles (`trade_id, entry_ts, exit_ts, side, entry_price, return` + optional `rule, exit_reason, tp_reached, stop_price, exit_price, mae, mfe, domain, gross_return_col, fee_col, funding_col, pnl_amount_col, gross_amount_col, notional_col, leverage_col, fee_unit/sign, funding_unit/sign, metadata_cols`) |
| `[inputs.reference_trades]` | Optional reference backtest ledger using the same schema for 1-to-1 reconciliation |
| `[inputs.ohlcv_fine]` / `[inputs.ohlcv_anchor]` | Optional fine and decision-timeframe bars (`ts_convention = "bar_open" \| "bar_close"`) |
| `[inputs.features]` | Optional pre-entry features (`(domain, trade_id)` join, `feature_ts_col` fail-closed guard, `allow_unverified_causality`) |
| `[hygiene]` | Optional deterministic `exclude_if` filters (`eq, neq, in, not_in, exists, missing`) with full excluded-PnL accounting |
| `[reconciliation]` | Optional matching tolerances (`entry_window_seconds`, `exit_window_seconds`, `price_tolerance_pct`, `ambiguous_match = "best_cost" \| "fail"`) |
| `[analysis]` / `[analysis.derived_features]` | Thresholds, `breakeven_win_cap_pct`, `post_exit_horizons_hours`, `m4_pool_domains`, M6 sample/label guards, and opt-in causal `standard_v1` derived features |
| `[report]` | `period = "month" \| "week" \| "quarter"`, `top_periods_n`, `top_losers_n`, `include_regime_slices` |

## Scope Boundaries

- **Diagnosis only**: never modifies strategy code, never runs a stateful simulator, and never replaces `overfit-guard`.
- **Zero silent fabrication**: missing economic columns, unverified feature timestamps, or small M6 samples surface explicit statuses (`unavailable`, `unverified_causality`, `insufficient_sample`) rather than synthetic zeros.
