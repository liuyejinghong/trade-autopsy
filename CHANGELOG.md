# Changelog

## 0.1.0 - 2026-12-02

First public release.

- Pure Python 3.11+ standard-library core (native `.csv`, `.json`, `.jsonl`; optional lazy `pyarrow.parquet` loader).
- Fail-closed TOML/JSON configuration validation rejecting unknown keys, invalid types, out-of-range parameters, and feature lookahead (`feature_ts > entry_ts`).
- Six independent quantitative loss-forensics diagnostic modules (no composite score):
  - M1: John Sweeney (1985) intrabar MAE/MFE 4-way loss taxonomy (`post_tp_friction`, `wick_sweep_stop`, `instant_adverse`, `micro_profit_reversal`) + post-exit counterfactual rebound.
  - M2: Curtis Faith (2007) exit-independent Entry Edge Ratio (raw and ATR-normalized E-Ratio across multiple horizons, overall and per rule).
  - M3: Intrabar wick-sweep / stop-run audit honoring explicit `bar_open` vs `bar_close` anchor-bar timestamp conventions, reclaim rebound rate, true-breakout extra cost, and fixed-buffer recovery sweep.
  - M4: Wald & Wolfowitz (1940) exact loss-clustering runs test, lag-1 autocorrelation, and conditional post-streak / rolling-window expectancy (cooldown trap detector).
  - M5: Post-trade reverse / whipsaw "double-hit" attribution matrix with toxic rule-pair ranking and counterfactual original-direction surge check.
  - M6: Lopez de Prado (2018) Purged & Embargoed K-Fold meta-labeling (pure-stdlib L2 regularized logistic regression with fold-internal standardization), walk-forward OOS quintile sizing vs blocking diagnosis, SFI, Purged OOS permutation MDA, and multi-domain / multi-era same-sign feature replication.
- Outputs strict RFC 8259 JSON (with `definitions` and literature-cited `definition_metadata`), a 1-page Chinese or English Markdown report (`--lang zh|en`), and safe `--embed` HTML JSON replacement.
