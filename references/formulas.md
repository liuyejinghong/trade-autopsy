# Exact Formulas, Implementation Guards & Primary Literature Reference

All modules in `trade-autopsy` operate on closed trade cycles and optional OHLCV / reference / pre-entry feature tables, returning independent diagnostics without collapsing into a composite score.

---

## M0. Data Hygiene, Trade Economics & Reference Reconciliation (Perold, 1988)

### M0a. Hygiene Filter (Accounting Preservation)
Given raw closed trades $\mathcal{T}_{\text{raw}}$ and ordered deterministic rules `hygiene.exclude_if` over built-in fields or `[inputs.trades.metadata_cols]`, each trade matches at most the first triggered rule (`excluded_by_reason` counts are mutually exclusive). Excluded trades are kept out of strategy diagnostics (M1–M7) while preserving full raw vs included vs excluded trade counts and PnL sums:

$$|\mathcal{T}_{\text{raw}}| = |\mathcal{T}_{\text{inc}}| + |\mathcal{T}_{\text{excl}}|, \qquad \sum_{i \in \mathcal{T}_{\text{raw}}} P_i = \sum_{i \in \mathcal{T}_{\text{inc}}} P_i + \sum_{i \in \mathcal{T}_{\text{excl}}} P_i$$

### M0b. Trade Economics & Outcome Taxonomy
Each included trade with net decimal return $r_i$ is partitioned using `loss_deadband` ($\delta$) and `breakeven_win_cap_pct` ($\beta$, default $0.25\%$):
- **`substantive_win`**: $r_i > \beta$
- **`breakeven_micro_win`**: $\delta < r_i \le \beta$
- **`flat`**: $-\delta \le r_i \le \delta$
- **`loss`**: $r_i < -\delta$

When optional notional $N_i$ and net currency PnL $P_i$ are supplied for all trades, equal-weighted and notional-weighted per-trade returns are separated explicitly:

$$\bar{r}_{\text{EW}} = \frac{1}{n}\sum_{i=1}^n r_i, \qquad \bar{r}_{\text{NW}} = \frac{\sum_{i=1}^n P_i}{\sum_{i=1}^n N_i}, \qquad \text{Sizing Drag (bps)} = 10^4 (\bar{r}_{\text{NW}} - \bar{r}_{\text{EW}})$$

Missing gross/fee/funding/notional fields are never inferred backward from net returns; corresponding sub-metrics report `null` / `unavailable`.

### M0c. 1-to-1 Reference Reconciliation (Implementation Shortfall)
Live included trades $\mathcal{L}$ and reference backtest trades $\mathcal{R}$ are matched 1-to-1 by deterministic greedy minimum-standardized-cost matching across same-domain, same-side pairs within `entry_window_seconds` (plus optional `exit_window_seconds` and `price_tolerance_pct`). Ambiguous multi-candidate overlaps are counted in `ambiguous_candidates` and fail closed when `ambiguous_match = "fail"`. Conservation identities hold strictly:

$$|\mathcal{L}| = |\mathcal{M}| + |\mathcal{L}_{\text{only}}|, \qquad |\mathcal{R}| = |\mathcal{M}| + |\mathcal{R}_{\text{only}}|$$

$$\text{Matched Execution Gap} = \sum_{(l,r)\in\mathcal{M}} (r_l - r_r)$$

`missed_reference_only_opportunity` ($\mathcal{R}_{\text{only}}$) is opportunity cost and is **never** added to realized live PnL. Unless `reconciliation.version_divergence_labeled = true`, $\mathcal{L}_{\text{only}}$ is labeled `live_only_unmatched`.

**Primary Reference**: Perold, A. F. (1988), *The Implementation Shortfall: Paper versus Reality*, Journal of Portfolio Management, 14(3), 4–9. https://doi.org/10.3905/jpm.1988.409150

---

## M1. Intrabar MAE / MFE Loss Taxonomy (John Sweeney, 1985 / 1996)

For trade $i$ with entry price $P_0$, side $s_i \in \{+1, -1\}$, and intrabar price extrema $(H_i, L_i)$ over $[t_{\text{entry}, i}, t_{\text{exit}, i}]$ (with strict non-leaking `bar_open` and `bar_close` boundary indexing):

$$\text{MFE}_i = \max\!\left(0,\; s_i \frac{(H_i \text{ if } s_i=+1 \text{ else } L_i) - P_0}{P_0}\right), \qquad \text{MAE}_i = \min\!\left(0,\; s_i \frac{(L_i \text{ if } s_i=+1 \text{ else } H_i) - P_0}{P_0}\right)$$

Every losing trade ($r_i < -\delta$) is assigned to one mutually exclusive bucket (priority order): `post_tp_friction`, `wick_sweep_stop`, `instant_adverse` ($\text{MFE}_i < \theta_{\text{inst}}$), or `micro_profit_reversal`.

**Primary Reference**: Sweeney, J. (1985), *Maximum Adverse Excursion*, Technical Analysis of Stocks & Commodities; Sweeney, J. (1996), *Campaign Trading*, Wiley; Sweeney, J. (1997), *Maximum Adverse Excursion*, Wiley.

---

## M2. Exit-Independent Entry Edge Ratio (Curtis Faith, 2007)

Ignoring actual exits, for each horizon $H \in \mathcal{H}$:

$$\text{E-Ratio}_{\text{raw}}(H) = \frac{\frac{1}{N}\sum_{i=1}^{N}\text{MFE}_{i,H}}{\frac{1}{N}\sum_{i=1}^{N}|\text{MAE}_{i,H}|}, \qquad \text{E-Ratio}_{\text{ATR}}(H) = \frac{\frac{1}{N}\sum_{i=1}^{N}(\text{MFE}_{i,H} / \text{atr\_pct}_i)}{\frac{1}{N}\sum_{i=1}^{N}(|\text{MAE}_{i,H}| / \text{atr\_pct}_i)}$$

where $\text{atr\_pct}_i = \text{ATR}_{14,i} / P_{0,i}$ is looked up strictly from the last anchor bar closed at or before $t_{\text{entry},i}$:
- `bar_open`: $\max\{b : t_b + \Delta t \le t_{\text{entry},i}\}$
- `bar_close`: $\max\{b : t_b \le t_{\text{entry},i}\}$

**Primary Reference**: Faith, C. (2007), *Way of the Turtle*, McGraw-Hill, Ch. 11.

---

## M3. Intrabar Wick-Sweep & Multi-Horizon Post-Exit Audit

- **Enclosing Anchor Bar Guard**: `bar_open` maps $t_{\text{exit}}$ to $t_b \le t_{\text{exit}} < t_b + \Delta t$; `bar_close` maps $t_{\text{exit}}$ to $t_b - \Delta t < t_{\text{exit}} \le t_b$.
- **Candidate Accounting**: Matches losing trades via `anchor_stop_reasons` or valid `stop_price` fallback, reporting `candidate_stop_losses`, `audited_stop_losses`, `unaligned_stop_losses`, and aligned `audited_gross_loss_pct` separately so numerator and denominator never diverge.
- **Multi-Horizon Post-Exit Trajectory**: Across **all** losing trades and configurable horizons (default `1h / 4h / 12h`), computes direction-normalized best favorable move relative to both `entry_price` and `exit_price` (`long`: $(H/P_{\text{ref}})-1$; `short`: $1-(L/P_{\text{ref}})$), reporting `rebound_above_entry_rate`, `rebound_to_tp1_rate`, `continued_adverse_rate`, and bar coverage.

---

## M4. Loss-Clustering Runs Test & Conditional Expectancy (Wald & Wolfowitz, 1940)

Given chronological binary loss indicators $X_i = \mathbb{I}(r_i < -\delta)$ within a domain:

$$\mu_R = 1 + \frac{2 n_1 n_0}{n}, \qquad \sigma_R^2 = \frac{2 n_1 n_0 (2 n_1 n_0 - n)}{n^2 (n - 1)}, \qquad z = \frac{\text{sign}(R - \mu_R)\max(0, |R - \mu_R| - 0.5)}{\sigma_R}$$

**Multi-Domain Guard**: Independent assets/domains are evaluated per domain by default (`scope = "per_domain_only"`) and never concatenated into a synthetic sequence unless `analysis.m4_pool_domains = true` (which sorts chronologically by `entry_ts`).

**Primary Reference**: Wald, A. & Wolfowitz, J. (1940), *Annals of Mathematical Statistics*, 11(2), 147–162. https://doi.org/10.1214/aoms/1177731909

---

## M5. Post-Trade Reverse / Whipsaw "Double-Hit" Attribution Matrix

Pairs every losing trade $i$ matching `reverse_exit_reasons` with the next chronological trade $i+1$ in the same domain when $0 \le t_{\text{entry},i+1} - t_{\text{exit},i} \le \Delta_{\max}$ and $s_{i+1} = -s_i$, measuring `double_hit_rate` and combined damage by `(rule_i -> rule_{i+1})`.

---

## M6. Causality-Gated Purged CV Meta-Labeling Lead Generator (López de Prado, 2018; Hanley & McNeil, 1982)

1. **Causality Gate**: Requires `feature_ts_col` (`feature_ts <= entry_ts` fail-closed) or derived causal bars; otherwise emits `status = "unverified_causality"` unless `allow_unverified_causality = true`. Joins on `(domain, trade_id)` and reports missing/orphan/mismatch counts.
2. **Sample-Size Gate**: Checks `meta_min_samples`, `meta_min_class_count`, and per-slice `meta_min_slice_samples`; emits `status = "insufficient_sample"` when unmet.
3. **Purged & Embargoed K-Fold + Hanley-McNeil 95% CI**: Fits damped Newton-Raphson L2 logistic regression once per fold (reused for OOS permutation MDA) with train-only median imputation and Z-scoring. Approximate AUC variance follows Hanley & McNeil (1982):
   $$\text{SE}(A) = \sqrt{\frac{A(1-A) + (n_+ - 1)(Q_1 - A^2) + (n_- - 1)(Q_2 - A^2)}{n_+ n_-}}, \quad Q_1 = \frac{A}{2-A}, \quad Q_2 = \frac{2A^2}{1+A}$$
4. **Role Limitation**: M6 is strictly a **diagnostic lead generator** (`diagnostic_signal` vs `near_noise`), not a strategy approval or rejection proof.

**Primary References**:
- López de Prado, M. (2018), *Advances in Financial Machine Learning*, Wiley, Ch. 3, 7, 8.
- Hanley, J. A. & McNeil, B. J. (1982), *The Meaning and Use of the Area under a Receiver Operating Characteristic (ROC) Curve*, Radiology, 143(1), 29–36.

---

## M7. Worst-Period Aggregation, Market Context & Causal `standard_v1` Features (Kaufman, 1995)

Aggregates trades by UTC `month`, `week`, or `quarter` and ranks worst periods alongside anchor-bar period return, range, median bar range, and **Kaufman Efficiency Ratio**:

$$\text{ER} = \frac{|C_{\text{end}} - O_{\text{start}}|}{|C_0 - O_{\text{start}}| + \sum_{k \ge 1} |C_k - C_{k-1}|} \in [0, 1]$$

When `analysis.derived_features.enabled = true`, computes 6 strictly causal (`asof = "closed_at_or_before" | "strictly_before"`) features from `inputs.ohlcv_anchor` without zero-imputation when history is insufficient:
- `atr_pct`: $\text{SMA}_{14}(\text{TR}) / C_b$
- `dist_ma20_atr`: $(C_b - \text{SMA}_{20}(C)) / \text{ATR}_{14}$
- `boll_width_pct`: $4 \cdot \sigma_{20}(C) / \text{SMA}_{20}(C)$
- `kaufman_er`: 20-bar trailing Kaufman ER
- `ret_24h`: $(C_b / C_{b - k_{24\text{h}}}) - 1$, where $k_{24\text{h}} = \max(1, \text{round}(86400 / \Delta t))$
- `trend_alignment`: $s_i \cdot \tau_b \in \{-1, 0, +1\}$, where $\tau_b = +1$ if $C_b > \text{SMA}_{20} > \text{SMA}_{50}$, $-1$ if $C_b < \text{SMA}_{20} < \text{SMA}_{50}$, else $0$.

**Primary Reference**: Kaufman, P. J. (1995 / 2020), *Trading Systems and Methods*, 6th Ed., Wiley.
