# Exact Formulas, Implementation Guards & Primary Literature Reference

All six modules in `trade-autopsy` operate on closed trade records and optional OHLCV / pre-entry feature tables, returning independent diagnostics without collapsing into a composite score.

---

## M1. Intrabar MAE / MFE Loss Taxonomy (John Sweeney, 1985 / 1996)

For trade $i$ with entry price $P_0$, side $s_i \in \{+1, -1\}$, and intrabar price extrema $(H_i, L_i)$ over $[t_{\text{entry}, i}, t_{\text{exit}, i}]$:

$$\text{MFE}_i = \max\!\left(0,\; s_i \frac{(H_i \text{ if } s_i=+1 \text{ else } L_i) - P_0}{P_0}\right), \qquad \text{MAE}_i = \min\!\left(0,\; s_i \frac{(L_i \text{ if } s_i=+1 \text{ else } H_i) - P_0}{P_0}\right)$$

Every losing trade ($r_i < -\delta_{\text{deadband}}$) is assigned to exactly one mutually exclusive root-cause bucket (evaluated in priority order):

1. **`post_tp_friction`**: `tp_reached == True` (or `tp_reached` absent, $\text{MFE}_i \ge \theta_{\text{tp1}}$, and $|r_i| \le \theta_{\text{fric}}$).
2. **`wick_sweep_stop`**: exited by an anchor stop and confirmed by M3 to have closed back on the safe side of the stop level on the enclosing anchor bar.
3. **`instant_adverse`**: $\text{MFE}_i < \theta_{\text{inst}}$ (default $0.5\%$) — price never moved meaningfully in favor.
4. **`micro_profit_reversal`**: $\text{MFE}_i \ge \theta_{\text{inst}}$ — reached meaningful profit but reversed into loss before locking gains.

**Primary Reference**: Sweeney, J. (1985), *Maximum Adverse Excursion*, Technical Analysis of Stocks & Commodities; Sweeney, J. (1996), *Campaign Trading: Tactics and Strategies to Exploit the Markets*, Wiley.

---

## M2. Exit-Independent Entry Edge Ratio (Curtis Faith, 2007)

Completely ignoring actual exits, for each horizon $H \in \mathcal{H}$ (default $\{3, 6, 12, 24, 48, 72\}$ hours), let $\text{MFE}_{i,H} \ge 0$ and $|\text{MAE}_{i,H}| \ge 0$ be the maximum favorable and adverse price moves over $[t_{\text{entry},i}, t_{\text{entry},i} + H]$:

$$\text{E-Ratio}_{\text{raw}}(H) = \frac{\frac{1}{N}\sum_{i=1}^{N}\text{MFE}_{i,H}}{\frac{1}{N}\sum_{i=1}^{N}|\text{MAE}_{i,H}|}$$

When anchor OHLCV bars are supplied, `trade-autopsy` also computes the volatility-normalized **Faith E-Ratio** using strictly causal $\text{ATR}_{14}$ from the last anchor bar closed at or before $t_{\text{entry},i}$ ($\text{atr\_pct}_i = \text{ATR}_{14,i} / P_{0,i}$):

$$\text{E-Ratio}_{\text{ATR}}(H) = \frac{\frac{1}{N}\sum_{i=1}^{N}(\text{MFE}_{i,H} / \text{atr\_pct}_i)}{\frac{1}{N}\sum_{i=1}^{N}(|\text{MAE}_{i,H}| / \text{atr\_pct}_i)}$$

$\text{E-Ratio} > 1.0$ indicates positive native entry edge; $\text{E-Ratio} < 1.0$ across a majority of horizons flags an adverse entry timing rule.

**Primary Reference**: Faith, C. (2007), *Way of the Turtle*, McGraw-Hill, Ch. 11 ("Measuring Entry Edge").

---

## M3. Intrabar Wick-Sweep / Stop-Run Audit

**Implementation Guard (`ts_convention`)**:
- `ts_convention = "bar_open"`: anchor bar $b$ covers $[t_b, t_b + \Delta t)$. Exit timestamp $t_{\text{exit}}$ maps to the unique bar with $t_b \le t_{\text{exit}} < t_b + \Delta t$.
- `ts_convention = "bar_close"`: anchor bar $b$ covers $(t_b - \Delta t, t_b]$. Exit timestamp $t_{\text{exit}}$ maps to the unique bar with $t_b - \Delta t < t_{\text{exit}} \le t_b$.

For each anchor-stop losing trade with stop price $S_i$, the enclosing anchor bar with close $C_b$ is classified as **reclaimed** if $s_i (C_b - S_i) > 0$. On non-reclaimed (true-breakout) stops, the extra cost of waiting for the anchor bar close is:

$$\Delta_{\text{close}} = \frac{1}{N_{\text{tb}}}\sum_{i \in \text{tb}} \left(s_i \frac{C_{b(i)} - P_{0,i}}{P_{0,i}} - r_i\right)$$

**Caveat**: A high wick-reclaim rate alone never proves close-confirmed stops improve net PnL; waiting for bar close increases true-breakout losses, hard-stop tail hits, and position-slot occupancy, and must be tested in a full stateful backtester.

---

## M4. Loss-Clustering Runs Test & Conditional Streak Expectancy (Wald & Wolfowitz, 1940)

Given chronological binary loss indicators $X_i = \mathbb{I}(r_i < -\delta_{\text{deadband}})$ with $n_1 = \sum X_i$ losses and $n_0 = n - n_1$ non-losses ($n = n_1 + n_0$), let $R = 1 + \sum_{i=2}^{n}\mathbb{I}(X_i \ne X_{i-1})$ be the observed number of runs:

$$\mu_R = 1 + \frac{2 n_1 n_0}{n}, \qquad \sigma_R^2 = \frac{2 n_1 n_0 (2 n_1 n_0 - n)}{n^2 (n - 1)}$$

With continuity correction toward $\mu_R$:

$$z = \frac{\text{sign}(R - \mu_R)\max(0, |R - \mu_R| - 0.5)}{\sigma_R}, \qquad p = 2\bigl(1 - \Phi(|z|)\bigr)$$

- $z < 0$ with $p < \alpha$ indicates **fewer runs than random** (loss clustering / regime stickiness).
- $z \ge 0$ or $p \ge \alpha$ paired with **higher conditional mean return after 2–3+ consecutive losses** flags `cooldown_likely_harmful = True` (pausing after a losing streak skips mean-reverting/breakout rebound trades).

**Primary Reference**: Wald, A. & Wolfowitz, J. (1940), *On a Test Whether Two Samples Are From the Same Population*, Annals of Mathematical Statistics, 11(2), 147–162. https://doi.org/10.1214/aoms/1177731909

---

## M5. Post-Trade Reverse / Whipsaw "Double-Hit" Attribution Matrix

Every losing trade $i$ whose `exit_reason` matches `reverse_exit_reasons` is paired with the next chronological trade $i+1$ in the same domain whenever $0 \le t_{\text{entry},i+1} - t_{\text{exit},i} \le \Delta_{\max}$ and $s_{i+1} = -s_i$:

$$\text{Double-Hit Rate} = \frac{\#\{i \text{ paired} : r_i < -\delta \;\land\; r_{i+1} < -\delta\}}{\#\{i \text{ paired}\}}$$

Combined double-hit damage aggregates $r_i + r_{i+1}$ by `(rule_i -> rule_{i+1})` pair to surface the most destructive whipsaw interactions.

---

## M6. Zero-Leakage Purged CV Meta-Labeling, SFI, MDA & Multi-Domain Replication (López de Prado, 2018)

1. **Strict Pre-Entry Causality Guard**: If `feature_ts_col` is present, loading fails closed whenever $\text{feature\_ts}_i > t_{\text{entry},i}$.
2. **Purged & Embargoed K-Fold (Ch. 7)**: For test fold $\mathcal{T}_k$ spanning $[t_{\min}, t_{\max}]$, any training trade $j$ whose holding interval $[t_{\text{entry},j}, t_{\text{exit},j}]$ intersects $[t_{\min}, t_{\max}]$ is purged, plus an embargo of $\lceil N \cdot \text{embargo\_pct} \rceil$ trades immediately following $\mathcal{T}_k$.
3. **Fold-Internal Standardization & L2 Logistic Regression**: Missing feature values are imputed using the **training fold median only**; features are Z-scored using training fold mean/std (clipped to $[-8, 8]$) and fitted by damped Newton-Raphson (IRLS) minimizing $\sum_i \log(1 + e^{-y_i' w^\top x_i}) + \frac{\lambda}{2}\sum_{j \ge 1} w_j^2$.
4. **Exact Tie-Aware ROC-AUC (Mann-Whitney U)**:
   $$\text{AUC} = \frac{\sum_{i : y_i = 1} \bar{R}_i - \frac{n_+(n_+ + 1)}{2}}{n_+ n_-}$$
   where $\bar{R}_i$ are 1-based average ranks handling exact ties.
5. **Meta-Labeling Action Diagnosis (Ch. 3)**: On chronological walk-forward OOS predictions, if OOS $\text{AUC} \ge \theta_{\text{auc}}$ yet the bottom-20% predicted quintile still has positive additive return ($\sum_{i \in Q_{20}} r_i > 0$), binary blocking discards positive expectancy; `trade-autopsy` flags `prefer_confidence_sizing_over_binary_block`.
6. **SFI, Purged OOS MDA & Same-Sign Replication (Ch. 8)**: Reports single-feature AUC, top-vs-bottom 20% return spread, out-of-fold permutation AUC drop (MDA), and whether each feature preserves the same AUC sign ($>0.5$ or $<0.5$, outside $\pm 0.015$ deadband) across all domains or discovery/holdout slices.

**Primary Reference**: López de Prado, M. (2018), *Advances in Financial Machine Learning*, Wiley, Ch. 3 (Meta-Labeling), Ch. 7 (Cross-Validation in Finance), Ch. 8 (Feature Importance).
