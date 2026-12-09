"""Pure-Python 3.11+ statistical primitives: tie-aware ROC-AUC, Hanley-McNeil CI, Wald-Wolfowitz, Purged K-Fold, L2 Logistic."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


def norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def quantile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = max(0.0, min(1.0, q)) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    frac = pos - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _average_ranks(values: Sequence[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        v = values[order[i]]
        while j + 1 < n and values[order[j + 1]] == v:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0  # 1-based average rank
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def roc_auc_exact(y_true: Sequence[int], scores: Sequence[float]) -> float | None:
    """Exact tie-aware ROC-AUC via Mann-Whitney U statistic."""
    if len(y_true) != len(scores) or len(y_true) < 2:
        return None
    n_pos = sum(1 for y in y_true if y == 1)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _average_ranks(scores)
    sum_pos_ranks = sum(r for r, y in zip(ranks, y_true) if y == 1)
    u_stat = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return u_stat / (n_pos * n_neg)


def auc_ci_hanley_mcneil(
    auc: float | None,
    n_pos: int,
    n_neg: int,
    z_crit: float = 1.959964,
) -> tuple[float, float] | None:
    """Hanley & McNeil (1982) closed-form approximate confidence interval for ROC-AUC."""
    if auc is None or n_pos < 2 or n_neg < 2:
        return None
    a = max(0.0, min(1.0, float(auc)))
    q1 = a / (2.0 - a) if (2.0 - a) > 1e-12 else 0.5
    q2 = (2.0 * a * a) / (1.0 + a)
    var = (a * (1.0 - a) + (n_pos - 1) * (q1 - a * a) + (n_neg - 1) * (q2 - a * a)) / (n_pos * n_neg)
    se = math.sqrt(max(0.0, var))
    lo = max(0.0, a - z_crit * se)
    hi = min(1.0, a + z_crit * se)
    return round(lo, 4), round(hi, 4)


def spearman_corr(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    n = len(xs)
    if n != len(ys) or n < 3:
        return None
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx <= 1e-12 or dy <= 1e-12:
        return None
    return max(-1.0, min(1.0, num / (dx * dy)))


def lag1_autocorr(series: Sequence[float]) -> float | None:
    n = len(series)
    if n < 4:
        return None
    mu = sum(series) / n
    var = sum((x - mu) ** 2 for x in series)
    if var <= 1e-15:
        return None
    cov = sum((series[i] - mu) * (series[i - 1] - mu) for i in range(1, n))
    return max(-1.0, min(1.0, cov / var))


def wald_wolfowitz_runs_test(binary_seq: Sequence[int]) -> dict[str, float | int | None]:
    """Exact Wald-Wolfowitz (1940) runs test for randomness of a binary sequence."""
    n = len(binary_seq)
    n1 = sum(1 for b in binary_seq if b == 1)
    n0 = n - n1
    if n < 4 or n1 == 0 or n0 == 0:
        return {
            "n": n,
            "n_losses": n1,
            "n_non_losses": n0,
            "observed_runs": None,
            "expected_runs": None,
            "z_stat": None,
            "p_value": None,
            "lag1_autocorr": lag1_autocorr([float(b) for b in binary_seq]),
        }
    runs = 1 + sum(1 for i in range(1, n) if binary_seq[i] != binary_seq[i - 1])
    mu_r = 1.0 + (2.0 * n1 * n0) / n
    var_r = (2.0 * n1 * n0 * (2.0 * n1 * n0 - n)) / (n * n * (n - 1))
    if var_r <= 1e-15:
        z_stat = 0.0
        p_val = 1.0
    else:
        std_r = math.sqrt(var_r)
        diff = runs - mu_r
        if abs(diff) <= 0.5:
            z_stat = 0.0
        else:
            z_stat = (diff - 0.5 if diff > 0 else diff + 0.5) / std_r
        p_val = 2.0 * (1.0 - norm_cdf(abs(z_stat)))
    return {
        "n": n,
        "n_losses": n1,
        "n_non_losses": n0,
        "observed_runs": runs,
        "expected_runs": round(mu_r, 3),
        "z_stat": round(z_stat, 4),
        "p_value": round(max(0.0, min(1.0, p_val)), 6),
        "lag1_autocorr": (
            round(ac, 4) if (ac := lag1_autocorr([float(b) for b in binary_seq])) is not None else None
        ),
    }


def purged_kfold_splits(
    entry_ts: Sequence[float],
    exit_ts: Sequence[float],
    n_splits: int = 5,
    embargo_pct: float = 0.01,
) -> list[tuple[list[int], list[int]]]:
    """Lopez de Prado (2018) Ch. 7 Purged & Embargoed K-Fold for overlapping trade intervals."""
    n = len(entry_ts)
    if n < n_splits or n_splits < 2:
        return []
    embargo = max(0, int(math.ceil(n * embargo_pct)))
    fold_sizes = [n // n_splits + (1 if i < (n % n_splits) else 0) for i in range(n_splits)]
    splits: list[tuple[list[int], list[int]]] = []
    start = 0
    for fsize in fold_sizes:
        end = start + fsize
        test_idx = list(range(start, end))
        t_min = min(entry_ts[i] for i in test_idx)
        t_max = max(exit_ts[i] for i in test_idx)
        embargo_end = min(n, end + embargo)
        train_idx: list[int] = []
        for i in range(n):
            if start <= i < embargo_end:
                continue
            if entry_ts[i] <= t_max and exit_ts[i] >= t_min:
                continue
            train_idx.append(i)
        splits.append((train_idx, test_idx))
        start = end
    return splits


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float] | None:
    """Gaussian elimination with partial pivoting for small dense systems."""
    m = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(mat[r][col]))
        if abs(mat[piv][col]) < 1e-12:
            return None
        if piv != col:
            mat[col], mat[piv] = mat[piv], mat[col]
        diag = mat[col][col]
        for j in range(col, m + 1):
            mat[col][j] /= diag
        for r in range(m):
            if r == col:
                continue
            factor = mat[r][col]
            if factor == 0.0:
                continue
            for j in range(col, m + 1):
                mat[r][j] -= factor * mat[col][j]
    return [mat[i][m] for i in range(m)]


@dataclass(frozen=True, slots=True)
class LogisticModel:
    constant_prob: float | None
    active_cols: list[int]
    meds: list[float]
    means: list[float]
    stds: list[float]
    weights: list[float]


def fit_logistic_model(
    x_train_raw: Sequence[Sequence[float | None]],
    y_train: Sequence[int],
    l2_reg: float = 1.0,
    max_iter: int = 35,
) -> LogisticModel:
    """Fit L2-regularized logistic regression with strict train-only imputation & Z-score scaling."""
    n_tr = len(x_train_raw)
    if n_tr < 4:
        base_p = sum(y_train) / n_tr if n_tr else 0.5
        return LogisticModel(base_p, [], [], [], [], [])
    p_pos = sum(1 for y in y_train if y == 1)
    if p_pos == 0 or p_pos == n_tr:
        return LogisticModel(p_pos / n_tr, [], [], [], [], [])

    d = len(x_train_raw[0])
    meds: list[float] = []
    means: list[float] = []
    stds: list[float] = []
    active_cols: list[int] = []
    for j in range(d):
        valid = [float(row[j]) for row in x_train_raw if row[j] is not None and math.isfinite(row[j])]
        if not valid:
            meds.append(0.0)
            means.append(0.0)
            stds.append(1.0)
            continue
        med = quantile(valid, 0.5) or 0.0
        filled = [float(row[j]) if (row[j] is not None and math.isfinite(row[j])) else med for row in x_train_raw]
        mu = sum(filled) / n_tr
        var = sum((v - mu) ** 2 for v in filled) / max(1, n_tr - 1)
        sd = math.sqrt(var)
        meds.append(med)
        means.append(mu)
        stds.append(sd if sd > 1e-12 else 1.0)
        if sd > 1e-12:
            active_cols.append(j)

    if not active_cols:
        return LogisticModel(p_pos / n_tr, [], meds, means, stds, [])

    x_tr: list[list[float]] = []
    for row in x_train_raw:
        vec = [1.0]
        for j in active_cols:
            raw = row[j]
            val = float(raw) if (raw is not None and math.isfinite(raw)) else meds[j]
            z = (val - means[j]) / stds[j]
            vec.append(max(-8.0, min(8.0, z)))
        x_tr.append(vec)

    m = len(x_tr[0])
    w = [0.0] * m
    w[0] = math.log(p_pos / (n_tr - p_pos))
    lam = max(1e-4, float(l2_reg))

    for _ in range(max_iter):
        grad = [0.0] * m
        hess = [[0.0] * m for _ in range(m)]
        for i in range(n_tr):
            xi = x_tr[i]
            dot = sum(w[k] * xi[k] for k in range(m))
            pi = _sigmoid(dot)
            err = pi - y_train[i]
            wt = max(1e-6, pi * (1.0 - pi))
            for k in range(m):
                xik = xi[k]
                grad[k] += err * xik
                w_xik = wt * xik
                row_h = hess[k]
                for l in range(k, m):
                    row_h[l] += w_xik * xi[l]
        for k in range(m):
            for l in range(k):
                hess[k][l] = hess[l][k]
        for k in range(1, m):
            grad[k] += lam * w[k]
            hess[k][k] += lam
        hess[0][0] += 1e-6

        step = _solve_linear_system(hess, grad)
        if step is None:
            lr = 0.1 / n_tr
            for k in range(m):
                w[k] -= lr * grad[k]
            continue
        max_step = max(abs(s) for s in step)
        scale = min(1.0, 2.0 / max_step) if max_step > 2.0 else 1.0
        for k in range(m):
            w[k] -= scale * step[k]
        if max_step < 1e-5:
            break

    return LogisticModel(None, active_cols, meds, means, stds, w)


def predict_logistic_model(
    model: LogisticModel,
    x_test_raw: Sequence[Sequence[float | None]],
) -> list[float]:
    n_te = len(x_test_raw)
    if n_te == 0:
        return []
    if model.constant_prob is not None:
        return [model.constant_prob] * n_te
    w = model.weights
    preds: list[float] = []
    for row in x_test_raw:
        dot = w[0]
        for idx, j in enumerate(model.active_cols, start=1):
            raw = row[j]
            val = float(raw) if (raw is not None and math.isfinite(raw)) else model.meds[j]
            z = max(-8.0, min(8.0, (val - model.means[j]) / model.stds[j]))
            dot += w[idx] * z
        preds.append(_sigmoid(dot))
    return preds


def fit_predict_logistic(
    x_train_raw: Sequence[Sequence[float | None]],
    y_train: Sequence[int],
    x_test_raw: Sequence[Sequence[float | None]],
    l2_reg: float = 1.0,
    max_iter: int = 35,
) -> list[float]:
    """Fit L2 logistic regression and predict probabilities on test rows."""
    if not x_test_raw:
        return []
    model = fit_logistic_model(x_train_raw, y_train, l2_reg=l2_reg, max_iter=max_iter)
    return predict_logistic_model(model, x_test_raw)
