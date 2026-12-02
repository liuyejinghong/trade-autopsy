"""M6: Lopez de Prado (2018) Purged & Embargoed K-Fold Meta-Labeling, SFI, MDA, and Multi-Domain Replication."""

from __future__ import annotations

import math
import random
from typing import Any

from io_loaders import FeatureTable, TradeRecord
from stats_core import fit_predict_logistic, mean, purged_kfold_splits, quantile, roc_auc_exact


def _purged_oof_auc(
    x_rows: list[list[float | None]],
    y: list[int],
    splits: list[tuple[list[int], list[int]]],
    l2_reg: float,
) -> tuple[float | None, list[float | None]]:
    n = len(y)
    oof: list[float | None] = [None] * n
    for tr_idx, te_idx in splits:
        if len(tr_idx) < 8 or not te_idx:
            continue
        x_tr = [x_rows[i] for i in tr_idx]
        y_tr = [y[i] for i in tr_idx]
        x_te = [x_rows[i] for i in te_idx]
        preds = fit_predict_logistic(x_tr, y_tr, x_te, l2_reg=l2_reg)
        for i, p in zip(te_idx, preds):
            oof[i] = p
    valid_y = [y[i] for i in range(n) if oof[i] is not None]
    valid_p = [float(oof[i]) for i in range(n) if oof[i] is not None]
    return roc_auc_exact(valid_y, valid_p), oof


def _single_feature_stats(
    vals: list[float | None], y: list[int], rets: list[float]
) -> tuple[float | None, float | None]:
    pairs = [(float(v), yi, ri) for v, yi, ri in zip(vals, y, rets) if v is not None and math.isfinite(v)]
    if len(pairs) < 10:
        return None, None
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    auc = roc_auc_exact(ys, xs)
    q20 = quantile(xs, 0.20)
    q80 = quantile(xs, 0.80)
    if q20 is None or q80 is None:
        return auc, None
    bot = [p[2] for p in pairs if p[0] <= q20]
    top = [p[2] for p in pairs if p[0] >= q80]
    spread = (mean(top) - mean(bot)) * 100.0 if (bot and top) else None
    return auc, spread


def run_meta_labeling(
    trades: list[TradeRecord],
    features: FeatureTable | None,
    analysis: dict[str, Any],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """M6: Zero-leakage Purged K-Fold meta-labeling, walk-forward OOS sizing diagnosis, SFI, MDA, replication."""
    if features is None:
        return {"status": "unavailable", "reason": "inputs.features not provided"}

    deadband = float(analysis["loss_deadband"])
    cv_folds = int(analysis["cv_folds"])
    embargo_pct = float(analysis["embargo_pct"])
    l2_reg = float(analysis["meta_l2_reg"])
    disc_ratio = float(analysis["discovery_ratio"])
    split_ts = analysis.get("split_ts")
    seed = int(analysis["seed"])
    mda_repeats = int(analysis["mda_repeats"])
    auc_signal_min = float(thresholds["meta_auc_signal_min"])

    # Join trades with features
    joined: list[tuple[TradeRecord, list[float | None]]] = []
    for t in trades:
        row = features.rows_by_trade_id.get(t.trade_id)
        if row is not None:
            joined.append((t, row))
    if len(joined) < max(20, cv_folds * 4):
        return {
            "status": "unavailable",
            "reason": f"only {len(joined)} trades matched inputs.features (need >= {max(20, cv_folds * 4)})",
        }

    # Primary domain (largest domain by trade count) for chronological Purged CV & Walk-Forward
    dom_counts: dict[str, int] = {}
    for t, _ in joined:
        dom_counts[t.domain] = dom_counts.get(t.domain, 0) + 1
    primary_dom = max(dom_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
    prim = sorted([p for p in joined if p[0].domain == primary_dom], key=lambda p: (p[0].entry_ts, p[0].exit_ts))

    entry_ts = [p[0].entry_ts for p in prim]
    exit_ts = [p[0].exit_ts for p in prim]
    y_prim = [1 if p[0].ret > deadband else 0 for p in prim]
    r_prim = [p[0].ret for p in prim]
    x_prim = [p[1] for p in prim]
    fnames = features.feature_names
    d = len(fnames)

    splits = purged_kfold_splits(entry_ts, exit_ts, n_splits=cv_folds, embargo_pct=embargo_pct)
    cv_auc, _ = _purged_oof_auc(x_prim, y_prim, splits, l2_reg=l2_reg)

    # Group-level Purged CV AUCs
    group_cv_auc: dict[str, float | None] = {}
    name_to_idx = {name: i for i, name in enumerate(fnames)}
    for gname, gcols in features.feature_groups.items():
        idxs = [name_to_idx[c] for c in gcols if c in name_to_idx]
        if idxs:
            xg = [[row[j] for j in idxs] for row in x_prim]
            g_auc, _ = _purged_oof_auc(xg, y_prim, splits, l2_reg=l2_reg)
            group_cv_auc[gname] = round(g_auc, 4) if g_auc is not None else None

    # Walk-Forward OOS (strictly chronological, purged at seam)
    if split_ts is not None:
        wf_tr_idx = [i for i in range(len(prim)) if exit_ts[i] < float(split_ts)]
        wf_te_idx = [i for i in range(len(prim)) if entry_ts[i] >= float(split_ts)]
    else:
        cut = max(10, min(len(prim) - 10, int(len(prim) * disc_ratio)))
        cut_ts = entry_ts[cut]
        wf_tr_idx = [i for i in range(cut) if exit_ts[i] < cut_ts]
        wf_te_idx = list(range(cut, len(prim)))

    wf_out: dict[str, Any] = {"available": False}
    if len(wf_tr_idx) >= 10 and len(wf_te_idx) >= 10:
        wf_preds = fit_predict_logistic(
            [x_prim[i] for i in wf_tr_idx],
            [y_prim[i] for i in wf_tr_idx],
            [x_prim[i] for i in wf_te_idx],
            l2_reg=l2_reg,
        )
        wf_y = [y_prim[i] for i in wf_te_idx]
        wf_r = [r_prim[i] for i in wf_te_idx]
        wf_auc = roc_auc_exact(wf_y, wf_preds)
        q20 = quantile(wf_preds, 0.20)
        bot_idx = [k for k, p in enumerate(wf_preds) if q20 is not None and p <= q20]
        top_idx = [k for k, p in enumerate(wf_preds) if q20 is not None and p > q20]
        bot_wr = (sum(wf_y[k] for k in bot_idx) / len(bot_idx)) if bot_idx else None
        top_wr = (sum(wf_y[k] for k in top_idx) / len(top_idx)) if top_idx else None
        bot_sum = sum(wf_r[k] for k in bot_idx) * 100.0
        top_sum = sum(wf_r[k] for k in top_idx) * 100.0

        if wf_auc is None or wf_auc < 0.52:
            action_diag = "near_noise_ceiling"
        elif wf_auc >= auc_signal_min and bot_sum > 0.0:
            action_diag = "prefer_confidence_sizing_over_binary_block"
        elif wf_auc >= auc_signal_min and bot_sum <= 0.0:
            action_diag = "filter_or_downsize_candidate"
        else:
            action_diag = "weak_signal_caution"

        wf_out = {
            "available": True,
            "train_n": len(wf_tr_idx),
            "test_n": len(wf_te_idx),
            "oos_auc": round(wf_auc, 4) if wf_auc is not None else None,
            "bottom_20pct_n": len(bot_idx),
            "bottom_20pct_win_rate": round(bot_wr, 4) if bot_wr is not None else None,
            "top_80pct_win_rate": round(top_wr, 4) if top_wr is not None else None,
            "bottom_20pct_sum_ret_pct": round(bot_sum, 2),
            "top_80pct_sum_ret_pct": round(top_sum, 2),
            "action_diagnosis": action_diag,
        }

    # Purged OOS Permutation MDA (feature-level)
    rng = random.Random(seed)
    mda_scores: dict[str, float] = {}
    if cv_auc is not None and splits:
        # Fit once per fold and permute each feature inside each test fold
        fold_models_preds_base: list[tuple[list[int], list[int], list[list[float | None]]]] = []
        for tr_idx, te_idx in splits:
            if len(tr_idx) >= 8 and te_idx:
                fold_models_preds_base.append((tr_idx, te_idx, [x_prim[i] for i in te_idx]))
        for j, fname in enumerate(fnames):
            drops: list[float] = []
            for _ in range(max(1, mda_repeats)):
                perm_oof: list[float | None] = [None] * len(y_prim)
                for tr_idx, te_idx, te_rows in fold_models_preds_base:
                    col_vals = [row[j] for row in te_rows]
                    rng.shuffle(col_vals)
                    x_te_perm = [
                        row[:j] + [col_vals[k]] + row[j + 1 :] for k, row in enumerate(te_rows)
                    ]
                    preds = fit_predict_logistic(
                        [x_prim[i] for i in tr_idx],
                        [y_prim[i] for i in tr_idx],
                        x_te_perm,
                        l2_reg=l2_reg,
                    )
                    for idx_i, p in zip(te_idx, preds):
                        perm_oof[idx_i] = p
                vy = [y_prim[i] for i in range(len(y_prim)) if perm_oof[i] is not None]
                vp = [float(perm_oof[i]) for i in range(len(y_prim)) if perm_oof[i] is not None]
                p_auc = roc_auc_exact(vy, vp)
                if p_auc is not None:
                    drops.append(cv_auc - p_auc)
            mda_scores[fname] = round(mean(drops), 5) if drops else 0.0

    # SFI + Multi-Domain (or Discovery/Holdout) Same-Sign Replication
    slices: dict[str, list[tuple[TradeRecord, list[float | None]]]] = {}
    if len(dom_counts) >= 2:
        for dom in sorted(dom_counts.keys()):
            slices[dom] = [p for p in joined if p[0].domain == dom]
    elif len(wf_tr_idx) >= 10 and len(wf_te_idx) >= 10:
        slices["discovery"] = [prim[i] for i in wf_tr_idx]
        slices["holdout"] = [prim[i] for i in wf_te_idx]
    else:
        slices[primary_dom] = prim

    sfi_rows: list[dict[str, Any]] = []
    for j, fname in enumerate(fnames):
        prim_vals = [row[j] for row in x_prim]
        prim_auc, prim_spread = _single_feature_stats(prim_vals, y_prim, r_prim)
        slice_aucs: dict[str, float | None] = {}
        signs: list[int] = []
        for sname, spairs in slices.items():
            s_vals = [p[1][j] for p in spairs]
            s_y = [1 if p[0].ret > deadband else 0 for p in spairs]
            s_r = [p[0].ret for p in spairs]
            s_auc, _ = _single_feature_stats(s_vals, s_y, s_r)
            slice_aucs[sname] = round(s_auc, 4) if s_auc is not None else None
            if s_auc is not None and abs(s_auc - 0.5) >= 0.015:
                signs.append(1 if s_auc > 0.5 else -1)
        replicated = bool(len(slices) >= 2 and len(signs) == len(slices) and len(set(signs)) == 1)
        sfi_rows.append(
            {
                "feature": fname,
                "primary_auc": round(prim_auc, 4) if prim_auc is not None else None,
                "abs_edge": round(abs(prim_auc - 0.5), 4) if prim_auc is not None else 0.0,
                "top_minus_bottom_20pct_ret_pct": round(prim_spread, 3) if prim_spread is not None else None,
                "mda_auc_drop": mda_scores.get(fname, 0.0),
                "slice_aucs": slice_aucs,
                "replicated_same_sign": replicated,
            }
        )

    sfi_rows.sort(key=lambda r: (r["replicated_same_sign"], r["abs_edge"], r["mda_auc_drop"]), reverse=True)
    replicated_feats = [r["feature"] for r in sfi_rows if r["replicated_same_sign"]]

    if cv_auc is None:
        status = "unavailable"
    elif cv_auc >= auc_signal_min and replicated_feats:
        status = "caution"  # actionable signal discovered; verify in stateful backtester + overfit-guard
    elif cv_auc < 0.52:
        status = "clear"  # losses are near irreducible noise ceiling
    else:
        status = "clear"

    return {
        "status": status,
        "primary_domain": primary_dom,
        "matched_trades": len(joined),
        "primary_trades": len(prim),
        "feature_count": d,
        "lookahead_checked": features.lookahead_checked,
        "purged_cv_folds": cv_folds,
        "embargo_pct": embargo_pct,
        "purged_cv_oof_auc": round(cv_auc, 4) if cv_auc is not None else None,
        "group_purged_cv_auc": group_cv_auc,
        "walk_forward": wf_out,
        "replication_slices": list(slices.keys()),
        "replicated_features": replicated_feats,
        "feature_ranking": sfi_rows[:25],
    }
