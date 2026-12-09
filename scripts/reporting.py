"""Compact Markdown report renderer (zh/en) and safe HTML JSON embedder."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from reporting_defs import build_definition_metadata, build_definitions  # noqa: F401

_SCRIPT_RE = re.compile(r"<script\b([^>]*)>(.*?)</script\s*>", re.IGNORECASE | re.DOTALL)
_ATTR_RE = re.compile(r"""([A-Za-z_:][-A-Za-z0-9_:.]*)\s*=\s*(?:"([^"]*)"|'([^']*)')""")


class EmbedError(ValueError):
    """Raised when the target JSON script block cannot be found or is ambiguous."""


def _status_label(status: str, lang: str) -> str:
    if lang == "en":
        return status
    return {
        "clear": "正常 (clear)",
        "caution": "关注 (caution)",
        "warning": "预警 (warning)",
        "unavailable": "未提供数据 (unavailable)",
        "unverified_causality": "因果未核验 (unverified_causality)",
        "insufficient_sample": "样本不足 (insufficient_sample)",
        "near_noise": "近噪声上限 (near_noise)",
        "diagnostic_signal": "诊断线索 (diagnostic_signal)",
    }.get(status, status)


def _fmt_amt(val: float | None) -> str:
    return f"{val:+.2f}" if val is not None else "—"


def _obs_zh(report: dict[str, Any]) -> dict[str, str]:
    mods = report["modules"]
    m1, m2, m3 = mods["module1_mae_mfe_taxonomy"], mods["module2_edge_ratio"], mods["module3_wick_sweep_audit"]
    m4, m5, m6 = mods["module4_loss_clustering"], mods["module5_whipsaw_attribution"], mods["module6_meta_labeling"]

    if m1["status"] == "unavailable" or not m1.get("taxonomy"):
        o1 = m1.get("reason", "0 笔亏损")
    else:
        tx = m1["taxonomy"]
        o1 = (
            f"亏单 {m1['losing_trades']} 笔（1x {m1['total_gross_loss_pct']:+.1f}%）："
            f"开单即错 {tx['instant_adverse']['loss_share']*100:.1f}%、"
            f"微盈反杀 {tx['micro_profit_reversal']['loss_share']*100:.1f}%、"
            f"插针误杀 {tx['wick_sweep_stop']['loss_share']*100:.1f}%、"
            f"过首盈摩擦 {tx['post_tp_friction']['loss_share']*100:.1f}%"
        )

    if m2["status"] == "unavailable":
        o2 = m2.get("reason", "—")
    else:
        ers = ", ".join(f"{k}={v:.2f}" for k, v in list(m2["overall_raw_edge_ratio"].items())[:4] if v is not None)
        adv = ", ".join(m2["adverse_entry_rules"]) if m2["adverse_entry_rules"] else "无"
        o2 = f"整体 E-Ratio（{ers}）；逆风规则(<1.0)：{adv}"

    if m3["status"] == "unavailable":
        o3 = m3.get("reason", "—")
        pe = m3.get("post_exit_horizons") or {}
        if "4h" in pe and pe["4h"].get("rebound_above_entry_rate") is not None:
            o3 += f"；全亏单离场后4h回入场价 {pe['4h']['rebound_above_entry_rate']*100:.1f}%"
    else:
        pe_s = ""
        pe = m3.get("post_exit_horizons") or {}
        if "4h" in pe and pe["4h"].get("rebound_above_entry_rate") is not None:
            pe_s = f"；全亏单4h回入场价 {pe['4h']['rebound_above_entry_rate']*100:.1f}%"
        o3 = (
            f"对齐止损 {m3['audited_stop_losses']}/{m3['candidate_stop_losses']} 笔，收盘收回 {m3['wick_reclaim_rate']*100:.1f}% "
            f"（收回达首盈 {m3['reclaimed_rebound_to_tp_rate']*100:.1f}%），真破位等收盘多亏 {m3['true_breakout_extra_loss_pct']:+.2f}%{pe_s}"
        )

    if m4["status"] == "unavailable":
        o4 = m4.get("reason", "—")
    else:
        rt = m4["overall_runs_test"]
        s0 = m4["conditional_by_prior_loss_streak"]["0"]["mean_ret_pct"]
        s3 = m4["conditional_by_prior_loss_streak"]["3+"]["mean_ret_pct"]
        cd = "冷静期有害" if m4["cooldown_likely_harmful"] else ("存在连亏聚集" if m4["significant_loss_clustering"] else "无显著聚集")
        if rt.get("scope") == "per_domain_only":
            sigs = ", ".join(m4.get("significant_domains") or []) or "无"
            o4 = f"多域分域检验（聚集域：{sigs}）；连亏0 vs 3+单均={s0}% vs {s3}%（{cd}）"
        else:
            o4 = f"游程 z={rt['z_stat']}, p={rt['p_value']}；连亏0 vs 3+单均={s0}% vs {s3}%（{cd}）"

    if m5["status"] == "unavailable":
        o5 = m5.get("reason", "—")
    elif m5.get("reverse_losing_exits", 0) == 0:
        o5 = "无反手平仓亏单"
    else:
        o5 = (
            f"反手亏单 {m5['reverse_losing_exits']} 笔（占毛亏 {m5['gross_loss_share']*100:.1f}%），"
            f"双杀率 {m5['double_hit_rate']*100:.1f}%（合并亏 {m5['double_hit_combined_loss_pct']:+.1f}%）"
        )

    if m6["status"] in ("unavailable", "unverified_causality", "insufficient_sample"):
        o6 = m6.get("reason", "—")
    else:
        ci = m6.get("purged_cv_oof_auc_ci_95")
        ci_s = f" (95%CI {ci[0]}..{ci[1]})" if ci else ""
        wf = m6.get("walk_forward", {})
        wf_s = f"，WF AUC={wf.get('oos_auc')}（{wf.get('action_diagnosis')}）" if wf.get("available") else ""
        rep = ", ".join(m6["replicated_features"][:4]) if m6["replicated_features"] else "无"
        o6 = f"Purged CV AUC={m6['purged_cv_oof_auc']}{ci_s}{wf_s}；复现线索：{rep}"

    return {"m1": o1, "m2": o2, "m3": o3, "m4": o4, "m5": o5, "m6": o6}


def render_markdown(report: dict[str, Any], lang: str = "zh", report_cfg: dict[str, Any] | None = None) -> str:
    rcfg = report_cfg or {}
    if lang == "en":
        return _render_markdown_en(report, rcfg)

    proj = report["project"]
    acc = report.get("accounting") or {}
    hyg = acc.get("hygiene") or {}
    eco = acc.get("economics") or {}
    rec = acc.get("reconciliation") or {}
    mods = report["modules"]
    m5, m6 = mods["module5_whipsaw_attribution"], mods["module6_meta_labeling"]
    m7 = report.get("regime_and_periods") or {}
    obs = _obs_zh(report)

    excl_note = f"（原始 `{proj.get('raw_trades', proj['total_trades'])}` 笔，卫生过滤排除 `{proj.get('excluded_trades', 0)}` 笔）" if proj.get("excluded_trades", 0) else ""
    amt_comp = eco.get("amount_components") or {}
    amt_str = f"，实际净损益 `{_fmt_amt(amt_comp.get('net_sum'))}`" if amt_comp.get("available") else ""
    lines = [
        f"# trade-autopsy 亏损病因体检报告 — {proj['name']}",
        "",
        f"- **纳入样本**：`{proj['total_trades']}` 笔策略交易{excl_note} | 亏单 `{proj['losing_trades']}` 笔 | 1x 净收益和 `{proj.get('net_ret_pct', 0.0):+.2f}%`（亏单毛亏 `{proj['gross_loss_pct']:+.2f}%`）{amt_str} | 覆盖域 `{', '.join(proj['domains'])}`",
        f"- **生成时间**：`{report['generated_at_utc']}` | **口径**：所有维度独立呈现、**不合成总分**；1x 收益率与实际金额分开计量，线索须经状态机回测与 `overfit-guard` 实证。",
        "",
    ]

    # M0 Accounting & Live Reconciliation summary (shown when hygiene applied, reconciliation available, or economics has amount/friction data)
    show_m0 = bool(
        hyg.get("applied")
        or rec.get("status") not in (None, "unavailable")
        or amt_comp.get("available")
        or (eco.get("breakeven_share_of_wins", 0) >= 0.25)
    )
    if show_m0:
        lines.extend(["## M0 数据卫生、交易经济学与参考对账", ""])
        if hyg.get("applied"):
            ep = hyg["excluded_pnl"]
            ep_amt = f" / 金额 `{_fmt_amt(ep.get('sum_pnl_amount'))}`" if "sum_pnl_amount" in ep else ""
            reasons = "；".join(
                f"`{k}` {v['count']}笔({v['sum_ret_pct']:+.2f}%{('/' + _fmt_amt(v.get('sum_pnl_amount'))) if 'sum_pnl_amount' in v else ''})"
                for k, v in hyg.get("excluded_by_reason", {}).items()
            )
            lines.append(f"- **卫生过滤（{_status_label(hyg['status'], 'zh')}）**：排除 `{hyg['excluded_trade_count']}` 笔（1x `{ep['sum_ret_pct']:+.2f}%`{ep_amt}）— {reasons}")
        if eco.get("status") != "unavailable":
            oc = eco["outcome_classes"]
            rc = eco["return_components_pct"]
            lines.append(
                f"- **交易经济学（{_status_label(eco['status'], 'zh')}）**：名义胜率 `{eco['headline_win_rate']*100:.1f}%` vs **实质胜率 `{eco['substantive_win_rate']*100:.1f}%`**"
                f"（实质赢 `{oc['substantive_win']['count']}` 笔 / 保本微盈 `{oc['breakeven_micro_win']['count']}` 笔 / 亏 `{oc['loss']['count']}` 笔）"
            )
            if amt_comp.get("available"):
                lines.append(
                    f"  - **金额拆解**：净额 `{_fmt_amt(amt_comp.get('net_sum'))}` | 毛额 `{_fmt_amt(amt_comp.get('gross_sum'))}` | 手续费 `{_fmt_amt(amt_comp.get('fee_sum'))}` | 资金费 `{_fmt_amt(amt_comp.get('funding_sum'))}`"
                    f" | 成本反杀转亏 `{eco['friction_flipped_to_loss']['count']}/{eco['friction_flipped_to_loss']['checked_trades']}` 笔"
                )
            elif rc.get("fee_sum_pct") is not None or eco["friction_flipped_to_loss"]["count"]:
                lines.append(
                    f"  - **收益率拆解**：净 `{rc['net_sum_pct']:+.2f}%` | 毛 `{rc['gross_sum_pct']}` | 费 `{rc['fee_sum_pct']}` | 成本转亏 `{eco['friction_flipped_to_loss']['count']}` 笔"
                )
            nw = eco.get("notional_vs_equal_weight") or {}
            if nw.get("available"):
                lines.append(
                    f"  - **等权 vs 名义加权**：1x 单均 `{nw['equal_weighted_mean_ret_pct']:+.3f}%` vs 名义加权单均 `{nw['notional_weighted_mean_ret_pct']:+.3f}%`（仓位拖累 `{nw['sizing_drag_bps_per_trade']:+.1f} bps/笔`）"
                )
        else:
            lines.append(f"- **交易经济学（{_status_label(eco.get('status', 'unavailable'), 'zh')}）**：{eco.get('reason', '—')}")
        if rec.get("status") not in (None, "unavailable"):
            ukey = "live_only_diverged" if "live_only_diverged" in rec else "live_only_unmatched"
            ml, lo, mo = rec["matched_live"], rec[ukey], rec["missed_reference_only_opportunity"]
            gap = rec["matched_execution_gap"]
            ml_a = f" / 金额 `{_fmt_amt(ml.get('sum_pnl_amount'))}`" if "sum_pnl_amount" in ml else ""
            lo_a = f" / 金额 `{_fmt_amt(lo.get('sum_pnl_amount'))}`" if "sum_pnl_amount" in lo else ""
            lines.append(
                f"- **参考对账（{_status_label(rec['status'], 'zh')}）**：匹配 `{rec['matched_count']}/{rec['live_included_count']}` 笔（匹配率 `{rec['live_match_rate']*100:.1f}%`）"
                f" | 对齐实盘 1x `{ml['sum_ret_pct']:+.2f}%`{ml_a} | 实盘独有 `{lo['count']}` 笔 `{lo['sum_ret_pct']:+.2f}%`{lo_a}"
                f" | 对齐执行差 `{gap['sum_ret_gap_pct']:+.2f}%`（均值 `{gap['mean_ret_gap_bps']} bps`）"
                f" | 漏单机会成本（不计入实盘损益）：`{mo['count']}` 笔 1x `{mo['sum_ret_pct']:+.2f}%`"
            )
        lines.append("")

    lines.extend([
        "## 六把体检手术刀总览（M1–M6）",
        "",
        "| 模块 | 维度 | 状态 | 核心观测 |",
        "| --- | --- | --- | --- |",
        f"| M1 持仓极值分型 | `module1_mae_mfe_taxonomy` | {_status_label(mods['module1_mae_mfe_taxonomy']['status'], 'zh')} | {obs['m1']} |",
        f"| M2 原生入场优势比 | `module2_edge_ratio` | {_status_label(mods['module2_edge_ratio']['status'], 'zh')} | {obs['m2']} |",
        f"| M3 插针与离场走势 | `module3_wick_sweep_audit` | {_status_label(mods['module3_wick_sweep_audit']['status'], 'zh')} | {obs['m3']} |",
        f"| M4 连亏聚簇检验 | `module4_loss_clustering` | {_status_label(mods['module4_loss_clustering']['status'], 'zh')} | {obs['m4']} |",
        f"| M5 反手双杀矩阵 | `module5_whipsaw_attribution` | {_status_label(m5['status'], 'zh')} | {obs['m5']} |",
        f"| M6 元标签线索体检 | `module6_meta_labeling` | {_status_label(m6['status'], 'zh')} | {obs['m6']} |",
        "",
    ])

    top_p_n = int(rcfg.get("top_periods_n", 0))
    if top_p_n > 0 and m7.get("worst_periods"):
        lines.extend([
            f"## M7 最差 Top {min(top_p_n, len(m7['worst_periods']))} 周期（按 `{m7['period_granularity']}`）",
            "",
            "| 周期 | 笔数 (实质赢+保本/亏) | 1x 净收益和 | 实际金额 | 盘面涨跌 / 振幅 / Kaufman ER |",
            "| --- | :---: | :---: | :---: | :---: |",
        ])
        for row in m7["worst_periods"][:top_p_n]:
            mc = row.get("market_context")
            mc_s = f"{mc['market_return_pct']:+.1f}% / {mc['market_range_pct']:.1f}% / ER={mc['kaufman_er']}" if mc else "—"
            lines.append(
                f"| `{row['period']}` | `{row['n']} ({row['substantive_wins']}W+{row['breakeven_wins']}BE/{row['losses']}L)` "
                f"| `{row['sum_ret_pct']:+.2f}%` | `{_fmt_amt(row.get('sum_pnl_amount'))}` | `{mc_s}` |"
            )
        lines.append("")

    if rcfg.get("include_regime_slices") and m7.get("status") != "unavailable":
        tsl = m7.get("by_trend_alignment") or {}
        vbl = m7.get("by_volatility_bucket") or {}
        if tsl.get("available") or vbl.get("available"):
            lines.extend(["## M7 市场状态与波动率切片（严格因果锚定 K 线）", ""])
            if tsl.get("available"):
                lines.extend([
                    "| 顺逆势状态 | 笔数 | 亏率 | 1x 净收益和 | 单均 1x | 实际金额 |",
                    "| --- | :---: | :---: | :---: | :---: | :---: |",
                ])
                for k, v in tsl["slices"].items():
                    if v["n"] == 0:
                        continue
                    lines.append(
                        f"| `{k}` | `{v['n']}` | `{v['loss_rate']*100:.1f}%` | `{v['sum_ret_pct']:+.2f}%` | `{v['mean_ret_pct']:+.3f}%` | `{_fmt_amt(v.get('sum_pnl_amount'))}` |"
                    )
                lines.append("")
            if vbl.get("available"):
                lines.extend([
                    "| 波动率分桶 (`atr_pct`) | ATR% 区间 | 笔数 | 亏率 | 1x 净收益和 | 实际金额 |",
                    "| --- | :---: | :---: | :---: | :---: | :---: |",
                ])
                for k, v in vbl["buckets"].items():
                    if v["n"] == 0:
                        continue
                    rng = f"{v['atr_pct_range'][0]:.2f}%..{v['atr_pct_range'][1]:.2f}%" if v.get("atr_pct_range") else "—"
                    lines.append(
                        f"| `{k}` | `{rng}` | `{v['n']}` | `{v['loss_rate']*100:.1f}%` | `{v['sum_ret_pct']:+.2f}%` | `{_fmt_amt(v.get('sum_pnl_amount'))}` |"
                    )
                lines.append("")

    if m6["status"] in ("diagnostic_signal", "near_noise") and m6.get("feature_ranking"):
        lines.extend([
            "## M6 元标签特征线索 Top 8（仅作研究线索）",
            "",
            "| 特征 | 主域 AUC (95%CI) | 头尾 20% 收益差 | Purged MDA 跌幅 | 跨切片同向复现 |",
            "| --- | :---: | :---: | :---: | :---: |",
        ])
        for row in m6["feature_ranking"][:8]:
            sp = f"{row['top_minus_bottom_20pct_ret_pct']:+.3f}%" if row["top_minus_bottom_20pct_ret_pct"] is not None else "—"
            ci = row.get("primary_auc_ci_95")
            auc_s = f"{row['primary_auc']} ({ci[0]}..{ci[1]})" if ci else str(row["primary_auc"])
            lines.append(
                f"| `{row['feature']}` | `{auc_s}` | `{sp}` | `{row['mda_auc_drop']:+.4f}` | `{'是' if row['replicated_same_sign'] else '否'}` |"
            )
        lines.append("")

    if m5["status"] != "unavailable" and m5.get("top_toxic_pairs"):
        lines.extend([
            "## M5 反手双杀 Top 互杀规则对",
            "",
            "| 旧规则 → 新规则 | 配对次数 | 双杀次数 / 双杀率 | 双杀合并净亏 |",
            "| --- | :---: | :---: | :---: |",
        ])
        for p in m5["top_toxic_pairs"][:5]:
            lines.append(
                f"| `{p['pair']}` | `{p['paired_count']}` | `{p['double_hit_count']} ({p['double_hit_rate']*100:.1f}%)` | `{p['combined_double_hit_loss_pct']:+.2f}%` |"
            )
        lines.append("")

    top_l_n = int(rcfg.get("top_losers_n", 0))
    if top_l_n > 0 and m7.get("top_individual_losers"):
        lines.extend([
            f"## Top {min(top_l_n, len(m7['top_individual_losers']))} 最差单笔亏损明细",
            "",
            "| ID | 入场 UTC | 方向/规则 | 离场原因 | 净收益率 | 实际金额 |",
            "| --- | --- | :---: | --- | :---: | :---: |",
        ])
        for t in m7["top_individual_losers"][:top_l_n]:
            lines.append(
                f"| `{t['trade_id']}` | `{t['entry_utc'][:16]}` | `{t['side']}/{t['rule']}` | `{t['exit_reason']}` | `{t['ret_pct']:+.2f}%` | `{_fmt_amt(t.get('pnl_amount'))}` |"
            )
        lines.append("")

    lines.append("---")
    lines.append("_由 `trade-autopsy` 生成；完整统计量、文献出处与局限见同批次 JSON 输出。_")
    return "\n".join(lines) + "\n"


def _render_markdown_en(report: dict[str, Any], rcfg: dict[str, Any]) -> str:
    proj = report["project"]
    acc = report.get("accounting") or {}
    hyg = acc.get("hygiene") or {}
    eco = acc.get("economics") or {}
    rec = acc.get("reconciliation") or {}
    mods = report["modules"]
    m1, m2, m3 = mods["module1_mae_mfe_taxonomy"], mods["module2_edge_ratio"], mods["module3_wick_sweep_audit"]
    m4, m5, m6 = mods["module4_loss_clustering"], mods["module5_whipsaw_attribution"], mods["module6_meta_labeling"]
    m7 = report.get("regime_and_periods") or {}

    def row_obs(mod: dict[str, Any], kind: str) -> str:
        if mod["status"] in ("unavailable", "unverified_causality", "insufficient_sample"):
            return mod.get("reason", "—")
        if kind == "m1":
            tx = mod.get("taxonomy") or {}
            if not tx:
                return "0 losing trades"
            return (
                f"{mod['losing_trades']} losers (1x {mod['total_gross_loss_pct']:+.1f}%): "
                f"instant_adverse {tx['instant_adverse']['loss_share']*100:.1f}%, "
                f"micro_reversal {tx['micro_profit_reversal']['loss_share']*100:.1f}%, "
                f"wick_sweep {tx['wick_sweep_stop']['loss_share']*100:.1f}%, "
                f"post_tp_friction {tx['post_tp_friction']['loss_share']*100:.1f}%"
            )
        if kind == "m2":
            ers = ", ".join(f"{k}={v:.2f}" for k, v in list(mod["overall_raw_edge_ratio"].items())[:4] if v is not None)
            adv = ", ".join(mod["adverse_entry_rules"]) if mod["adverse_entry_rules"] else "none"
            return f"Overall E-Ratio ({ers}); adverse rules (<1.0): {adv}"
        if kind == "m3":
            return (
                f"{mod['audited_stop_losses']}/{mod['candidate_stop_losses']} aligned stops, reclaim {mod['wick_reclaim_rate']*100:.1f}% "
                f"(rebound to TP {mod['reclaimed_rebound_to_tp_rate']*100:.1f}%), true-breakout close delta {mod['true_breakout_extra_loss_pct']:+.2f}%"
            )
        if kind == "m4":
            rt = mod["overall_runs_test"]
            if rt.get("scope") == "per_domain_only":
                return f"Per-domain runs (sig domains: {', '.join(mod.get('significant_domains') or []) or 'none'}); cooldown_likely_harmful={mod['cooldown_likely_harmful']}"
            return f"Runs z={rt['z_stat']}, p={rt['p_value']}; cooldown_likely_harmful={mod['cooldown_likely_harmful']}"
        if kind == "m5":
            if mod.get("reverse_losing_exits", 0) == 0:
                return "0 reverse losing exits"
            return f"{mod['reverse_losing_exits']} reverse exits ({mod['gross_loss_share']*100:.1f}% loss share), double-hit {mod['double_hit_rate']*100:.1f}%"
        wf = mod.get("walk_forward", {})
        wf_s = f", WF AUC={wf.get('oos_auc')} ({wf.get('action_diagnosis')})" if wf.get("available") else ""
        rep = ", ".join(mod["replicated_features"][:4]) if mod["replicated_features"] else "none"
        return f"Purged CV AUC={mod['purged_cv_oof_auc']}{wf_s}; replicated leads: {rep}"

    excl_s = f" (raw={proj.get('raw_trades', proj['total_trades'])}, excluded={proj.get('excluded_trades', 0)})" if proj.get("excluded_trades", 0) else ""
    lines = [
        f"# trade-autopsy Forensic Report — {proj['name']}",
        "",
        f"- **Sample**: `{proj['total_trades']}` included trades{excl_s} (`{proj['losing_trades']}` losers, 1x net `{proj.get('net_ret_pct', 0.0):+.2f}%`, 1x gross loss `{proj['gross_loss_pct']:+.2f}%`, domains: `{', '.join(proj['domains'])}`)",
        f"- **Generated**: `{report['generated_at_utc']}` | **Scope**: Independent diagnostic modules (no composite score); 1x returns and quote-currency amounts reported separately.",
        "",
    ]

    if hyg.get("applied") or rec.get("status") not in (None, "unavailable"):
        lines.extend(["## M0 Accounting, Hygiene & Reference Reconciliation", ""])
        if hyg.get("applied"):
            lines.append(f"- **Hygiene ({hyg['status']})**: excluded `{hyg['excluded_trade_count']}` trades (1x `{hyg['excluded_pnl']['sum_ret_pct']:+.2f}%`)")
        if eco.get("status") != "unavailable":
            lines.append(f"- **Economics ({eco['status']})**: headline WR `{eco['headline_win_rate']*100:.1f}%` vs substantive WR `{eco['substantive_win_rate']*100:.1f}%`")
        if rec.get("status") not in (None, "unavailable"):
            lines.append(
                f"- **Reconciliation ({rec['status']})**: matched `{rec['matched_count']}/{rec['live_included_count']}` ({rec['live_match_rate']*100:.1f}%), "
                f"execution gap `{rec['matched_execution_gap']['sum_ret_gap_pct']:+.2f}%`, missed opportunity `{rec['missed_reference_only_opportunity']['count']}` trades (`{rec['missed_reference_only_opportunity']['sum_ret_pct']:+.2f}%`)"
            )
        lines.append("")

    lines.extend([
        "## Six-Module Forensic Summary (M1–M6)",
        "",
        "| Module | Key | Status | Headline Observation |",
        "| --- | --- | --- | --- |",
        f"| M1 MAE/MFE Taxonomy | `module1_mae_mfe_taxonomy` | {_status_label(m1['status'], 'en')} | {row_obs(m1, 'm1')} |",
        f"| M2 Entry Edge Ratio | `module2_edge_ratio` | {_status_label(m2['status'], 'en')} | {row_obs(m2, 'm2')} |",
        f"| M3 Wick-Sweep & Post-Exit | `module3_wick_sweep_audit` | {_status_label(m3['status'], 'en')} | {row_obs(m3, 'm3')} |",
        f"| M4 Loss Clustering | `module4_loss_clustering` | {_status_label(m4['status'], 'en')} | {row_obs(m4, 'm4')} |",
        f"| M5 Whipsaw Matrix | `module5_whipsaw_attribution` | {_status_label(m5['status'], 'en')} | {row_obs(m5, 'm5')} |",
        f"| M6 Meta-Labeling Leads | `module6_meta_labeling` | {_status_label(m6['status'], 'en')} | {row_obs(m6, 'm6')} |",
        "",
    ])

    top_p_n = int(rcfg.get("top_periods_n", 0))
    if top_p_n > 0 and m7.get("worst_periods"):
        lines.extend([
            f"## M7 Worst {min(top_p_n, len(m7['worst_periods']))} Periods (`{m7['period_granularity']}`)",
            "",
            "| Period | Trades (SubW+BE/L) | 1x Net Return | Amount PnL | Market Ret / Range / ER |",
            "| --- | :---: | :---: | :---: | :---: |",
        ])
        for row in m7["worst_periods"][:top_p_n]:
            mc = row.get("market_context")
            mc_s = f"{mc['market_return_pct']:+.1f}% / {mc['market_range_pct']:.1f}% / ER={mc['kaufman_er']}" if mc else "—"
            lines.append(
                f"| `{row['period']}` | `{row['n']} ({row['substantive_wins']}W+{row['breakeven_wins']}BE/{row['losses']}L)` "
                f"| `{row['sum_ret_pct']:+.2f}%` | `{_fmt_amt(row.get('sum_pnl_amount'))}` | `{mc_s}` |"
            )
        lines.append("")

    if rcfg.get("include_regime_slices") and m7.get("status") != "unavailable":
        tsl = m7.get("by_trend_alignment") or {}
        vbl = m7.get("by_volatility_bucket") or {}
        if tsl.get("available") or vbl.get("available"):
            lines.extend(["## M7 Causal Regime & Volatility Slices", ""])
            if tsl.get("available"):
                lines.extend([
                    "| Trend Alignment | Trades | Loss Rate | 1x Net Return | Mean 1x | Amount PnL |",
                    "| --- | :---: | :---: | :---: | :---: | :---: |",
                ])
                for k, v in tsl["slices"].items():
                    if v["n"] > 0:
                        lines.append(
                            f"| `{k}` | `{v['n']}` | `{v['loss_rate']*100:.1f}%` | `{v['sum_ret_pct']:+.2f}%` | `{v['mean_ret_pct']:+.3f}%` | `{_fmt_amt(v.get('sum_pnl_amount'))}` |"
                        )
                lines.append("")
            if vbl.get("available"):
                lines.extend([
                    "| Volatility Bucket (`atr_pct`) | ATR% Range | Trades | Loss Rate | 1x Net Return | Amount PnL |",
                    "| --- | :---: | :---: | :---: | :---: | :---: |",
                ])
                for k, v in vbl["buckets"].items():
                    if v["n"] > 0:
                        rng = f"{v['atr_pct_range'][0]:.2f}%..{v['atr_pct_range'][1]:.2f}%" if v.get("atr_pct_range") else "—"
                        lines.append(
                            f"| `{k}` | `{rng}` | `{v['n']}` | `{v['loss_rate']*100:.1f}%` | `{v['sum_ret_pct']:+.2f}%` | `{_fmt_amt(v.get('sum_pnl_amount'))}` |"
                        )
                lines.append("")

    top_l_n = int(rcfg.get("top_losers_n", 0))
    if top_l_n > 0 and m7.get("top_individual_losers"):
        lines.extend([
            f"## Top {min(top_l_n, len(m7['top_individual_losers']))} Individual Losers",
            "",
            "| ID | Entry UTC | Side/Rule | Exit Reason | Net Ret | Amount |",
            "| --- | --- | :---: | --- | :---: | :---: |",
        ])
        for t in m7["top_individual_losers"][:top_l_n]:
            lines.append(
                f"| `{t['trade_id']}` | `{t['entry_utc'][:16]}` | `{t['side']}/{t['rule']}` | `{t['exit_reason']}` | `{t['ret_pct']:+.2f}%` | `{_fmt_amt(t.get('pnl_amount'))}` |"
            )
        lines.append("")

    lines.append("---")
    lines.append("_Generated by `trade-autopsy`; see accompanying JSON for full metrics and literature provenance._")
    return "\n".join(lines) + "\n"


def embed_json_in_html(html_path: Path, report: dict[str, Any], element_id: str) -> None:
    """Safely replace an existing <script type='application/json' id=...> block in HTML."""
    text = html_path.read_text(encoding="utf-8")
    matches: list[re.Match[str]] = []
    for m in _SCRIPT_RE.finditer(text):
        attrs = {
            am.group(1).lower(): (am.group(2) if am.group(2) is not None else am.group(3))
            for am in _ATTR_RE.finditer(m.group(1))
        }
        if attrs.get("id") == element_id and attrs.get("type", "").lower() == "application/json":
            matches.append(m)
    if len(matches) != 1:
        raise EmbedError(
            f"Expected exactly 1 <script type='application/json' id={element_id!r}> in {html_path}, found {len(matches)}"
        )
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2).replace("</", "<\\/")
    m = matches[0]
    new_block = f"<script{m.group(1)}>\n{payload}\n</script>"
    updated = text[: m.start()] + new_block + text[m.end() :]
    html_path.write_text(updated, encoding="utf-8")
