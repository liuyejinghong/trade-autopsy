"""Metric definitions, primary-literature metadata, Markdown summary (zh/en), and HTML embed."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_SCRIPT_RE = re.compile(r"<script\b([^>]*)>(.*?)</script\s*>", re.IGNORECASE | re.DOTALL)
_ATTR_RE = re.compile(
    r"""([A-Za-z_:][-A-Za-z0-9_:.]*)\s*=\s*(?:"([^"]*)"|'([^']*)')"""
)


class EmbedError(ValueError):
    """Raised when the target JSON script block cannot be found or is ambiguous."""


def build_definitions(config: dict[str, Any]) -> dict[str, str]:
    a = config["analysis"]
    return {
        "module1.mae_mfe_taxonomy": (
            "John Sweeney (1985) 持仓极值拆解：还原每笔亏单持仓期间最大有利偏离（MFE）与最大不利偏离（MAE），"
            "按病因分为开单即错（MFE < %.2f%%）、微盈反杀、盘中插针误杀与过首盈摩擦小亏四类，并统计离场后 %.0fh 顺向反弹率。"
            % (a["instant_adverse_mfe_pct"] * 100.0, a["post_exit_horizon_hours"])
        ),
        "module2.edge_ratio": (
            "Curtis Faith (2007) 原生入场优势比（E-Ratio）：屏蔽所有止盈止损规则，计算开单后各时间窗内"
            "平均最大顺向涨幅 / 平均最大逆向跌幅（同时提供 ATR 波动率归一化口径），> 1.0 表示入场具备原生正向优势。"
        ),
        "module3.wick_sweep_audit": (
            "盘中插针扫损审计：针对结构/锚点止损单，按显式声明的 K 线时间戳口径定位离场当根大周期 K 线，"
            "核查收盘收回比例、收回后触达首盈比例、真破位单等收盘多亏幅度与固定缓冲救回率。"
        ),
        "module4.loss_clustering": (
            "Wald & Wolfowitz (1940) 精确游程检验与序列条件期望：检验连亏是行情黏性聚集（z < 0 且 p 显著）"
            "还是随机独立分布，并对照连亏 0/1/2/3+ 笔及过去 %.0fh 窗口连亏后的条件胜率与单均收益，排查盲目冷静期踏空陷阱。"
            % a["rolling_loss_window_hours"]
        ),
        "module5.whipsaw_attribution": (
            "交易后反手双杀归因矩阵：将反手平仓亏单与紧随其后的反向新单（间隔 <= %.0fs）配对，"
            "统计未达首盈占比、双杀打脸率（旧单亏且新单也亏）、合并净亏及 Top 互杀规则对。"
            % a["whipsaw_max_gap_seconds"]
        ),
        "module6.meta_labeling": (
            "Lopez de Prado (2018) 防泄露元标签诊断：在带持仓重叠清洗与隔离带（Purged & Embargoed K-Fold）"
            "上以纯标准库 L2 逻辑回归测算开仓前可预测性上限（OOF AUC），结合 Walk-Forward 最差 20% 收益区分"
            "“优先降仓”与“一刀切禁开”，并输出 SFI、Purged OOS 置换重要性 MDA 与多域同向复现特征。"
        ),
    }


def build_definition_metadata(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    specs: dict[str, tuple[str, str, str, str, str, str]] = {
        "module1.mae_mfe_taxonomy": (
            "M1",
            "MAE / MFE 四类亏损病因分型",
            "research",
            "https://www.wiley.com/en-us/Campaign+Trading%3A+Tactics+and+Strategies+to+Exploit+the+Markets-p-9780471141532",
            "tool_default",
            "依赖细粒度 K 线还原持仓极值；若仅提供大周期 K 线会低估盘中极值，高占比“开单即错”通常包含不可避免的市场试错成本。",
        ),
        "module2.edge_ratio": (
            "M2",
            "原生入场优势比（Curtis Faith E-Ratio）",
            "research",
            "https://www.mhprofessional.com/way-of-the-turtle-the-secret-methods-that-turned-ordinary-people-into-legendary-traders-9780071486644-usa",
            "theory",
            "E-Ratio < 1.0 说明入场本身逆风，但部分低 E-Ratio 反转信号仍可能承担平掉旧趋势仓位的功能，不可直接盲删。",
        ),
        "module3.wick_sweep_audit": (
            "M3",
            "盘中插针扫损与收盘收回审计",
            "practitioner",
            "https://www.bis.org/publ/qtrpdf/r_qt2309e.htm",
            "tool_default",
            "高收盘收回率不等于“等收盘止损一定更赚钱”：必须与真破位单扩大亏损、硬止损触发增加及槽位占用在状态机回测中实证权衡。",
        ),
        "module4.loss_clustering": (
            "M4",
            "连亏聚簇游程检验与条件期望（Wald-Wolfowitz）",
            "research",
            "https://doi.org/10.1214/aoms/1177731909",
            "theory",
            "二元游程检验忽略亏损幅度差异，应结合条件单均收益与多域结果判读；无聚集且连亏后期望上升时，停手冷静期往往有害。",
        ),
        "module5.whipsaw_attribution": (
            "M5",
            "反手双杀打脸交易后归因矩阵",
            "practitioner",
            "https://doi.org/10.2469/faj.v41.n4.19",
            "tool_default",
            "反手平仓虽产生显性双杀，但也可能避免原单继续暴跌；任何拦截反手的改动须连同槽位漂移与跨品种迁移一起复测。",
        ),
        "module6.meta_labeling": (
            "M6",
            "元标签、防泄露交叉验证与多域复现（Lopez de Prado）",
            "research",
            "https://www.wiley.com/en-us/Advances+in+Financial+Machine+Learning-p-9781119482086",
            "tool_default",
            "线性 L2 逻辑回归衡量的是稳健低方差预测下限；即使样本外 AUC > 0.55，只要最差 20% 仍微正，应优先验证降仓而非一刀切禁开。",
        ),
    }
    return {
        key: {
            "module": mod,
            "title": title,
            "evidence_type": ev_type,
            "source_url": url,
            "threshold_status": thr_status,
            "limitations": lim,
        }
        for key, (mod, title, ev_type, url, thr_status, lim) in specs.items()
    }


def _status_label(status: str, lang: str) -> str:
    if lang == "en":
        return {"clear": "clear", "caution": "caution", "warning": "warning", "unavailable": "unavailable"}.get(status, status)
    return {
        "clear": "正常 (clear)",
        "caution": "关注 (caution)",
        "warning": "预警 (warning)",
        "unavailable": "未提供数据 (unavailable)",
    }.get(status, status)


def render_markdown(report: dict[str, Any], lang: str = "zh") -> str:
    proj = report["project"]
    mods = report["modules"]
    m1, m2, m3 = mods["module1_mae_mfe_taxonomy"], mods["module2_edge_ratio"], mods["module3_wick_sweep_audit"]
    m4, m5, m6 = mods["module4_loss_clustering"], mods["module5_whipsaw_attribution"], mods["module6_meta_labeling"]

    if lang == "en":
        return _render_markdown_en(report, proj, m1, m2, m3, m4, m5, m6)

    def obs_m1() -> str:
        if m1["status"] == "unavailable" or not m1.get("taxonomy"):
            return m1.get("reason", "—")
        tx = m1["taxonomy"]
        return (
            f"亏单 {m1['losing_trades']} 笔（{m1['total_gross_loss_pct']:+.1f}%）："
            f"开单即错 {tx['instant_adverse']['loss_share']*100:.1f}%、"
            f"微盈反杀 {tx['micro_profit_reversal']['loss_share']*100:.1f}%、"
            f"插针误杀 {tx['wick_sweep_stop']['loss_share']*100:.1f}%、"
            f"过首盈摩擦 {tx['post_tp_friction']['loss_share']*100:.1f}%"
        )

    def obs_m2() -> str:
        if m2["status"] == "unavailable":
            return m2.get("reason", "—")
        ers = ", ".join(f"{k}={v:.2f}" for k, v in list(m2["overall_raw_edge_ratio"].items())[:4] if v is not None)
        adv = ", ".join(m2["adverse_entry_rules"]) if m2["adverse_entry_rules"] else "无"
        return f"整体 E-Ratio（{ers}）；逆风规则(<1.0)：{adv}"

    def obs_m3() -> str:
        if m3["status"] == "unavailable":
            return m3.get("reason", "—")
        return (
            f"锚点止损 {m3['audited_stop_losses']} 笔，收盘收回 {m3['wick_reclaim_rate']*100:.1f}% "
            f"（收回后达首盈 {m3['reclaimed_rebound_to_tp_rate']*100:.1f}%），"
            f"真破位等收盘多亏 {m3['true_breakout_extra_loss_pct']:+.2f}%"
        )

    def obs_m4() -> str:
        if m4["status"] == "unavailable":
            return m4.get("reason", "—")
        rt = m4["overall_runs_test"]
        s0 = m4["conditional_by_prior_loss_streak"]["0"]["mean_ret_pct"]
        s3 = m4["conditional_by_prior_loss_streak"]["3+"]["mean_ret_pct"]
        cd = "冷静期有害" if m4["cooldown_likely_harmful"] else ("存在连亏聚集" if m4["significant_loss_clustering"] else "无显著聚集")
        return f"游程检验 z={rt['z_stat']}, p={rt['p_value']}；连亏0 vs 3+单均={s0}% vs {s3}%（{cd}）"

    def obs_m5() -> str:
        if m5["status"] == "unavailable":
            return m5.get("reason", "—")
        if m5.get("reverse_losing_exits", 0) == 0:
            return "无反手平仓亏单"
        return (
            f"反手亏单 {m5['reverse_losing_exits']} 笔（占总毛亏 {m5['gross_loss_share']*100:.1f}%），"
            f"双杀打脸率 {m5['double_hit_rate']*100:.1f}%（合并亏 {m5['double_hit_combined_loss_pct']:+.1f}%）"
        )

    def obs_m6() -> str:
        if m6["status"] == "unavailable":
            return m6.get("reason", "—")
        wf = m6.get("walk_forward", {})
        wf_s = f"，Walk-Forward AUC={wf.get('oos_auc')}（{wf.get('action_diagnosis')}）" if wf.get("available") else ""
        rep = ", ".join(m6["replicated_features"][:4]) if m6["replicated_features"] else "无"
        return f"Purged CV AUC={m6['purged_cv_oof_auc']}{wf_s}；同向复现特征：{rep}"

    lines = [
        f"# trade-autopsy 亏损病因体检报告 — {proj['name']}",
        "",
        f"- **样本规模**：共 `{proj['total_trades']}` 笔交易（亏单 `{proj['losing_trades']}` 笔，1x 毛亏损 `{proj['gross_loss_pct']:+.2f}%`，覆盖域 `{', '.join(proj['domains'])}`）",
        f"- **生成时间**：`{report['generated_at_utc']}` | **口径说明**：6 个诊断模块独立呈现、**不合成总分**；发现线索后须在状态机回测与 `overfit-guard` 中做严格实证。",
        "",
        "## 六把体检手术刀总览",
        "",
        "| 模块 | 维度 | 状态 | 核心观测 |",
        "| --- | --- | --- | --- |",
        f"| M1 持仓极值分型 | `module1_mae_mfe_taxonomy` | {_status_label(m1['status'], 'zh')} | {obs_m1()} |",
        f"| M2 原生入场优势比 | `module2_edge_ratio` | {_status_label(m2['status'], 'zh')} | {obs_m2()} |",
        f"| M3 插针扫损审计 | `module3_wick_sweep_audit` | {_status_label(m3['status'], 'zh')} | {obs_m3()} |",
        f"| M4 连亏聚簇检验 | `module4_loss_clustering` | {_status_label(m4['status'], 'zh')} | {obs_m4()} |",
        f"| M5 反手双杀矩阵 | `module5_whipsaw_attribution` | {_status_label(m5['status'], 'zh')} | {obs_m5()} |",
        f"| M6 元标签特征体检 | `module6_meta_labeling` | {_status_label(m6['status'], 'zh')} | {obs_m6()} |",
        "",
    ]

    if m6["status"] != "unavailable" and m6.get("feature_ranking"):
        lines.extend([
            "## M6 同向复现与高区分度特征 Top 8",
            "",
            "| 特征 | 主域 AUC | 头尾 20% 收益差 | Purged MDA 跌幅 | 跨切片同向复现 |",
            "| --- | :---: | :---: | :---: | :---: |",
        ])
        for row in m6["feature_ranking"][:8]:
            sp = f"{row['top_minus_bottom_20pct_ret_pct']:+.3f}%" if row["top_minus_bottom_20pct_ret_pct"] is not None else "—"
            lines.append(
                f"| `{row['feature']}` | `{row['primary_auc']}` | `{sp}` | `{row['mda_auc_drop']:+.4f}` | `{'是' if row['replicated_same_sign'] else '否'}` |"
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

    lines.append("---")
    lines.append("_由 `trade-autopsy` 生成；完整统计量、文献出处与局限见同批次 JSON 输出。_")
    return "\n".join(lines) + "\n"


def _render_markdown_en(
    report: dict[str, Any],
    proj: dict[str, Any],
    m1: dict[str, Any],
    m2: dict[str, Any],
    m3: dict[str, Any],
    m4: dict[str, Any],
    m5: dict[str, Any],
    m6: dict[str, Any],
) -> str:
    def row_obs(mod: dict[str, Any], kind: str) -> str:
        if mod["status"] == "unavailable":
            return mod.get("reason", "—")
        if kind == "m1":
            tx = mod.get("taxonomy") or {}
            if not tx:
                return "0 losing trades"
            return (
                f"{mod['losing_trades']} losers ({mod['total_gross_loss_pct']:+.1f}%): "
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
                f"{mod['audited_stop_losses']} anchor stops, reclaim {mod['wick_reclaim_rate']*100:.1f}% "
                f"(rebound to TP {mod['reclaimed_rebound_to_tp_rate']*100:.1f}%), "
                f"true-breakout close delta {mod['true_breakout_extra_loss_pct']:+.2f}%"
            )
        if kind == "m4":
            rt = mod["overall_runs_test"]
            return f"Runs z={rt['z_stat']}, p={rt['p_value']}; cooldown_likely_harmful={mod['cooldown_likely_harmful']}"
        if kind == "m5":
            if mod.get("reverse_losing_exits", 0) == 0:
                return "0 reverse losing exits"
            return f"{mod['reverse_losing_exits']} reverse exits ({mod['gross_loss_share']*100:.1f}% loss share), double-hit {mod['double_hit_rate']*100:.1f}%"
        wf = mod.get("walk_forward", {})
        wf_s = f", WF AUC={wf.get('oos_auc')} ({wf.get('action_diagnosis')})" if wf.get("available") else ""
        rep = ", ".join(mod["replicated_features"][:4]) if mod["replicated_features"] else "none"
        return f"Purged CV AUC={mod['purged_cv_oof_auc']}{wf_s}; replicated: {rep}"

    lines = [
        f"# trade-autopsy Forensic Report — {proj['name']}",
        "",
        f"- **Sample**: `{proj['total_trades']}` trades (`{proj['losing_trades']}` losers, 1x gross loss `{proj['gross_loss_pct']:+.2f}%`, domains: `{', '.join(proj['domains'])}`)",
        f"- **Generated**: `{report['generated_at_utc']}` | **Scope**: 6 independent forensic modules (no composite score). Validate surfaced hypotheses in a stateful backtester and `overfit-guard`.",
        "",
        "## Six-Module Forensic Summary",
        "",
        "| Module | Key | Status | Headline Observation |",
        "| --- | --- | --- | --- |",
        f"| M1 MAE/MFE Taxonomy | `module1_mae_mfe_taxonomy` | {_status_label(m1['status'], 'en')} | {row_obs(m1, 'm1')} |",
        f"| M2 Entry Edge Ratio | `module2_edge_ratio` | {_status_label(m2['status'], 'en')} | {row_obs(m2, 'm2')} |",
        f"| M3 Wick-Sweep Audit | `module3_wick_sweep_audit` | {_status_label(m3['status'], 'en')} | {row_obs(m3, 'm3')} |",
        f"| M4 Loss Clustering | `module4_loss_clustering` | {_status_label(m4['status'], 'en')} | {row_obs(m4, 'm4')} |",
        f"| M5 Whipsaw Matrix | `module5_whipsaw_attribution` | {_status_label(m5['status'], 'en')} | {row_obs(m5, 'm5')} |",
        f"| M6 Meta-Labeling | `module6_meta_labeling` | {_status_label(m6['status'], 'en')} | {row_obs(m6, 'm6')} |",
        "",
        "---",
        "_Generated by `trade-autopsy`; see accompanying JSON for full metrics and literature provenance._",
    ]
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
