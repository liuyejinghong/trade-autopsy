# trade-autopsy

> 实战工坊 / [Field Lab](https://github.com/liuyejinghong/field-lab) 的一部分：在真实项目里做出来、持续打磨的 AI Agent 量化诊断工具。

面向**回测亏损体检**与**实盘亏损尸检**双高频场景的纯标准库量化亏损归因引擎。输入闭环成交记录、可选参考回测账本、细粒度/决策周期 K 线及开仓前特征表，一次性跑完：

- **M0 数据卫生、交易经济学与参考对账**：按客观元数据过滤人工/Bug/探针单（全量留痕）、区分实质胜率与保本微盈、拆分毛收益/手续费/资金费与等权 vs 名义加权拖累，并按 Perold (1988) 执行落差一对一对齐参考回测（将漏单机会成本与实盘已实现损益严格分开）。
- **M1–M6 六把核心诊断手术刀**：持仓极值四类死因分型（John Sweeney MAE/MFE）、海龟原生入场优势比（Curtis Faith E-Ratio）、盘中插针与离场后 `1h/4h/12h` 多视野走势审计、按域独立的 Wald-Wolfowitz 连亏聚簇与冷静期陷阱检验、反手双杀归因矩阵，以及带因果门禁与 Hanley-McNeil 95% 置信区间的 López de Prado Purged K-Fold 元标签线索体检。
- **M7 最差周期与市场状态切片**：按月/周/季排序 Top-N 最差周期并叠加盘面涨跌、振幅与 Kaufman 趋势效率（ER），可选启用严格零前瞻 `standard_v1` 衍生特征完成顺逆势与波动率分桶归因。

与同属 Field Lab 的 [**`overfit-guard`**](https://github.com/liuyejinghong/overfit-guard) 组成完整闭环：
- **改策略之前 / 复盘实盘月亏 → `trade-autopsy`**：先剥离脏单、版本分叉与摩擦失血，分清不可避免的风格税与真实结构漏点；
- **改策略之后 → `overfit-guard`**：再对优化试验池做 6 层反过拟合与跨品种零重调测谎。

所有模块独立输出、**不合成总分**，每个维度附带原始文献出处、阈值口径与局限说明。

## 模块总览

| 模块 | 来源方法论 | 解决什么问题 |
| --- | --- | --- |
| **M0 卫生 / 经济学 / 对账** | Perold (1988) Implementation Shortfall | 剥离非策略脏单（保留损益账）、拆分保本微盈/摩擦反杀/名义加权拖累、一对一对账参考回测与执行落差 |
| **M1 持仓极值分型** | John Sweeney (1985/1996) MAE / MFE | 将亏单分为**开单即错、微盈反杀、插针误杀、过首盈摩擦**四类，附离场后反弹率与分位数 |
| **M2 原生入场优势比** | Curtis Faith (2007) E-Ratio | 屏蔽全部出场规则，单独检验入场信号在多时间窗内的原始与严格因果 ATR 归一化顺逆风优势 |
| **M3 插针与离场后走势** | 微观结构止损审计 | 核查锚点止损或 `stop_price` 亏单的当根收盘收回率与真破位多亏，并统计全亏单 `1h/4h/12h` 离场后走势 |
| **M4 连亏聚簇检验** | Wald & Wolfowitz (1940) Runs Test | 分域独立检验连亏聚集性（多域默认不拼接伪序列），对照连亏条件期望排查冷静期踏空陷阱 |
| **M5 反手双杀矩阵** | Post-Trade Attribution | 配对反手亏单与紧随反向新单，量化双杀率、合并净亏与 Top 互杀规则对 |
| **M6 元标签线索体检** | López de Prado (2018) & Hanley-McNeil (1982) | 严格因果门禁 + 样本量门槛 + Purged CV OOF AUC（95% CI）、Walk-Forward 降仓 vs 拦截诊断与 Purged MDA |
| **M7 最差周期与 Regime** | Kaufman (1995) Efficiency Ratio | Top-N 最差月/周/季及盘面 ER、可选严格因果 `standard_v1` 顺逆势与波动率分桶、Top-N 亏单明细 |

## 安装

需要 Python 3.11+（`tomllib`），**核心零第三方依赖**。原生支持 `.csv`、`.json`、`.jsonl`；输入 `.parquet` 时按需延迟导入可选依赖 `pyarrow`。

作为 Agent skill 安装（Antigravity / Claude Code）：

```bash
git clone https://github.com/liuyejinghong/trade-autopsy.git ~/field-lab/trade-autopsy
ln -s ~/field-lab/trade-autopsy ~/.gemini/config/skills/trade-autopsy
ln -s ~/field-lab/trade-autopsy ~/.claude/skills/trade-autopsy
```

## 快速上手

### 1. 回测亏损体检（内置 240 笔合成演示数据集）

```bash
python3 <skill-dir>/scripts/trade_autopsy.py \
  --config examples/trade-autopsy.toml \
  --json out/demo-autopsy.json \
  --markdown out/demo-autopsy.md
```

在仓库根目录直接运行时可将 `<skill-dir>/` 省略为 `scripts/trade_autopsy.py`。

### 2. 实盘亏损月尸检与参考回测对账

复制 [`examples/live-autopsy.toml`](examples/live-autopsy.toml)，填入实盘成交表、可选参考回测表、1m/1h K 线与 `[hygiene]` 排除规则后运行同一命令即可。

- 默认输出中文 Markdown 报告；加 `--lang en` 输出英文报告；
- `[inputs.*]` 内的相对数据路径以**配置文件所在目录**为基准，`--json` / `--markdown` / `--embed` 以当前工作目录为基准；
- `--embed page.html` 可将 JSON 安全替换进已有 HTML 的 `<script type="application/json" id="trade-autopsy-data">` 块；
- 全配置与统计口径严格 **fail-closed（v0.2.1 加固）**：未知键、非法类型、未声明的过滤字段或特征表未来泄露（`feature_ts > entry_ts`）均直接报错中止；M6 `gross_above_deadband` 严格剔除缺毛收益样本（不回落净收益）并分列请求/拟合/跳过折数；M2 与 M3 固定视野指标要求完整时间窗覆盖并单独统计右删失样本（`truncated_losers` / `censored_trades_by_horizon`）。

## 数学口径与文献

完整公式、零前瞻时间边界与文献出处见 [`references/formulas.md`](references/formulas.md)。

## 测试

```bash
python3 -m unittest discover -s tests -v
```

## 许可证

[MIT + NO CLAUDE License (MITNC-1.0)](./LICENSE)
