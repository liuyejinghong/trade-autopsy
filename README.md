# trade-autopsy

> 实战工坊 / [Field Lab](https://github.com/liuyejinghong/field-lab) 的一部分：在真实项目里做出来、持续打磨的 AI Agent 工具。

在改动任何策略规则或参数之前，先给全部亏损交易做一次 **6 模块量化病因体检**。输入历史成交记录、可选细粒度/决策周期 K 线和开仓前特征表，一次性跑完持仓极值四类死因分型（MAE/MFE）、海龟原生入场优势比（Edge Ratio）、盘中插针扫损审计、Wald-Wolfowitz 连亏聚簇与冷静期陷阱检验、反手双杀归因矩阵，以及 López de Prado 防泄露 Purged K-Fold 元标签特征体检与多域同向复现。

与同属 Field Lab 的 [**`overfit-guard`**](https://github.com/liuyejinghong/overfit-guard) 组成完整的量化研究闭环：
- **改策略之前 → `trade-autopsy`**：先查清钱到底亏在哪、哪些是不可避免的试错成本、哪些是真漏点、该降仓还是该拦截；
- **改策略之后 → `overfit-guard`**：再对优化后的试验池做 6 层反过拟合与跨品种零重调测谎。

工具不输出单一总分；每个模块都附带原始文献出处、阈值说明与适用局限，方便人按维度独立判断。

## 六把体检手术刀

| 模块 | 来源方法论 | 解决什么问题 | 核心产出 |
| --- | --- | --- | --- |
| **M1 持仓极值分型** | John Sweeney (1985) MAE / MFE | 把全部亏单按持仓中途极值拆成**开单即错、微盈反杀、插针误杀、过首盈摩擦**四类 | 4 类亏损占比、分规则拆分、离场后顺向反弹率、盈亏单 MAE/MFE 分位数 |
| **M2 原生入场优势比** | Curtis Faith (2007) E-Ratio | 拿掉全部止盈止损，单独照出各规则开单时机本身是顺风（`>1.0`）还是逆风（`<1.0`） | 多时间窗原始 & ATR 归一化 E-Ratio、原生逆风规则清单 |
| **M3 插针扫损审计** | 微观结构止损收回审计 | 核查盘中打掉止损线后当根大周期 K 线是否收回，并量化“救回插针 vs 真破位多亏”的净账 | 收盘收回率、收回后达首盈率、真破位等收盘多亏幅度、固定缓冲救回率 |
| **M4 连亏聚簇检验** | Wald & Wolfowitz (1940) Runs Test | 检验连亏到底是行情黏性聚集还是随机事件，防止盲加“连亏停手冷静期”踏空大反弹 | 精确游程 `z/p` 值、lag-1 自相关、连亏 `0/1/2/3+` 与滚动窗口条件期望、`cooldown_likely_harmful` 标记 |
| **M5 反手双杀矩阵** | 交易后归因 Post-Trade Attribution | 把反手割肉亏单与紧随其后的反向新单配对，算清“旧单亏 + 新单也亏”的双杀率 | 反手亏单占比、未达首盈占比、双杀率、合并净亏与 Top 互杀规则对 |
| **M6 元标签特征体检** | López de Prado (2018) Ch. 3/7/8 | 用严格零泄露 Purged & Embargoed K-Fold 测算开仓前可预测性上限，区分“降仓”与“禁开” | OOF AUC、Walk-Forward 最差 20% 收益与动作建议、SFI、Purged MDA 与跨域同向复现特征 |

## 安装

需要 Python 3.11+（`tomllib`），**核心零第三方依赖**。原生支持 `.csv`、`.json`、`.jsonl`；输入 `.parquet` 时按需延迟导入可选依赖 `pyarrow`。

作为 Agent skill 安装（Antigravity / Claude Code）：

```bash
git clone https://github.com/liuyejinghong/trade-autopsy.git ~/field-lab/trade-autopsy
ln -s ~/field-lab/trade-autopsy ~/.gemini/config/skills/trade-autopsy
ln -s ~/field-lab/trade-autopsy ~/.claude/skills/trade-autopsy
```

然后直接说：“用 trade-autopsy 给这批交易记录做一次 6 模块亏损体检。”

## 开箱运行示例

仓库内置了一份完全合成的演示数据集（`examples/data/`，240 笔交易 + 细粒度/小时 K 线 + 特征表），clone 后一条命令即可体验全部 6 个模块：

```bash
python3 scripts/trade_autopsy.py \
  --config examples/trade-autopsy.toml \
  --json out/demo-autopsy.json \
  --markdown out/demo-autopsy.md
```

- 默认输出中文 Markdown 报告；加 `--lang en` 可输出英文报告。
- 只写 `--json` 或 `--markdown` 均可；都不传时向终端输出严格 RFC 8259 JSON。
- `--embed page.html` 可将 JSON 安全替换进已有 HTML 的 `<script type="application/json" id="trade-autopsy-data">` 块。
- 配置严格 **fail-closed**：未知键名、非法类型或特征表出现未来信息泄露（`feature_ts > entry_ts`）都会直接报错中止。

## 配置

复制 [`examples/trade-autopsy.toml`](examples/trade-autopsy.toml) 修改。除 `[inputs.trades]` 外其余输入段均按需可选，未提供时对应模块报告 `unavailable`，不伪造零值：

| 配置段 | 内容 |
| --- | --- |
| `[project]` | 项目名与简要说明 |
| `[inputs.trades]` | 必填：平仓交易周期表（支持自定义列名与 `decimal`/`percent` 口径） |
| `[inputs.ohlcv_fine]` | 可选：细粒度 K 线表（解锁精确 M1 MAE/MFE、M2 Edge Ratio 与离场后反弹统计） |
| `[inputs.ohlcv_anchor]` | 可选：决策大周期 K 线表（显式声明 `ts_convention = "bar_open" \| "bar_close"`，解锁 M3 插针收回与 M2 ATR 归一化） |
| `[inputs.features]` | 可选：开仓前特征表（支持 `feature_ts_col` 零前视硬校验与 `feature_groups` 分组检验，解锁 M6） |
| `[analysis]` | 死区、MAE/MFE 分型门槛、时间窗、反手间隔、Purged K-Fold 折数与隔离带比例等 |
| `[thresholds]` | 各模块参考提示阈值（均透明可配，不合成总分） |

## 数学口径与文献

完整公式、实现防护与 6 篇原始文献出处见 [`references/formulas.md`](references/formulas.md)。

## 测试

```bash
python3 -m unittest discover -s tests -v
```

## 许可证

MIT
