# 综合赔率复刻：本机运行手册

面向「已在本机有 `data/compass.db`、想自己跑出真实覆盖率与读数」的场景。
全程只读库、只写研究产物，**不改 `config.json`、不改 schema、不改回测口径、不联网**（`compass update` 除外，它抓的是原有公开源）。

---

## 1. 安装与数据准备

```bash
# 1) 安装（Python 3.12+）
python -m pip install -e .

# 2) 确认库在默认位置，或后续命令用 --db 指定
python -m compass data status

# 3) 若库还是空的：先抓原有公开源（这一步需要网络，且是项目原有链路）
python -m compass update
```

`research --what odds` 依赖回测面板，面板依赖 `sw_monthly`。**空库会报「申万月度数据为空」**——这是数据没准备好，不是复刻脚本的问题。

---

## 2. 检查 A 类数据覆盖率（库内已有）

```bash
python -m compass research --what odds-data --check --out-dir 文档/研究/odds_data
```

- 只读 `observations`，**不会建库/迁移**；
- 检查 `cn10y`、`margin_balance`、`guarantee_ratio` 三类 A 类序列的行数、月数、首末日期、区间内覆盖率、2005 起覆盖率；
- 产物：`文档/研究/odds_data/odds_data.md`、`odds_data.json`。

库不在默认位置时：

```bash
python -m compass --db /绝对路径/compass.db research --what odds-data --check --out-dir 文档/研究/odds_data
```

---

## 3. 生成空 CSV 模板

```bash
python -m compass research --what odds-data --template-dir 数据模板/综合赔率
```

生成 13 个序列模板 + 1 个 `_序列规格.csv`。**模板只有表头与单位说明，没有一行数据**。

填写规则（模板注释里也写了）：

| 规则 | 说明 |
|---|---|
| 列 | `date,value`；`gdp_yoy.csv` 额外必须带 `release_date` |
| 日期 | `YYYY-MM-DD`，无法解析会直接报错并给出行号 |
| 空值 | **留空**，导入后是 NaN；**不要填 0**（填 0 会被当成真实观测） |
| 重复日期 | 保留最后一条，并给出警告 |
| 非数值 | 按缺失处理并警告（不静默变 0） |
| 注释 | 以 `#` 开头的行会被跳过，可以保留说明 |

> 模板目录建议**不要提交**到仓库（数据可能涉及授权）。放在仓库外或用本地 ignore。

---

## 4. 补数口径：哪些必须 WIND，哪些只能从今天积累

| 序列（模板名） | 类别 | 口径要求 | 说明 |
|---|---|---|---|
| `pe_all_a.csv` | B | **严格复刻必须万得全A P/E-TTM** | 中证全指 `000985` 可作近似，但要在结论里注明口径差异；**不得用沪深300 顶替** |
| `gdp_yoy.csv` | B | 统计局季度名义 GDP 同比 | **必须带 `release_date`**（初值发布日）；缺发布日按不可用处理 |
| `total_mcap.csv` | B | 全A 总市值（现价，与 GDP 同口径） | 交易所月报含限售市值，需先定口径 |
| `dy_all_a.csv` | B | 全A 近 12 个月股息率 | 中证全指股息率可用，需与 10Y 同为百分数 |
| `turnover.csv` | B | 全A 成交额 / 自由流通市值 | 交易所月报可回溯 |
| `fund_issuance.csv` | B | 新成立基金发行份额（月度） | 按当期成立统计并保留已清盘，避免幸存者偏差 |
| `equity_ret_all_a.csv` | B | 全A 指数日收益率（小数） | 沪深300 属代理；导入后按月复利 |
| `bond_ret.csv` | B | 债券指数日收益率（小数） | 中债总财富/中证全债；**不得用国债收益率变动顶替** |
| `index_drawdown.csv` | B | 全A 指数距 52 周高点回撤（负值） | 可由指数日线自算：`close / 滚动252日最高 − 1`，可回补 |
| `pb_median.csv` | **C** | 全市场个股 PB 中位数 | **历史不可回补，只能从今天逐日积累** |
| `broken_net.csv` | **C** | PB<1 个股数 / 全部A股数 | 同上 |
| `breadth_pct.csv` | **C** | 上涨家数占比（或原文宽度原值） | 同上 |
| `concentration.csv` | **C** | 成交额向头部集中度 | 同上；原文未给公式，需先定口径 |

A 类（`cn10y`、`margin_balance`、`guarantee_ratio`）已在库里，不需要模板；若你有更权威口径，也可以按同名 CSV 覆盖（会被当作「CSV 提供」并打标）。

---

## 5. 导入校验

```bash
python -m compass research --what odds-data \
  --input-dir 数据模板/综合赔率 \
  --check \
  --out-dir 文档/研究/odds_data
```

- 会逐项校验列名、日期、数值；结构性错误（缺列、日期不可解析）直接报错并停止；
- 值层面的问题（空值、非数值、重复日期）给警告，**空值保持 NaN**；
- GDP 若 `release_date` 列存在但全空 → 该序列按「不可用」处理并在报告里写明原因；
- 输出里会给出「按当前可得输入，14 项指标哪些可算」。

---

## 6. 测算

```bash
# 默认口径：point-in-time（唯一可用于评估）
python -m compass research --what odds --data-dir 数据模板/综合赔率

# 只在需要核对原文全样本阈值时执行（产物单独标注“含前视偏差”）
python -m compass research --what odds --data-dir 数据模板/综合赔率 --mode article_replication
```

- `--data-dir` 会把 CSV 与库内数据**合并**后再算；严格口径不变：缺项 NaN、不归一化、默认 PIT；
- 合并规则：GDP 按 `release_date` 对齐；其余按保守滞后（两融/快照 1 天、月报 35 天、基金发行 60 天）推迟可用日再 asof 到月末；
- 产物：`文档/研究/odds_research.md`、`文档/研究/odds_research.json`。

---

## 7. 输出文件一览

| 文件 | 内容 |
|---|---|
| `文档/研究/odds_data/odds_data.md` | A 类覆盖率表、指标可用性、缺失清单、CSV 导入结果与警告 |
| `文档/研究/odds_data/odds_data.json` | 同上，机器可读 |
| `文档/研究/odds_research.md` | 14 项规格与覆盖表、维度状态、前视审计、PIT 阈值与分区统计、参数敏感性 |
| `文档/研究/odds_research.json` | 同上 + `coverage`、`evaluation_window`、`thresholds`、`sensitivity` |

`--json` 可把 `odds-data` 的结果直接打到标准输出（便于贴回）。

---

## 8. 需要贴回来的字段

按顺序贴这些就能判断覆盖率与能不能评估：

1. **控制台输出**：`data status` 一行摘要 + `research --what odds-data --check` 的 A 类覆盖率表；
2. **`odds_data.md` 第 2 节**「指标可用性」表（14 行的 可算/缺失）；
3. **`odds_research.md` 第 1 节**「14 项细分指标规格与覆盖」整表（有效月/覆盖率/首末有效/缺失区间）；
4. **`odds_research.md` 第 3 节**「维度状态」表（可得腿、有效月、覆盖、首末有效）；
5. **`odds_research.md` 第 5 节**「阈值（时点可用口径）」小节，或它写的「样本不足/合成不可用」提示；
6. **`odds_research.json`** 里的 `coverage` 与 `evaluation_window` 两个对象（可直接复制）。

若要核对原文差异，再额外贴 `--mode article_replication` 产物的「附录：原文口径基线」一节。

---

## 9. 常见报错与处理

| 现象 | 原因 | 处理 |
|---|---|---|
| `[面板] 申万月度数据为空` | 库空或没抓申万月度 | 先 `python -m compass update` |
| `缺少必需列 ['date']` | CSV 表头不对 | 用模板重新生成，不要改列名 |
| `第 N 行：日期无法解析` | 日期格式不是 `YYYY-MM-DD` | 修正该行 |
| `CSV 有值但缺 release_date` | GDP 没填发布日 | 补 `release_date`；不允许按所属期回填 |
| `合成覆盖率 20%` 且指标可用很少 | 正常：仓库只有两融两项是原文口径 | 按第 4 节补数 |
| `b1_erp_spread` 仍缺失 | 已有 PE 但样本不足 84 个月剔趋势 + 36 个月扩展窗口 | 补更长历史，或接受该维度不可用 |
| 覆盖率 100% 但读数异常 | 检查是否把单位填错（如百分比填成小数） | 对照 `_序列规格.csv` 的 unit 列 |

---

## 10. 边界（必须遵守）

- 只读数据库：`odds-data` 不建库、不迁移、不写 `observations`；
- 不填假数据、不把缺失填 0、不用代理冒名（沪深300 不能冒充全A）；
- 默认只算 point-in-time；全样本 P25/P75 只在 `--mode article_replication` 出现，且不得用于评估/选参；
- 任何进入正式配置的结论都必须另行评审，本文档不涉及。
