# RSI 股票投研智能体（魔搭 AI 公开赛 2027 · 课题 4.2 原型）

> **仅用于学术科研与开源评测，不构成任何投资建议。**

[![Open in ModelScope](https://img.shields.io/badge/Open%20in-ModelScope-624AFF)](https://www.modelscope.cn/studios/Jeromelll/rsi-stock-investment-agent) [![GitHub](https://img.shields.io/badge/GitHub-modelscope--4.2--rsi--investment--agent-1c1d21?logo=github)](https://github.com/Jeromelll/modelscope-4.2-rsi-investment-agent)


面向「开放世界股票走势预测的投研智能体——递归自我改进与跨周期评测」的最小可运行原型：
**point-in-time 数据管线 → 标准化任务包 → 股票专家 Agent（Skill + 分层 Memory）→ 确定性过程评分 →
受控 RSI 演化（候选提出 / 验证门 / 接纳或回滚 / 跨周期复用）→ 留出窗口客观回测**。

- 参赛身份：个人（王兴佳，独立开发者），一人参赛。
- 零费用：行情取自公开免费接口，模型用本机开源 Qwen（Ollama），**不需要任何 API Key、不付费、不绑卡**。
- 规则与资格核验见 [`rules.md`](rules.md)。
- 开源仓库：[GitHub `Jeromelll/modelscope-4.2-rsi-investment-agent`](https://github.com/Jeromelll/modelscope-4.2-rsi-investment-agent) ｜ 魔搭创空间（静态 Demo）：[https://www.modelscope.cn/studios/Jeromelll/rsi-stock-investment-agent](https://www.modelscope.cn/studios/Jeromelll/rsi-stock-investment-agent)

## 1. 与课题 4.2 交付物的对应关系

| 课题 4.2 交付物 | 本仓库位置 | 状态 |
|---|---|---|
| 开放世界基准与数据管线（时间截点对齐、留出切分、零未来泄露） | `src/data.py` `src/tasks.py` `scripts/fetch_data.py` `tests/test_no_lookahead.py` | ✅ 已跑通（含「毒化未来」回归测试） |
| PIT 财报与公告接入（首次披露日口径、修订标记、缺失处理） | `src/fundamentals.py` `scripts/fetch_fundamentals.py` `tests/test_fundamentals_pit.py` `docs/EVAL_PROTOCOL.md` | ✅ 已跑通（24 只全覆盖，越界 0） |
| 客观回测与过程验证程序（指标核验、收益风险统计、显著性检验、单元测试） | `src/backtest.py` `src/verifier.py` `tests/` | ✅ 已跑通（38 项单测全绿） |
| 基线与 RSI 数字分身原型（≥3 个配置 + Qwen 基线，3 轮持久演化 + 消融 + 版本管理） | `src/agent.py` `src/rsi.py` `scripts/run_experiment.py` `versions/` | ✅ 已跑通（4 个 RSI 变体 + 3 个基线/对照） |
| 实验评估报告（方向准确率 / IC / RankIC / 夏普 / 最大回撤 / 显著性 / 风格切换 / Token / 退化案例） | `experiments/FULLPOOL_REPORT.md` `experiments/FULLPOOL_COMPARISON.md` `experiments/fullpool-*/REPORT.md` `experiments/EXPERIMENTS.md` | ✅ 已生成（见第 5 节） |
| 代码仓库与贡献规范（数据边界、评分协议、复现文档、依赖许可） | `README.md` `SUBMISSION.md` `rules.md` `docs/EVAL_PROTOCOL.md` `NOTICE` `LICENSE` `requirements.txt` `scripts/reproduce.sh` `SUBMISSION_MANIFEST.json` | ✅ |
| 同步开源至魔搭社区与 GitHub 并互附链接 | GitHub 仓库 + 魔搭创空间（静态 Demo） | ✅ 已发布（[GitHub](https://github.com/Jeromelll/modelscope-4.2-rsi-investment-agent) ｜ [ModelScope](https://www.modelscope.cn/studios/Jeromelll/rsi-stock-investment-agent)） |

## 2. 快速开始（复现）

依赖只有 `requests`（纯标准库 + requests，无 openai SDK、无深度学习框架）：

```bash
pip install -r requirements.txt

# 一键复现（推荐）：单测 38 项 + 规则基线 + 全池无财报 LLM + 全池注入 PIT 财报/公告 LLM
OFFLINE=1 bash scripts/reproduce.sh configs/pool.json

# 分步执行：
python3 scripts/fetch_data.py                 # 拉取公开行情（新浪免费接口，24 只 + 沪深300）
python3 scripts/fetch_fundamentals.py         # 拉取 PIT 财报与公告（东方财富 + 巨潮免费接口）
python3 -m pytest tests/ -q                   # 38 项单元测试
python3 scripts/run_experiment.py --config configs/pool.json --mode hybrid --model qwen2.5:0.5b \
  --step 10 --rounds 3 --with-fundamentals --run-id fullpool-fund --offline
python3 scripts/demo_predict.py --symbol sh600519 --as-of 2025-12-31 --mode rule --offline
```

LLM 后端是可切换的 OpenAI 兼容端点：

```bash
# 本机 Ollama（默认，免费）
python3 scripts/run_experiment.py --base-url http://127.0.0.1:11434/v1 --model qwen2.5:0.5b

# ModelScope API-Inference（官方参赛指南提供免费调用额度；Token 走环境变量，不入库）
export MODELSCOPE_API_KEY=...   # 账号 Access Token
python3 scripts/run_experiment.py --base-url https://api-inference.modelscope.cn/v1 --model Qwen/Qwen2.5-7B-Instruct
```

复算一致性：固定 `--seed`、`PYTHONHASHSEED=0`、温度 0，LLM 响应按 `sha256(model+messages)` 落盘缓存
（`experiments/llm_cache.jsonl` 随仓库提交，2.3MB，纯模型输出、无任何密钥），
同一配置重跑不重复推理，**没有 Ollama 也能逐位复算全部指标**。

## 3. 防前视泄露设计（硬门）

1. **唯一取数入口** `PITDataStore.get_bars(symbol, as_of, lookback)`：只返回 `date <= as_of` 的 K 线，越界抛 `LookaheadError`；
   每次读取写入 `access_log`，实验报告输出审计摘要（读取次数、越界次数）。
2. **不复权价计算特征与标签**：前复权价由未来的分红送转回溯调整得到，用它算历史特征会把未来公司行为泄漏进 `as_of` 之前的信息集；
   本仓库用**不复权**价计算特征与收益，另用**前复权因子**识别持仓窗口内的除权除息并剔除该样本。
3. **信号在收盘后生成、次一交易日开盘成交**，标签为 `open[t+1] → open[t+1+h]` 的超额收益，杜绝「用当日收盘价成交」。
4. **「毒化未来」回归测试**（`tests/test_no_lookahead.py`）：把 `as_of` 之后的行情改写成极端值，特征摘要、特征值与 Agent 预测必须完全不变。
5. **三窗口硬切分**：演化窗口（提出候选）→ 验证窗口（接纳/回滚）→ 留出测试窗口（只在最终评估读取，学习机制关闭）。
6. **过程评分确定性**：未来日期引用直接判 `leak_suspect` 并把该任务过程分归零；数值主张必须能在特征表中核验。

## 4. 受控 RSI 循环与消融

```
演化窗口执行 → 误差归因（特征-超额收益相关性 / 分市场状态准确率 / 条件桶胜率）
        ↓
候选提出：Skill 权重与市场状态门控（版本化） + 分层 Memory 卡片（按 regime 生效）
        ↓
验证窗口评估 → 验证门（综合分增益 ≥ 0.02，且方向准确率/最大回撤/过程分不越容忍线，未来信息引用 = 0）
        ↓
接纳并持久化（versions/ 落盘差异与指标） 或 回滚并记录原因
```

- 基线/对照：`rule_baseline`（纯规则，零 Token）、`llm_no_update`（Qwen 无更新基线）、
  `single_turn_reflection`（**仅单次任务内反思**，明确区别于 RSI）。
- RSI 变体（均跑 3 轮）：`rsi_full`（技能 + 记忆）、`rsi_no_memory`（去记忆演化）、`rsi_no_skill`（去技能更新）、
  `rsi_no_feedback`（去掉误差归因、仅随机扰动候选）。
- 决策公式固定：`z = w_skill·skill_score + w_llm·llm_score + memory_delta`，`|z| ≤ flat_threshold` 记观望；
  `w_skill=0.6, w_llm=0.4` 全程不变，留出窗口不做任何调参。

## 5. 实验记录

完整记录见 [`experiments/EXPERIMENTS.md`](experiments/EXPERIMENTS.md)、[`experiments/FULLPOOL_REPORT.md`](experiments/FULLPOOL_REPORT.md) 与 [`experiments/FULLPOOL_COMPARISON.md`](experiments/FULLPOOL_COMPARISON.md)。

### 5.1 全池阶段（24 只完整池，2025 留出窗口，555 有效样本）

| 配置 | 方向准确率 | 命中率 95%CI | RankIC | RankIC p | 夏普 | 最大回撤 | 过程分 | Token |
|---|---|---|---|---|---|---|---|---|
| rule_baseline（无财报，零 Token） | 55.49% | [51.0%, 60.0%] | +0.0492 | 0.416 | +1.21 | −17.36% | 0.979 | 0 |
| llm_no_update（无财报） | 50.00% | [45.2%, 54.8%] | +0.0058 | 0.921 | +0.43 | −12.57% | 0.914 | 206,848 |
| single_turn_reflection（无财报） | 43.76% | [39.2%, 48.3%] | +0.0311 | 0.605 | +1.91 | −11.21% | 0.908 | 470,385 |
| rsi_full（无财报，3 轮接纳 1 轮） | 54.28% | [50.0%, 58.6%] | −0.0547 | 0.298 | −0.43 | −13.58% | 0.894 | 371,909 |
| rsi_no_memory（无财报） | **58.57%** | [54.1%, 63.1%] | +0.0467 | 0.428 | **+3.24** | **−6.38%** | 0.951 | 339,831 |
| rsi_no_skill（无财报） | 47.65% | [43.3%, 52.0%] | −0.0474 | 0.445 | +1.02 | −13.55% | 0.867 | 236,190 |
| rsi_no_feedback（无财报） | 44.13% | [39.2%, 49.1%] | −0.0184 | 0.719 | +1.25 | −11.93% | 0.908 | 227,143 |
| llm_no_update（注入 PIT 财报/公告） | 52.21% | [47.5%, 56.9%] | −0.0401 | 0.438 | +1.62 | −10.26% | 0.916 | 353,522 |
| single_turn_reflection（有财报） | 45.22% | [40.7%, 49.8%] | +0.0699 | 0.244 | +2.11 | −10.17% | 0.908 | 768,513 |
| rsi_full（有财报，3 轮接纳 1 轮） | 52.43% | [47.5%, 57.4%] | −0.0066 | 0.890 | +1.39 | −10.07% | 0.922 | 523,876 |
| rsi_no_skill（有财报） | 49.04% | [44.7%, 53.3%] | −0.0732 | 0.224 | +0.60 | −13.59% | 0.866 | 379,520 |

- 结论：**全池所有配置 RankIC 均不显著**（p > 0.2）；方向命中率仅 `rule_baseline`（精确二项 p=0.019）与 `rsi_no_memory`（p=0.0003，过 Bonferroni）显著高于 50%；`single_turn_reflection` 与 `rsi_no_feedback` 显著低于 50%。
- 与 MVP（12 只）差异：MVP 正 RankIC（规则 0.094、Qwen 0.058、rsi_full 0.052）在全池被稀释至 0.049 / 0.006 / −0.055（无财报）与 −0.007（有财报）——小样本乐观，不外推。
- PIT 财报/公告：24 只全覆盖（财报 1,357 条、公告 11,382 条），越界读取 0；注入后 LLM 配置夏普与回撤改善，但 RankIC 未改善。
- 防前视：行情 PIT 读取 2,303 次 + 财报/公告读取 2,256 次，越界 0；`leak_suspect` 0；除权除息剔除 20 条。
- 复现：`OFFLINE=1 bash scripts/reproduce.sh configs/pool.json` 实测逐位一致（< 2 分钟，缓存命中）。

### 5.2 MVP 阶段（12 只，2025 留出窗口，277 有效样本）

| 配置 | 方向准确率 | IC | RankIC | 年化收益 | 夏普 | 最大回撤 | 过程分 | Token |
|---|---|---|---|---|---|---|---|---|
| rule_baseline（确定性规则，零 Token） | 57.40% | 0.0913 | 0.0938 | 68.36% | 1.76 | −12.48% | 0.7013 | 0 |
| llm_no_update（Qwen 无更新基线） | 52.73% | 0.0789 | 0.0575 | 56.51% | 0.97 | −10.42% | 0.8779 | 102,003 |
| single_turn_reflection（仅单任务反思） | 42.67% | 0.0642 | 0.0854 | 84.50% | 2.41 | −7.61% | 0.8572 | 231,576 |
| rsi_full（技能+记忆，3 轮接纳 1 轮） | 51.38% | 0.0813 | 0.0519 | 16.12% | 0.82 | **−6.24%** | 0.7858 | 191,197 |
| rsi_no_memory / rsi_no_skill（全回滚） | 52.73% | 0.0789 | 0.0575 | 56.51% | 0.97 | −10.42% | 0.8779 | 102,003 |
| rsi_no_feedback（无误差归因） | 45.21% | −0.0130 | 0.0037 | 79.20% | 2.21 | −8.46% | 0.8065 | 113,258 |

- MVP 阶段三次验证门校准（严格相对门 / 绝对底线门 / 逐日稳定性门）产物保留在 `experiments/mvp-qwen05b/`、`mvp-qwen05b-v2/`、`mvp-qwen05b-v3/`。

## 6. 目录结构

```
rules.md                    官方规则摘录 + 六条硬性资格核验 + 4.2 课题全文要点
README.md                   本文件（安装 / 复现 / 结论 / 目录结构 / Open in ModelScope 徽章）
SUBMISSION.md               提交包说明（交付物对照、复现步骤、待办）
SUBMISSION_MANIFEST.json    提交包清单（203 个文件 + sha256）
LICENSE / NOTICE            Apache-2.0（代码）+ CC BY 4.0（文档）+ 数据边界声明
docs/EVAL_PROTOCOL.md       数据边界、PIT 财报/公告规则、过程评分、验证门、显著性判定
configs/pool.json           24 只完整池 + 窗口 + 预算 + 验证门参数
configs/mvp_pool.json       12 只 MVP 池（阶段一对比用）
src/data.py                 PIT 行情仓库（新浪免费源 + 复权因子 + 访问审计）
src/features.py             确定性特征（动量/RSI/波动/均线偏离/相对强弱/市场状态）
src/fundamentals.py         PIT 财报与公告层（东方财富财报/业绩预告 + 巨潮公告；首次披露日口径）
src/llm.py                  OpenAI 兼容客户端（Ollama 免费 / ModelScope API-Inference 可选）+ 落盘缓存
src/tasks.py                标准化任务包、三窗口切分、开盘价结算标签、财报/事件特征
src/agent.py                股票专家 Agent（Skill/Memory 注入、结构化输出、单任务内反思对照）
src/verifier.py             确定性过程评分（时效性 / 数值核验 / 逻辑一致性 / 引用存在性）
src/rsi.py                  受控 RSI 循环、候选提出、验证门、版本化与消融变体
src/backtest.py             方向准确率 / IC / RankIC / 夏普 / 最大回撤 / 换手 / 切片统计 / 显著性检验
src/reporting.py            实验报告（Markdown）与离线演示页（HTML+内联 SVG）
scripts/fetch_data.py       拉取公开行情与复权因子
scripts/fetch_fundamentals.py 拉取 PIT 财报与公告缓存
scripts/run_experiment.py   端到端实验入口
scripts/demo_predict.py     单任务预测演示（特征 → 技能/记忆 → 预测 → 过程评分）
scripts/reproduce.sh        一键复现（38 项单测 + 规则基线 + 两套全池 LLM 实验）
scripts/compare_runs.py     多运行结果对比（MVP vs 全池、有/无财报）
scripts/build_studio_demo.py 生成魔搭创空间静态 Demo（studio/）
scripts/build_manifest.py   生成提交包清单（sha256）
studio/                     魔搭创空间静态演示页（index.html + README.md）
tests/                      38 项单元测试（防前视、PIT 财报、特征、过程评分、回测、验证门、显著性）
data/cache/                 公开行情（24 只 + 沪深300）、PIT 财报（1,357 条）、公告（11,382 条）缓存
experiments/                实验报告与产物（FULLPOOL_REPORT.md、fullpool-*、mvp-*、llm_cache.jsonl）
versions/                   RSI 版本差异与接纳/回滚决策日志（rsi_journal.jsonl）
```

## 7. 发布状态与后续事项

1. **已公开发布（2026-12-25）**：
   - GitHub 公开仓库：https://github.com/Jeromelll/modelscope-4.2-rsi-investment-agent
   - 魔搭社区创空间（静态演示页）：https://www.modelscope.cn/studios/Jeromelll/rsi-stock-investment-agent
   - 两处互附链接；原创代码 Apache-2.0，文档与评测规范 CC BY 4.0，第三方公开数据遵循原许可。
2. **ModelScope API-Inference**：免费额度需绑定阿里云账号（403 `Please bind your Alibaba Cloud account before use.`），
   未绑定、未绕过；全部实验使用本机 Ollama `qwen2.5:0.5b`（免费、无需 Key、离线可复现）。
3. **下一阶段**：
   - 接入全文新闻舆情（当前仅公告事件 + 财报摘要；东方财富新闻搜索无历史日期过滤，免费历史新闻源待补）；
   - 拉长留出窗口 / 滚动多窗口复核显著性（当前 24 个调仓日只够识别 |RankIC| ≳ 0.12 的效应）；
   - 港美股迁移与更大 Qwen（7B 级）对照。
4. **总决赛答辩形式**官方尚未公布（是否线下/是否出镜），届时再核。

> 仅用于学术科研与开源评测，不构成任何投资建议。
