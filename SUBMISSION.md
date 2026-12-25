# 提交包说明（课题 4.2 · RSI 股票投研智能体）

*最后更新：2026-12-25 · 对应魔搭 AI 公开赛 2027 课题 4.2「面向开放世界股票走势预测的投研智能体——递归自我改进与跨周期评测」*

> **仅用于学术科研与开源评测，不构成任何投资建议。**
>
> **已公开发布（2026-12-25）**：
> GitHub 仓库：https://github.com/Jeromelll/modelscope-4.2-rsi-investment-agent ｜ 魔搭创空间（静态 Demo）：https://www.modelscope.cn/studios/Jeromelll/rsi-stock-investment-agent

## 1. 提交包内容

| 交付物（课题 4.2 要求） | 位置 | 状态 |
|---|---|---|
| 开放世界基准与数据管线（时间截点对齐、留出切分、零未来泄露） | `src/data.py` `src/tasks.py` `scripts/fetch_data.py` `tests/test_no_lookahead.py` | ✅ |
| PIT 财报与公告接入（首次披露日口径、缺失处理、修订标记） | `src/fundamentals.py` `scripts/fetch_fundamentals.py` `tests/test_fundamentals_pit.py` `docs/EVAL_PROTOCOL.md` §1.2 | ✅ |
| 客观回测与过程验证程序（数值核验、收益风险统计、显著性、单元测试） | `src/backtest.py` `src/verifier.py` `tests/`（38 项单测） | ✅ |
| 基线与 RSI 数字分身原型（Qwen2.5-0.5B + 规则基线 + 4 个消融变体，3 轮持久演化） | `src/agent.py` `src/rsi.py` `scripts/run_experiment.py` `versions/` | ✅ |
| 实验评估报告（全池 + MVP 对比、方向准确率/IC/RankIC/夏普/最大回撤/显著性/风格切换/成本） | `experiments/FULLPOOL_REPORT.md`、`experiments/fullpool-*/REPORT.md`、`experiments/FULLPOOL_COMPARISON.md` | ✅ |
| 交互演示 | `experiments/fullpool-fund/demo.html`（单文件离线）、`scripts/demo_predict.py`（单任务预测） | ✅ |
| 复现说明与依赖 | `README.md` §2、`docs/EVAL_PROTOCOL.md`、`scripts/reproduce.sh`、`requirements.txt` | ✅ |
| 许可与数据边界 | `LICENSE`（Apache-2.0）、`NOTICE`（文档 CC BY 4.0 + 数据边界）、`rules.md` | ✅ |
| 提交包完整性清单 | `SUBMISSION_MANIFEST.json`（198 个文件 + sha256） | ✅ |
| 同步开源至魔搭社区与 GitHub 并互附链接 | GitHub + 魔搭创空间 | ✅ 已发布（[GitHub](https://github.com/Jeromelll/modelscope-4.2-rsi-investment-agent) ｜ [ModelScope](https://www.modelscope.cn/studios/Jeromelll/rsi-stock-investment-agent)） |

## 2. 一键复现

```bash
pip install -r requirements.txt
OFFLINE=1 bash scripts/reproduce.sh configs/pool.json
# 联网重新拉数据（可选）：
bash scripts/reproduce.sh configs/pool.json
```

`reproduce.sh` 依次执行：单元测试（38 项）→ 规则基线（零 Token）→ 全池无财报 LLM 实验 → 全池注入 PIT 财报/公告 LLM 实验。
2026-12-25 实测：`repro-qwen05b-pool` 与 `fullpool-baseline`、`repro-fund-pool` 与 `fullpool-fund`
全部指标逐字段一致（逐位复算通过；`experiments/llm_cache.jsonl` 随包提交，无需 Ollama 也可复算）。

## 3. 实验结论摘要（详见 `experiments/FULLPOOL_REPORT.md`）

- 全池 24 只 / 3 板块、留出窗口 2025 全年 555 个有效样本：**所有配置 RankIC 均不显著**（t 检验 p > 0.2）。
- 规则基线方向命中率 55.49%（95%CI [51.0%, 60.0%]，精确二项 p = 0.019）；`rsi_no_memory` 58.57%（p = 0.0003，过 Bonferroni 校正）。
- MVP（12 只）的正 RankIC 在全池被稀释，全池不显著——如实记录，不外推。
- PIT 财报/公告注入后 LLM 配置夏普与回撤改善（0.43→1.62；−12.6%→−10.3%），但 RankIC 未改善。
- 防前视：PIT 读取 2,303 次（行情）+ 2,256 次（财报/公告），**越界 0**；`leak_suspect` 0；除权除息剔除 20 条。
- 成本：全程本地 Ollama Qwen2.5-0.5B，**零 API 费用**；全池单轮约 25 分钟（有缓存后 < 2 分钟）。

## 4. 目录结构

```
rules.md / README.md / SUBMISSION.md / LICENSE / NOTICE / requirements.txt / SUBMISSION_MANIFEST.json
configs/        pool.json（24 只完整池）· mvp_pool.json（12 只 MVP 池）
src/            data.py features.py fundamentals.py llm.py tasks.py agent.py verifier.py rsi.py backtest.py reporting.py
scripts/        fetch_data.py fetch_fundamentals.py run_experiment.py demo_predict.py reproduce.sh compare_runs.py build_manifest.py
tests/          38 项单元测试（防前视、PIT 财报、特征、过程评分、回测、验证门、显著性）
data/cache/     公开行情（24 只 + 沪深300，不复权 + 前复权因子）、PIT 财报（1,357 条）、公告（11,382 条）
experiments/    fullpool-baseline/ · fullpool-fund/ · mvp-qwen05b-v3/（MVP）· FULLPOOL_REPORT.md · FULLPOOL_COMPARISON.md · EXPERIMENTS.md · llm_cache.jsonl
versions/       RSI 各变体最终技能/记忆版本 + 每轮接纳/回滚日志 rsi_journal.jsonl
docs/           EVAL_PROTOCOL.md（数据边界、PIT 规则、过程评分、验证门、显著性判定）
```

## 5. 未决事项

1. **已公开发布**：GitHub + 魔搭创空间双平台建仓、推送、互附链接（2026-12-25）。
2. **ModelScope API-Inference**：免费额度需绑定阿里云账号（403），未绑定未绕过；如需更大 Qwen 需先绑定阿里云。
3. **下一阶段**：全文新闻舆情与北向/龙虎榜等资金面；更长留出窗口与滚动多窗口显著性复核；港股/美股迁移。
