---
license: apache-2.0
deployspec:
  entry_file: index.html
tags:
- 金融
- Agent
- RSI
- 股票投研
- 开源评测
---

# RSI 股票投研智能体 · 魔搭 AI 公开赛 2027 课题 4.2

> 仅用于学术科研与开源评测，不构成任何投资建议。

面向「开放世界股票走势预测的投研智能体——递归自我改进与跨周期评测」的开源原型：
**PIT 数据管线（行情 + 财报 + 公告）→ 股票专家 Agent（Skill + 分层 Memory）→ 确定性过程评分 → 受控 RSI（候选提出/验证门/接纳回滚/版本留痕）→ 留出窗口客观回测**。

- **代码仓库（GitHub）**：https://github.com/Jeromelll/modelscope-4.2-rsi-investment-agent
- **实验结论**：全池 24 只 / 555 有效样本上所有配置 RankIC 均不显著（p &gt; 0.2）；`rule_baseline` 方向命中率 55.49%（精确二项 p=0.019），`rsi_no_memory` 58.57%（p=0.0003）；MVP 正 RankIC 在全池被稀释，如实记录。
- **复现**：`OFFLINE=1 bash scripts/reproduce.sh configs/pool.json`（38 项单测 + 规则基线 + 两套全池 LLM 实验，缓存命中 &lt;2 分钟，逐位一致）。
- **许可**：原创代码 Apache-2.0；文档与评测规范 CC BY 4.0；第三方公开数据遵循原许可。
- **免责声明**：仅用于学术科研与开源评测，不构成任何投资建议。

本创空间为静态演示页（`index.html`），展示全池实验结果、净值曲线、RSI 验证门决策与预测样例。
