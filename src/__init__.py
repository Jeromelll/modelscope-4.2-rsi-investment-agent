"""魔搭 AI 公开赛 2027 · 课题 4.2 —— RSI 股票投研智能体（开源原型）。

模块划分：
- data        : point-in-time 行情快照（严格 as_of 截断 + 访问审计）
- features    : 确定性技术/相对强弱特征（无未来信息）
- llm         : OpenAI 兼容 LLM 客户端（本地 Ollama Qwen 免费 / ModelScope API-Inference 可选）
- tasks       : 标准化评测任务包 + 演化/验证/留出三窗口切分
- agent       : 股票专家 Agent（Skill + Memory 注入，结构化输出）
- verifier    : 确定性过程评分（数值核验、时效性、逻辑一致性）
- rsi         : 受控递归自我改进（候选提出 → 历史反馈 → 验证接纳/回滚 → 跨周期复用）
- backtest    : 客观回测与指标（方向准确率 / IC / RankIC / 夏普 / 最大回撤）
- reporting   : 实验报告生成
"""

__all__ = [
    "data",
    "features",
    "llm",
    "tasks",
    "agent",
    "verifier",
    "rsi",
    "backtest",
    "reporting",
]

__version__ = "0.1.0"
