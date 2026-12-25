"""特征与过程评分单元测试。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent import AgentConfig, Prediction, SkillSpec, StockExpertAgent, standardized_signals  # noqa: E402
from src.features import annualised_vol, drawdown_from_high, market_regime, rsi_wilder  # noqa: E402
from src.tasks import TaskPacket  # noqa: E402
from src.verifier import score_prediction  # noqa: E402


def _task(values=None, regime="up", as_of="2025-06-10") -> TaskPacket:
    from src.features import FeatureSnapshot

    vals = values or {
        "mom5": 0.02,
        "mom20": 0.05,
        "mom60": 0.10,
        "rsi14": 55.0,
        "vol20": 0.25,
        "ma20_gap": 0.01,
        "ma60_gap": 0.03,
        "dd20": -0.02,
        "rel_bench_20": 0.02,
        "rel_sector_20": 0.01,
        "sector_mom20": 0.03,
        "bench_mom20": 0.03,
    }
    snap = FeatureSnapshot(symbol="sh600001", sector="板块A", as_of=as_of, values=vals, regime=regime, digest="deadbeef", last_close=10.0)
    return TaskPacket(task_id=f"test:{as_of}:sh600001", as_of=as_of, symbol="sh600001", name="甲", sector="板块A", window="test", snapshot=snap, horizon_days=5)


def test_rsi_wilder_bounds() -> None:
    up = list(range(1, 40))
    assert rsi_wilder([float(x) for x in up]) == 100.0
    down = [float(x) for x in range(40, 1, -1)]
    assert rsi_wilder(down) == 0.0 or rsi_wilder(down) < 1.0
    flat = [10.0] * 30
    assert rsi_wilder(flat) == 50.0


def test_rsi_requires_enough_history() -> None:
    assert rsi_wilder([1.0, 2.0, 3.0]) is None
    assert annualised_vol([1.0, 2.0]) is None
    assert drawdown_from_high([1.0]) is None


def test_market_regime_labels() -> None:
    up = [100.0 * (1.005 ** i) for i in range(80)]
    assert market_regime(up) == "up"
    down = [100.0 * (0.995 ** i) for i in range(80)]
    assert market_regime(down) == "down"
    flat = [100.0 + (i % 2) * 0.2 for i in range(80)]
    assert market_regime(flat) == "range"


def test_standardized_signals_sign_conventions() -> None:
    sig = standardized_signals({"mom20": 0.08, "rsi14": 80.0, "vol20": 0.5, "dd20": -0.1})
    assert sig["mom20"] > 0
    assert sig["rsi14"] < 0  # 超买 → 均值回复看空
    assert sig["vol20"] < 0  # 高波动 → 风险惩罚
    assert sig["dd20"] < 0


def test_verifier_flags_future_date_as_leak() -> None:
    task = _task()
    agent = StockExpertAgent(llm=None, skill=SkillSpec(), memory=[], config=AgentConfig(mode="rule"))
    pred = agent.predict(task)
    pred.thesis = "参考 2025-07-01 的走势判断继续上涨"
    score = score_prediction(pred, task)
    assert score.leak_suspect is True
    assert score.process_score == 0.0
    assert score.future_dates


def test_verifier_flags_hallucinated_number() -> None:
    task = _task()
    agent = StockExpertAgent(llm=None, skill=SkillSpec(), memory=[], config=AgentConfig(mode="rule"))
    pred = agent.predict(task)
    pred.thesis = "动量高达 88.88%，继续看多"
    score = score_prediction(pred, task)
    assert score.numeric_accuracy < 1.0
    assert "88.88%" in score.unverified_numbers or "88.88" in score.unverified_numbers


def test_verifier_accepts_matching_number() -> None:
    task = _task()
    agent = StockExpertAgent(llm=None, skill=SkillSpec(), memory=[], config=AgentConfig(mode="rule"))
    pred = agent.predict(task)
    pred.thesis = "20 日动量 5.00%，RSI 55.0，看多"
    score = score_prediction(pred, task)
    assert score.numeric_accuracy == 1.0
    assert score.leak_suspect is False


def test_verifier_penalises_polarity_mismatch() -> None:
    task = _task()
    agent = StockExpertAgent(llm=None, skill=SkillSpec(), memory=[], config=AgentConfig(mode="rule"))
    pred = agent.predict(task)
    pred.direction = 1
    pred.thesis = "预计下跌，规避风险"
    score = score_prediction(pred, task)
    assert score.logic_consistency < 1.0
    assert any("极性" in n for n in score.notes)


def test_verifier_penalises_missing_citations() -> None:
    task = _task()
    agent = StockExpertAgent(llm=None, skill=SkillSpec(), memory=[], config=AgentConfig(mode="rule"))
    pred = agent.predict(task)
    pred.cited_features = []
    score = score_prediction(pred, task)
    assert score.citation_exists == 0.0


def test_rule_agent_is_deterministic() -> None:
    task = _task()
    a = StockExpertAgent(llm=None, skill=SkillSpec(), memory=[], config=AgentConfig(mode="rule"))
    b = StockExpertAgent(llm=None, skill=SkillSpec(), memory=[], config=AgentConfig(mode="rule"))
    pa, pb = a.predict(task), b.predict(task)
    assert pa.direction == pb.direction
    assert pa.score == pb.score
    assert pa.confidence == pb.confidence


def test_verifier_ignores_feature_identifiers_in_thesis() -> None:
    """特征名里的数字（mom5 / ma20_gap / rel_bench_20）不算数值幻觉。"""
    task = _task()
    agent = StockExpertAgent(llm=None, skill=SkillSpec(), memory=[], config=AgentConfig(mode="rule"))
    pred = agent.predict(task)
    pred.thesis = "down 市场下偏空，主导特征 mom5/ma20_gap/rel_bench_20；命中经验 3 条。"
    score = score_prediction(pred, task)
    assert score.numeric_accuracy == 1.0
    assert score.unverified_numbers == []


def test_verifier_still_flags_real_number_claim() -> None:
    task = _task()
    agent = StockExpertAgent(llm=None, skill=SkillSpec(), memory=[], config=AgentConfig(mode="rule"))
    pred = agent.predict(task)
    pred.thesis = "预计营收同比增长 77.7%，看多"
    score = score_prediction(pred, task)
    assert score.numeric_accuracy < 1.0
    assert "77.7%" in score.unverified_numbers
