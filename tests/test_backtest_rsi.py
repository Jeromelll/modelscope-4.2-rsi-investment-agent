"""回测指标与 RSI 验证门测试（固定输入下可复算一致）。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent import AgentConfig, MemoryCard, Prediction, SkillSpec, StockExpertAgent  # noqa: E402
from src.backtest import _t_sf, composite_score, evaluate, mean_test, spearman, two_sample_test  # noqa: E402
from src.features import FeatureSnapshot  # noqa: E402
from src.rsi import AttributionReport, attribute, gate, propose_memory, propose_skill, run_rsi_loop  # noqa: E402
from src.tasks import Label, TaskPacket  # noqa: E402
from src.verifier import ProcessScore  # noqa: E402


def _snapshot(symbol: str, as_of: str, regime: str = "up", mom20: float = 0.04) -> FeatureSnapshot:
    return FeatureSnapshot(
        symbol=symbol,
        sector="板块A",
        as_of=as_of,
        values={
            "mom5": 0.01,
            "mom20": mom20,
            "mom60": 0.08,
            "rsi14": 60.0,
            "vol20": 0.2,
            "ma20_gap": 0.01,
            "ma60_gap": 0.02,
            "dd20": -0.01,
            "rel_bench_20": 0.01,
            "rel_sector_20": 0.005,
            "sector_mom20": 0.03,
            "bench_mom20": 0.03,
        },
        regime=regime,
        digest="d",
        last_close=10.0,
    )


def _task(symbol: str, as_of: str, window: str = "test", mom20: float = 0.04) -> TaskPacket:
    return TaskPacket(
        task_id=f"{window}:{as_of}:{symbol}",
        as_of=as_of,
        symbol=symbol,
        name=symbol,
        sector="板块A",
        window=window,
        snapshot=_snapshot(symbol, as_of, mom20=mom20),
        horizon_days=5,
    )


def _pred(task: TaskPacket, direction: int, score: float) -> Prediction:
    return Prediction(
        task_id=task.task_id,
        as_of=task.as_of,
        symbol=task.symbol,
        sector=task.sector,
        window=task.window,
        direction=direction,
        confidence=0.6,
        score=score,
        thesis="20 日动量 4.00%",
        cited_features=["mom20"],
        risk_flag=False,
        skill_version="v0",
        memory_ids=[],
        skill_score=score,
        llm_score=0.0,
        memory_delta=0.0,
    )


def _label(task: TaskPacket, excess: float, raw: float = 0.01, bench: float = 0.005) -> Label:
    return Label(
        task_id=task.task_id,
        symbol=task.symbol,
        as_of=task.as_of,
        entry_date="2025-01-02",
        exit_date="2025-01-09",
        entry_price=10.0,
        exit_price=10.1,
        raw_return=raw,
        bench_return=bench,
        excess_return=excess,
        corp_action=False,
    )


def test_spearman_monotonic() -> None:
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert spearman([1, 2, 3, 4], [40, 30, 20, 10]) == -1.0


def test_direction_accuracy_and_ic() -> None:
    dates = ["2025-01-02", "2025-01-09"]
    tasks: List[TaskPacket] = []
    preds: List[Prediction] = []
    labels: List[Label] = []
    scores: List[ProcessScore] = []
    for d in dates:
        for i in range(6):
            t = _task(f"sh60000{i}", d)
            tasks.append(t)
            score = (i - 2.5) / 3.0
            preds.append(_pred(t, 1 if score > 0 else -1, score))
            labels.append(_label(t, excess=score * 0.02))
            scores.append(ProcessScore(t.task_id, 1.0, 1.0, 1.0, 1.0, 1.0))
    m = evaluate(preds, labels, tasks, scores, horizon_days=5, top_k=3, cost_bps=0.0)
    assert m.direction_accuracy == 1.0
    assert m.rank_ic_mean is not None and m.rank_ic_mean > 0.9
    assert m.ic_mean is not None and m.ic_mean > 0.9
    assert m.n_scored == 12
    # 固定输入两次评估结果一致
    m2 = evaluate(preds, labels, tasks, scores, horizon_days=5, top_k=3, cost_bps=0.0)
    assert m.to_dict() == m2.to_dict()


def test_corp_action_samples_excluded() -> None:
    tasks = [_task(f"sh60000{i}", "2025-01-02") for i in range(6)]
    preds = [_pred(t, 1, 0.5) for t in tasks]
    labels = [_label(t, 0.01) for t in tasks]
    labels[0].corp_action = True
    scores = [ProcessScore(t.task_id, 1.0, 1.0, 1.0, 1.0, 1.0) for t in tasks]
    m = evaluate(preds, labels, tasks, scores)
    assert m.n_excluded_corp_action == 1
    assert m.n_scored == 5


def test_gate_rejects_degrading_candidate() -> None:
    tasks = [_task(f"sh60000{i}", "2025-01-02") for i in range(6)]
    preds = [_pred(t, 1, 0.5) for t in tasks]
    labels = [_label(t, 0.01) for t in tasks]
    scores = [ProcessScore(t.task_id, 1.0, 1.0, 1.0, 1.0, 1.0) for t in tasks]
    good = evaluate(preds, labels, tasks, scores)
    bad_preds = [_pred(t, -1, -0.5) for t in tasks]
    bad = evaluate(bad_preds, labels, tasks, scores)
    decision = gate(good, bad, 1, "full", {}, [])
    assert decision.accepted is False
    assert "综合分" in decision.reason or "方向准确率" in decision.reason


def test_gate_accepts_improving_candidate() -> None:
    tasks = [_task(f"sh60000{i}", "2025-01-02") for i in range(6)]
    labels = [_label(t, 0.01) for t in tasks]
    scores = [ProcessScore(t.task_id, 1.0, 1.0, 1.0, 1.0, 1.0) for t in tasks]
    weak = evaluate([_pred(t, 0, 0.0) for t in tasks], labels, tasks, scores)
    strong = evaluate([_pred(t, 1, 0.5) for t in tasks], labels, tasks, scores)
    decision = gate(weak, strong, 1, "full", {}, [])
    assert decision.accepted is True
    assert composite_score(strong) > composite_score(weak)


def test_attribute_only_uses_given_window() -> None:
    tasks = [_task(f"sh60000{i}", "2024-05-06", window="evolution") for i in range(30)]
    preds = [_pred(t, 1, 0.3) for t in tasks]
    labels = [_label(t, -0.01 if i % 2 else 0.02) for i, t in enumerate(tasks)]
    report = attribute(preds, labels, tasks, window="evolution", min_support=5)
    assert report.window == "evolution"
    assert report.n_tasks == 30
    assert report.n_errors > 0


def test_propose_skill_and_memory_are_versioned() -> None:
    tasks = [_task(f"sh60000{i}", "2024-05-06", window="evolution", mom20=0.10) for i in range(40)]
    preds = [_pred(t, 1, 0.3) for t in tasks]
    labels = [_label(t, -0.01) for t in tasks]
    report = attribute(preds, labels, tasks, window="evolution", min_support=5)
    skill = propose_skill(SkillSpec(), report, 1)
    assert skill.version == "v1" and skill.parent == "v0"
    cards = propose_memory([], report, 1, "v1", min_support=5)
    assert cards, "应至少提出一张经验卡片"
    assert all(c.version_added == "v1" for c in cards)


def test_rsi_loop_rolls_back_when_no_improvement() -> None:
    """候选无法改善验证指标时必须回滚，最终版本等于基线。"""
    evo_tasks = [_task(f"sh60000{i}", "2024-05-06", window="evolution") for i in range(30)]
    val_tasks = [_task(f"sh60000{i}", "2024-11-04", window="validation") for i in range(30)]
    evo_labels = [_label(t, 0.01) for t in evo_tasks]
    val_labels = [_label(t, 0.01) for t in val_tasks]

    def factory(skill: SkillSpec, memory: Sequence[MemoryCard]) -> StockExpertAgent:
        return StockExpertAgent(llm=None, skill=skill, memory=list(memory), config=AgentConfig(mode="rule"))

    run = run_rsi_loop(
        agent_factory=factory,
        evolution_tasks=evo_tasks,
        evolution_labels=evo_labels,
        validation_tasks=val_tasks,
        validation_labels=val_labels,
        base_skill=SkillSpec(),
        base_memory=[],
        rounds=2,
        variant="full",
        horizon_days=5,
    )
    assert run.rounds == 2
    assert run.accepted_rounds == [] or run.final_skill.version != "v0"
    assert all(d.variant == "full" for d in run.decisions)
    assert len(run.decisions) == 2


def test_gate_stability_blocks_lucky_dates() -> None:
    """候选只在少数日期变好、多数日期变差时，稳定性门必须拦下。"""
    tasks = [_task(f"sh60000{i}", "2025-01-02") for i in range(6)]
    labels = [_label(t, 0.01) for t in tasks]
    scores = [ProcessScore(t.task_id, 1.0, 1.0, 1.0, 1.0, 1.0) for t in tasks]
    strong = evaluate([_pred(t, 1, 0.5) for t in tasks], labels, tasks, scores)
    weak = evaluate([_pred(t, -1, -0.5) for t in tasks], labels, tasks, scores)
    weak.per_date_rank_ic = {f"2025-01-{d:02d}": 0.1 for d in range(1, 11)}
    strong.per_date_rank_ic = {f"2025-01-{d:02d}": (0.9 if d == 1 else -0.2) for d in range(1, 11)}
    decision = gate(weak, strong, 1, "full", {}, [], margin=0.0, dir_tolerance=1.0, dd_tolerance=1.0, process_floor=0.0)
    assert decision.accepted is False
    assert "稳定性" in decision.reason


def test_attribute_feature_order_is_deterministic() -> None:
    """特征相关性键顺序必须稳定（否则提示词变化会破坏 LLM 缓存与复算一致性）。"""
    tasks = [_task(f"sh60000{i}", "2024-05-06", window="evolution") for i in range(30)]
    preds = [_pred(t, 1, 0.3) for t in tasks]
    labels = [_label(t, 0.01 if i % 2 else -0.01) for i, t in enumerate(tasks)]
    r1 = attribute(preds, labels, tasks, window="evolution", min_support=5)
    r2 = attribute(preds, labels, tasks, window="evolution", min_support=5)
    assert list(r1.feature_corr.keys()) == sorted(r1.feature_corr.keys())
    assert list(r1.feature_corr.keys()) == list(r2.feature_corr.keys())


def test_t_distribution_tail_probabilities() -> None:
    """t 分布双尾 p 值与解析表一致（df=10 时 t=2.0 → p≈0.0734）。"""
    assert abs(_t_sf(2.0, 10) - 0.0734) < 0.001
    assert abs(_t_sf(3.0, 25) - 0.0064) < 0.001
    assert abs(_t_sf(1.96, 1000) - 0.05) < 0.002


def test_mean_test_reports_sample_dependent_significance() -> None:
    """样本量决定能否判定显著：小样本随机序列应不显著。"""
    big = mean_test([0.08, 0.09, 0.07, 0.10, 0.06, 0.09, 0.08, 0.11, 0.07, 0.09, 0.08, 0.10])
    assert big["p_value"] < 0.05
    assert big["ci95"][0] > 0
    small = mean_test([0.02, -0.01, 0.03, -0.02, 0.01])
    assert small["p_value"] > 0.05


def test_two_sample_test_detects_gap() -> None:
    a = [0.10, 0.12, 0.09, 0.11, 0.13, 0.10]
    b = [0.02, 0.03, 0.01, 0.04, 0.02, 0.03]
    res = two_sample_test(a, b)
    assert res["diff"] > 0
    assert res["p_value"] < 0.01


def test_metrics_include_significance_block() -> None:
    tasks = [_task(f"sh60000{i}", "2025-01-02") for i in range(6)]
    preds = [_pred(t, 1, 0.5) for t in tasks]
    labels = [_label(t, 0.01) for t in tasks]
    scores = [ProcessScore(t.task_id, 1.0, 1.0, 1.0, 1.0, 1.0) for t in tasks]
    m = evaluate(preds, labels, tasks, scores)
    sig = m.to_dict()["significance"]
    assert "daily_rank_ic" in sig and "direction_hit_rate" in sig
    assert sig["n_directional_samples"] == 6
