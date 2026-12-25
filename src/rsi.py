"""受控递归自我改进（RSI）循环。

对应课题 4.2「受控 RSI 自我改进与消融实验」：

    经验/技能候选提出 → 历史窗口执行反馈 → 验证接纳或失败回滚 → 跨周期复用

硬约束：
1. **候选只由演化窗口的误差归因提出**，验证窗口只用于接纳/回滚决策，
   留出测试窗口在整个循环中不被读取（由 ``tests/test_rsi.py`` 守卫）。
2. 每次接纳/回滚都落盘版本差异、验证指标与决策理由（``versions/``）。
3. 基座模型、检索范围与调用预算固定；消融变体只关闭某一演化通道。
4. 单次任务内反思（``single_turn_reflection``）不属于 RSI，单独作为对照。
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .agent import (
    AgentConfig,
    MemoryCard,
    Prediction,
    SkillSpec,
    StockExpertAgent,
    predict_batch,
    standardized_signals,
)
from .backtest import WindowMetrics, composite_score, evaluate
from .tasks import Label, TaskPacket
from .verifier import ProcessScore, score_prediction

CONDITION_TEMPLATES: List[Dict[str, object]] = [
    {"feature": "rsi14", "op": ">", "value": 70.0, "label": "RSI14>70 超买"},
    {"feature": "rsi14", "op": "<", "value": 30.0, "label": "RSI14<30 超卖"},
    {"feature": "mom20", "op": ">", "value": 0.08, "label": "20日动量>8%"},
    {"feature": "mom20", "op": "<", "value": -0.08, "label": "20日动量<-8%"},
    {"feature": "rel_bench_20", "op": ">", "value": 0.03, "label": "相对基准超额>3%"},
    {"feature": "rel_bench_20", "op": "<", "value": -0.03, "label": "相对基准超额<-3%"},
    {"feature": "dd20", "op": "<", "value": -0.08, "label": "距20日高点回撤>8%"},
    {"feature": "vol20", "op": ">", "value": 0.40, "label": "20日年化波动>40%"},
]

VARIANTS = ("full", "no_memory", "no_skill", "no_feedback")


# ---------------------------------------------------------------- 归因

@dataclass
class AttributionReport:
    window: str
    n_tasks: int
    n_errors: int
    feature_corr: Dict[str, float]
    regime_stats: Dict[str, dict]
    buckets: List[dict]
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "window": self.window,
            "n_tasks": self.n_tasks,
            "n_errors": self.n_errors,
            "feature_corr": {k: round(v, 4) for k, v in self.feature_corr.items()},
            "regime_stats": self.regime_stats,
            "buckets": self.buckets,
            "notes": self.notes,
        }


def attribute(
    predictions: Sequence[Prediction],
    labels: Sequence[Label],
    tasks: Sequence[TaskPacket],
    window: str,
    min_support: int = 20,
) -> AttributionReport:
    """误差归因：只看演化窗口的预测与已实现结果。"""
    label_map = {lb.task_id: lb for lb in labels}
    task_map = {t.task_id: t for t in tasks}

    rows = []
    for pred in predictions:
        lb = label_map.get(pred.task_id)
        task = task_map.get(pred.task_id)
        if lb is None or task is None or lb.corp_action:
            continue
        signals = standardized_signals(task.snapshot.values)
        rows.append(
            {
                "regime": task.snapshot.regime,
                "sector": task.sector,
                "values": task.snapshot.values,
                "signals": signals,
                "direction": pred.direction,
                "score": pred.score,
                "excess": lb.excess_return,
                "error": bool(pred.direction != 0 and (pred.direction > 0) != (lb.excess_return > 0)),
            }
        )

    n_errors = sum(1 for r in rows if r["error"])

    feature_corr: Dict[str, float] = {}
    for feature in sorted({k for r in rows for k in r["signals"]}):
        xs = [r["signals"].get(feature, 0.0) for r in rows]
        ys = [r["excess"] for r in rows]
        corr = _pearson_safe(xs, ys)
        feature_corr[feature] = corr if corr is not None else 0.0

    regime_stats: Dict[str, dict] = {}
    for regime in sorted({r["regime"] for r in rows}):
        grp = [r for r in rows if r["regime"] == regime]
        dirs = [r for r in grp if r["direction"] != 0]
        acc = (
            sum(1 for r in dirs if not r["error"]) / len(dirs) if dirs else None
        )
        regime_stats[regime] = {"n": len(grp), "direction_accuracy": acc}

    buckets: List[dict] = []
    for regime in sorted({r["regime"] for r in rows}) + ["any"]:
        grp = rows if regime == "any" else [r for r in rows if r["regime"] == regime]
        for tpl in CONDITION_TEMPLATES:
            feature = str(tpl["feature"])
            op = str(tpl["op"])
            threshold = float(tpl["value"])
            matched = [
                r
                for r in grp
                if r["values"].get(feature) is not None
                and ((r["values"][feature] > threshold) if op == ">" else (r["values"][feature] < threshold))
            ]
            if len(matched) < min_support:
                continue
            wins = sum(
                1
                for r in matched
                if (r["signals"].get(feature, 0.0) > 0) == (r["excess"] > 0)
                and abs(r["signals"].get(feature, 0.0)) > 0.05
            )
            eligible = [r for r in matched if abs(r["signals"].get(feature, 0.0)) > 0.05]
            if len(eligible) < min_support:
                continue
            win_rate = wins / len(eligible)
            buckets.append(
                {
                    "regime": regime,
                    "condition": {"feature": feature, "op": op, "value": threshold},
                    "label": tpl["label"],
                    "support": len(eligible),
                    "win_rate": round(win_rate, 4),
                    "signal_sign": 1 if (feature != "vol20" and feature != "rsi14") else (-1 if feature == "vol20" else 1),
                }
            )

    notes = []
    if not rows:
        notes.append("演化窗口无可用样本")
    return AttributionReport(
        window=window,
        n_tasks=len(rows),
        n_errors=n_errors,
        feature_corr=feature_corr,
        regime_stats=regime_stats,
        buckets=buckets,
        notes=notes,
    )


def _pearson_safe(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 5:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return None
    return sxy / (sxx ** 0.5 * syy ** 0.5)


# ---------------------------------------------------------------- 候选提出

def propose_skill(
    current: SkillSpec,
    report: AttributionReport,
    round_idx: int,
    lr: float = 0.25,
    min_regime_n: int = 30,
) -> SkillSpec:
    """由演化窗口的特征—收益相关性调整权重，并按市场状态加门控。"""
    new_weights = dict(current.weights)
    changes: List[str] = []
    for feature, corr in report.feature_corr.items():
        if feature not in new_weights or abs(corr) < 0.03:
            continue
        delta = lr * corr
        updated = max(-0.5, min(0.5, new_weights[feature] + delta))
        if abs(updated - new_weights[feature]) > 1e-6:
            changes.append(f"{feature}: {new_weights[feature]:+.3f} → {updated:+.3f}（演化窗口信号-超额收益相关 {corr:+.3f}）")
        new_weights[feature] = updated

    new_mult = {r: dict(m) for r, m in current.regime_multipliers.items()}
    for regime, stats in report.regime_stats.items():
        n = stats.get("n", 0)
        acc = stats.get("direction_accuracy")
        if n < min_regime_n or acc is None:
            continue
        mult = dict(new_mult.get(regime, {}))
        if acc < 0.5:
            for key in ("mom5", "mom20", "mom60", "ma20_gap", "ma60_gap"):
                mult[key] = round(mult.get(key, 1.0) * 0.7, 4)
            mult["rsi14"] = round(mult.get("rsi14", 1.0) * 1.5, 4)
            changes.append(f"{regime} 市场方向准确率 {acc:.2f}（n={n}）→ 动量权重×0.7、RSI 均值回复×1.5")
        elif acc > 0.6:
            for key in ("mom20", "rel_bench_20"):
                mult[key] = round(mult.get(key, 1.0) * 1.2, 4)
            changes.append(f"{regime} 市场方向准确率 {acc:.2f}（n={n}）→ 动量与相对强弱×1.2")
        new_mult[regime] = mult

    return SkillSpec(
        version=f"v{round_idx}",
        weights=new_weights,
        regime_multipliers=new_mult,
        flat_threshold=current.flat_threshold,
        notes=(current.notes + [f"第 {round_idx} 轮候选：" + "；".join(changes)]) if changes else current.notes,
        parent=current.version,
    )


def propose_memory(
    current_cards: Sequence[MemoryCard],
    report: AttributionReport,
    round_idx: int,
    version: str,
    min_support: int = 20,
    max_cards: int = 12,
) -> List[MemoryCard]:
    """把演化窗口里胜率显著偏离 50% 的条件固化为经验卡片。"""
    cards = list(current_cards)
    existing = {(c.regime, json.dumps(c.condition, sort_keys=True)) for c in cards}
    for bucket in report.buckets:
        if bucket["regime"] == "any":
            continue  # 分层记忆优先按市场状态，避免全局卡片稀释
        win_rate = float(bucket["win_rate"])
        if 0.42 < win_rate < 0.58:
            continue
        key = (bucket["regime"], json.dumps(bucket["condition"], sort_keys=True))
        if key in existing:
            continue
        prefer = win_rate >= 0.58
        if bucket["signal_sign"] >= 0:
            action = "prefer_long" if prefer else "avoid_long"
        else:
            action = "avoid_long" if prefer else "prefer_long"
        strength = max(0.05, min(0.35, 0.15 + 0.5 * abs(win_rate - 0.5)))
        card = MemoryCard(
            card_id=f"M{round_idx}-{len(cards) + 1:02d}",
            regime=bucket["regime"],
            scope="global",
            condition=dict(bucket["condition"]),
            action=action,
            strength=strength,
            support=int(bucket["support"]),
            win_rate=win_rate,
            evidence_window=report.window,
            text=(
                f"{bucket['regime']} 市场下「{bucket['label']}」在演化窗口出现 {bucket['support']} 次，"
                f"跟随该信号胜率 {win_rate:.0%}，故{'顺势加分' if prefer else '逆向修正'}。"
            ),
            version_added=version,
        )
        cards.append(card)
        existing.add(key)
        if len(cards) >= max_cards:
            break
    return cards


def propose_random(
    current: SkillSpec,
    current_cards: Sequence[MemoryCard],
    round_idx: int,
    seed: int,
) -> Tuple[SkillSpec, List[MemoryCard]]:
    """``no_feedback`` 消融：不看误差归因，只做带种子的随机扰动。"""
    rng = random.Random(seed + round_idx)
    weights = dict(current.weights)
    for key in list(weights):
        weights[key] = max(-0.5, min(0.5, weights[key] + rng.uniform(-0.08, 0.08)))
    skill = SkillSpec(
        version=f"v{round_idx}",
        weights=weights,
        regime_multipliers={r: dict(m) for r, m in current.regime_multipliers.items()},
        flat_threshold=current.flat_threshold,
        notes=current.notes + [f"第 {round_idx} 轮候选：随机扰动（无误差归因，seed={seed}）"],
        parent=current.version,
    )
    cards = list(current_cards)
    tpl = rng.choice(CONDITION_TEMPLATES)
    cards.append(
        MemoryCard(
            card_id=f"R{round_idx}-{len(cards) + 1:02d}",
            regime=rng.choice(["up", "down", "range"]),
            scope="global",
            condition={"feature": tpl["feature"], "op": tpl["op"], "value": float(tpl["value"])},
            action=rng.choice(["prefer_long", "avoid_long"]),
            strength=0.15,
            support=0,
            win_rate=0.5,
            evidence_window="none",
            text=f"无证据随机卡片（{tpl['label']}）。",
            version_added=skill.version,
        )
    )
    return skill, cards


# ---------------------------------------------------------------- 验证门

@dataclass
class GateDecision:
    round: int
    variant: str
    accepted: bool
    reason: str
    current: dict
    candidate: dict
    deltas: dict
    skill_diff: dict
    memory_added: List[str]

    def to_dict(self) -> dict:
        return {
            "round": self.round,
            "variant": self.variant,
            "accepted": self.accepted,
            "reason": self.reason,
            "current": self.current,
            "candidate": self.candidate,
            "deltas": self.deltas,
            "skill_diff": self.skill_diff,
            "memory_added": self.memory_added,
        }


def gate(
    current: WindowMetrics,
    candidate: WindowMetrics,
    round_idx: int,
    variant: str,
    skill_diff: dict,
    memory_added: List[str],
    margin: float = 0.03,
    dir_tolerance: float = 0.02,
    dd_tolerance: float = 0.02,
    process_floor: float = 0.5,
    process_tolerance: Optional[float] = None,
    stability_min_win_rate: float = 0.6,
) -> GateDecision:
    cur_c = composite_score(current)
    cand_c = composite_score(candidate)
    cur_acc = current.direction_accuracy or 0.0
    cand_acc = candidate.direction_accuracy or 0.0
    cur_dd = abs(current.portfolio_max_drawdown or 0.0)
    cand_dd = abs(candidate.portfolio_max_drawdown or 0.0)
    cur_proc = current.process_score_mean or 0.0
    cand_proc = candidate.process_score_mean or 0.0

    reasons: List[str] = []
    if candidate.leak_suspect_count > 0:
        reasons.append(f"候选存在 {candidate.leak_suspect_count} 条未来信息引用，直接回滚")
    if cand_c - cur_c < margin:
        reasons.append(f"综合分增益 {cand_c - cur_c:+.4f} < 门槛 {margin}")
    if cand_acc < cur_acc - dir_tolerance:
        reasons.append(f"方向准确率退化 {cand_acc - cur_acc:+.4f}")
    if cand_dd > cur_dd + dd_tolerance:
        reasons.append(f"最大回撤恶化 {cand_dd - cur_dd:+.4f}")
    if cand_proc < process_floor:
        reasons.append(f"过程分 {cand_proc:.3f} 低于绝对底线 {process_floor}")

    # 稳定性门：候选必须在验证窗口的「多数调仓日」上都优于当前版本，
    # 防止靠少数幸运日期通过（验证窗口很小时尤其容易过拟合）。
    common = sorted(set(current.per_date_rank_ic) & set(candidate.per_date_rank_ic))
    if common:
        wins = sum(1 for d in common if candidate.per_date_rank_ic[d] > current.per_date_rank_ic[d])
        win_rate = wins / len(common)
        if win_rate < stability_min_win_rate:
            reasons.append(
                f"逐日 RankIC 胜率 {win_rate:.2f}（{wins}/{len(common)}）低于稳定性门槛 {stability_min_win_rate}"
            )
    if process_tolerance is not None and cand_proc < cur_proc - process_tolerance:
        reasons.append(f"过程分退化 {cand_proc - cur_proc:+.4f}")

    accepted = not reasons
    reason = "验证通过，接纳并持久化" if accepted else "；".join(reasons) + " → 回滚"
    return GateDecision(
        round=round_idx,
        variant=variant,
        accepted=accepted,
        reason=reason,
        current=_brief(current, cur_c),
        candidate=_brief(candidate, cand_c),
        deltas={
            "composite": round(cand_c - cur_c, 4),
            "rank_ic": round((candidate.rank_ic_mean or 0.0) - (current.rank_ic_mean or 0.0), 4),
            "direction_accuracy": round(cand_acc - cur_acc, 4),
            "max_drawdown": round(cand_dd - cur_dd, 4),
            "process_score": round(cand_proc - cur_proc, 4),
        },
        skill_diff=skill_diff,
        memory_added=memory_added,
    )


def _brief(metrics: WindowMetrics, composite: float) -> dict:
    return {
        "composite": round(composite, 4),
        "rank_ic": None if metrics.rank_ic_mean is None else round(metrics.rank_ic_mean, 4),
        "ic": None if metrics.ic_mean is None else round(metrics.ic_mean, 4),
        "direction_accuracy": None if metrics.direction_accuracy is None else round(metrics.direction_accuracy, 4),
        "sharpe": None if metrics.portfolio_sharpe is None else round(metrics.portfolio_sharpe, 4),
        "max_drawdown": None if metrics.portfolio_max_drawdown is None else round(metrics.portfolio_max_drawdown, 4),
        "process_score": None if metrics.process_score_mean is None else round(metrics.process_score_mean, 4),
        "n_scored": metrics.n_scored,
        "tokens": metrics.total_tokens,
    }


def skill_diff(old: SkillSpec, new: SkillSpec) -> dict:
    keys = set(old.weights) | set(new.weights)
    return {
        "version": [old.version, new.version],
        "weights": {k: [round(old.weights.get(k, 0.0), 4), round(new.weights.get(k, 0.0), 4)] for k in sorted(keys) if abs(old.weights.get(k, 0.0) - new.weights.get(k, 0.0)) > 1e-9},
        "regime_multipliers": {
            r: {k: [round(old.regime_multipliers.get(r, {}).get(k, 1.0), 4), round(new.regime_multipliers.get(r, {}).get(k, 1.0), 4)] for k in set(old.regime_multipliers.get(r, {})) | set(new.regime_multipliers.get(r, {}))}
            for r in sorted(set(old.regime_multipliers) | set(new.regime_multipliers))
        },
    }


# ---------------------------------------------------------------- 循环

@dataclass
class RSIRun:
    variant: str
    rounds: int
    final_skill: SkillSpec
    final_memory: List[MemoryCard]
    decisions: List[GateDecision]
    attribution_history: List[dict]
    accepted_rounds: List[int]
    rolled_back_rounds: List[int]

    def to_dict(self) -> dict:
        return {
            "variant": self.variant,
            "rounds": self.rounds,
            "final_skill": self.final_skill.to_dict(),
            "final_memory": [c.to_dict() for c in self.final_memory],
            "accepted_rounds": self.accepted_rounds,
            "rolled_back_rounds": self.rolled_back_rounds,
            "decisions": [d.to_dict() for d in self.decisions],
            "attribution_history": self.attribution_history,
        }


def run_rsi_loop(
    agent_factory: Callable[[SkillSpec, Sequence[MemoryCard]], StockExpertAgent],
    evolution_tasks: Sequence[TaskPacket],
    evolution_labels: Sequence[Label],
    validation_tasks: Sequence[TaskPacket],
    validation_labels: Sequence[Label],
    base_skill: SkillSpec,
    base_memory: Sequence[MemoryCard],
    rounds: int = 3,
    variant: str = "full",
    seed: int = 42,
    horizon_days: int = 5,
    top_k: int = 5,
    cost_bps: float = 10.0,
    journal_path: Optional[Path] = None,
    gate_params: Optional[dict] = None,
) -> RSIRun:
    if variant not in VARIANTS:
        raise ValueError(f"未知变体: {variant}")

    skill = base_skill
    memory = list(base_memory)
    decisions: List[GateDecision] = []
    attributions: List[dict] = []
    accepted: List[int] = []
    rolled_back: List[int] = []
    rejected_signatures: set = set()
    rejected_base_fps: set = set()

    def evaluate_window(agent: StockExpertAgent, tasks, labels) -> Tuple[List[Prediction], List[ProcessScore], WindowMetrics]:
        preds = predict_batch(agent, tasks, concurrency=2)
        pscores = [score_prediction(p, t) for p, t in zip(preds, tasks)]
        metrics = evaluate(preds, labels, tasks, pscores, horizon_days=horizon_days, top_k=top_k, cost_bps=cost_bps)
        return preds, pscores, metrics

    current_agent = agent_factory(skill, memory)
    _, _, current_val = evaluate_window(current_agent, validation_tasks, validation_labels)
    val_cache = {current_agent.version_fingerprint(): current_val}

    for round_idx in range(1, rounds + 1):
        base_fp = agent_factory(skill, memory).version_fingerprint()
        if base_fp in rejected_base_fps:
            decisions.append(
                GateDecision(
                    round=round_idx,
                    variant=variant,
                    accepted=False,
                    reason="当前版本未变化，候选与上轮已回滚候选完全一致，跳过重复演化评估",
                    current=_brief(current_val, composite_score(current_val)),
                    candidate=_brief(current_val, composite_score(current_val)),
                    deltas={"composite": 0.0, "rank_ic": 0.0, "direction_accuracy": 0.0, "max_drawdown": 0.0, "process_score": 0.0},
                    skill_diff=skill_diff(skill, skill),
                    memory_added=[],
                )
            )
            rolled_back.append(round_idx)
            if journal_path:
                journal_path.parent.mkdir(parents=True, exist_ok=True)
                with journal_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(decisions[-1].to_dict(), ensure_ascii=False) + "\n")
            continue

        evo_agent = agent_factory(skill, memory)
        evo_preds, _, _ = evaluate_window(evo_agent, evolution_tasks, evolution_labels)
        report = attribute(evo_preds, evolution_labels, evolution_tasks, window="evolution")
        attributions.append(report.to_dict())

        if variant == "no_feedback":
            cand_skill, cand_memory = propose_random(skill, memory, round_idx, seed)
        else:
            cand_skill = skill if variant == "no_skill" else propose_skill(skill, report, round_idx)
            cand_memory = (
                list(memory)
                if variant == "no_memory"
                else propose_memory(memory, report, round_idx, cand_skill.version)
            )

        cand_agent = agent_factory(cand_skill, cand_memory)
        signature = cand_agent.version_fingerprint()
        if signature in rejected_signatures:
            # 候选与已被拒的候选完全一致（上一轮回滚后状态未变），不重复消耗预算
            decisions.append(
                GateDecision(
                    round=round_idx,
                    variant=variant,
                    accepted=False,
                    reason="与已回滚候选完全一致（状态未变），跳过重复评估",
                    current=_brief(current_val, composite_score(current_val)),
                    candidate=_brief(current_val, composite_score(current_val)),
                    deltas={"composite": 0.0, "rank_ic": 0.0, "direction_accuracy": 0.0, "max_drawdown": 0.0, "process_score": 0.0},
                    skill_diff=skill_diff(skill, cand_skill),
                    memory_added=[],
                )
            )
            rolled_back.append(round_idx)
            if journal_path:
                journal_path.parent.mkdir(parents=True, exist_ok=True)
                with journal_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(decisions[-1].to_dict(), ensure_ascii=False) + "\n")
            continue
        if signature in val_cache:
            cand_val = val_cache[signature]
        else:
            _, _, cand_val = evaluate_window(cand_agent, validation_tasks, validation_labels)
            val_cache[signature] = cand_val

        decision = gate(
            current_val,
            cand_val,
            round_idx,
            variant,
            skill_diff(skill, cand_skill),
            [c.card_id for c in cand_memory if c.card_id not in {m.card_id for m in memory}],
            **(gate_params or {}),
        )
        decisions.append(decision)
        if decision.accepted:
            skill, memory = cand_skill, cand_memory
            current_val = cand_val
            accepted.append(round_idx)
        else:
            rolled_back.append(round_idx)
            rejected_signatures.add(signature)
            rejected_base_fps.add(base_fp)
        if journal_path:
            journal_path.parent.mkdir(parents=True, exist_ok=True)
            with journal_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(decision.to_dict(), ensure_ascii=False) + "\n")

    return RSIRun(
        variant=variant,
        rounds=rounds,
        final_skill=skill,
        final_memory=list(memory),
        decisions=decisions,
        attribution_history=attributions,
        accepted_rounds=accepted,
        rolled_back_rounds=rolled_back,
    )
