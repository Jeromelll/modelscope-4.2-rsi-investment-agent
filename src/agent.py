"""股票专家 Agent：Skill（分析技能）+ Memory（分层经验记忆）注入的结构化预测。

决策公式（固定、可复算，不含任何超参搜索）：

    z = w_skill * skill_score  +  w_llm * llm_score  +  memory_delta
    direction = +1 if z > flat_threshold else -1 if z < -flat_threshold else 0

- ``skill_score``：由版本化 ``SkillSpec`` 对标准化特征信号加权得到（确定性、可解释）。
- ``llm_score``：Qwen 等开源模型给出的 direction × confidence（``rule`` 模式下为 0）。
- ``memory_delta``：命中条件的经验卡片带来的加减分（可单独消融）。

进程内反思（single-turn reflection）只发生在**单次任务内**，不写回任何跨周期状态，
用于和真正的 RSI 做对照。
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .features import FeatureSnapshot
from .llm import LLMClient, extract_json
from .tasks import TaskPacket

# ---------------------------------------------------------------- 特征标准化

SIGNAL_SCALE = {
    "mom5": 0.03,
    "mom20": 0.08,
    "mom60": 0.15,
    "ma20_gap": 0.05,
    "ma60_gap": 0.10,
    "rel_bench_20": 0.05,
    "rel_sector_20": 0.05,
    "sector_mom20": 0.06,
    "bench_mom20": 0.05,
    "dd20": 0.10,
    "vol20": 0.40,
}

DIRECTIONAL_FEATURES = ["mom5", "mom20", "mom60", "ma20_gap", "ma60_gap", "rel_bench_20", "rel_sector_20", "sector_mom20", "bench_mom20"]


def standardized_signals(values: Dict[str, Optional[float]]) -> Dict[str, float]:
    """把原始特征映射到 [-1, 1] 的方向性信号。

    - 动量/相对强弱/均线偏离：``tanh(x / scale)``，正数看多。
    - ``rsi14``：均值回复信号，``-(rsi-50)/25``（超买为负）。
    - ``dd20``：回撤惩罚，负回撤放大为负信号。
    - ``vol20``：波动惩罚，高波动为负信号。
    """
    out: Dict[str, float] = {}
    for key, val in values.items():
        if val is None:
            out[key] = 0.0
            continue
        if key == "rsi14":
            out[key] = max(-1.0, min(1.0, -(val - 50.0) / 25.0))
        elif key == "dd20":
            out[key] = max(-1.0, min(1.0, val / SIGNAL_SCALE["dd20"]))
        elif key == "vol20":
            out[key] = max(-1.0, min(1.0, -val / SIGNAL_SCALE["vol20"]))
        elif key in SIGNAL_SCALE:
            out[key] = math.tanh(val / SIGNAL_SCALE[key])
        else:
            out[key] = 0.0
    return out


# ---------------------------------------------------------------- Skill / Memory

DEFAULT_WEIGHTS: Dict[str, float] = {
    "mom5": 0.10,
    "mom20": 0.20,
    "mom60": 0.15,
    "ma20_gap": 0.10,
    "ma60_gap": 0.10,
    "rel_bench_20": 0.15,
    "rel_sector_20": 0.10,
    "rsi14": 0.05,
    "dd20": 0.05,
}


@dataclass
class SkillSpec:
    """版本化分析技能：特征权重 + 分市场状态的门控 + 文字说明。"""

    version: str = "v0"
    weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    regime_multipliers: Dict[str, Dict[str, float]] = field(default_factory=dict)
    flat_threshold: float = 0.12
    notes: List[str] = field(default_factory=lambda: ["v0 基线：动量 + 相对强弱为主，RSI 仅作小幅均值回复修正。"])
    parent: Optional[str] = None

    def effective_weights(self, regime: str) -> Dict[str, float]:
        mult = self.regime_multipliers.get(regime, {})
        return {k: v * mult.get(k, 1.0) for k, v in self.weights.items()}

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "parent": self.parent,
            "weights": {k: round(v, 4) for k, v in self.weights.items()},
            "regime_multipliers": {r: {k: round(v, 4) for k, v in m.items()} for r, m in self.regime_multipliers.items()},
            "flat_threshold": self.flat_threshold,
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SkillSpec":
        return cls(
            version=data["version"],
            weights=dict(data.get("weights", DEFAULT_WEIGHTS)),
            regime_multipliers={r: dict(m) for r, m in data.get("regime_multipliers", {}).items()},
            flat_threshold=float(data.get("flat_threshold", 0.12)),
            notes=list(data.get("notes", [])),
            parent=data.get("parent"),
        )

    def prompt_text(self) -> str:
        lines = [f"分析技能 {self.version}：" + "；".join(self.notes)]
        return "\n".join(lines)


@dataclass
class MemoryCard:
    """分层经验记忆：只在演化窗口验证通过后才允许进入下一周期。"""

    card_id: str
    regime: str
    scope: str  # "global" 或板块名
    condition: Dict[str, object]
    action: str  # prefer_long / avoid_long / prefer_short / avoid_short
    strength: float
    support: int
    win_rate: float
    evidence_window: str
    text: str
    version_added: str

    def matches(self, regime: str, sector: str, values: Dict[str, Optional[float]]) -> bool:
        if self.regime not in ("any", regime):
            return False
        if self.scope not in ("global", sector):
            return False
        feature = str(self.condition.get("feature"))
        op = str(self.condition.get("op"))
        threshold = float(self.condition.get("value", 0.0))
        val = values.get(feature)
        if val is None:
            return False
        if op == ">":
            return val > threshold
        if op == "<":
            return val < threshold
        return False

    def to_dict(self) -> dict:
        return {
            "card_id": self.card_id,
            "regime": self.regime,
            "scope": self.scope,
            "condition": self.condition,
            "action": self.action,
            "strength": round(self.strength, 4),
            "support": self.support,
            "win_rate": round(self.win_rate, 4),
            "evidence_window": self.evidence_window,
            "text": self.text,
            "version_added": self.version_added,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MemoryCard":
        return cls(**data)


# ---------------------------------------------------------------- Agent 输出

@dataclass
class Prediction:
    task_id: str
    as_of: str
    symbol: str
    sector: str
    window: str
    direction: int
    confidence: float
    score: float
    thesis: str
    cited_features: List[str]
    risk_flag: bool
    skill_version: str
    memory_ids: List[str]
    skill_score: float
    llm_score: float
    memory_delta: float
    llm_direction: Optional[int] = None
    llm_raw: str = ""
    reflection_used: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "as_of": self.as_of,
            "symbol": self.symbol,
            "sector": self.sector,
            "window": self.window,
            "direction": self.direction,
            "confidence": round(self.confidence, 4),
            "score": round(self.score, 4),
            "thesis": self.thesis,
            "cited_features": self.cited_features,
            "risk_flag": self.risk_flag,
            "skill_version": self.skill_version,
            "memory_ids": self.memory_ids,
            "skill_score": round(self.skill_score, 4),
            "llm_score": round(self.llm_score, 4),
            "memory_delta": round(self.memory_delta, 4),
            "llm_direction": self.llm_direction,
            "reflection_used": self.reflection_used,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_s": round(self.latency_s, 4),
        }


# ---------------------------------------------------------------- Agent

MEMORY_ACTION_SIGN = {
    "prefer_long": 1.0,
    "avoid_long": -1.0,
    "prefer_short": -1.0,
    "avoid_short": 1.0,
}


@dataclass
class AgentConfig:
    mode: str = "hybrid"  # rule | llm | hybrid
    w_skill: float = 0.6
    w_llm: float = 0.4
    use_memory: bool = True
    single_turn_reflection: bool = False
    max_completion_tokens: int = 160


class StockExpertAgent:
    def __init__(
        self,
        llm: Optional[LLMClient],
        skill: SkillSpec,
        memory: Sequence[MemoryCard],
        config: Optional[AgentConfig] = None,
    ) -> None:
        self.llm = llm
        self.skill = skill
        self.memory = list(memory)
        self.config = config or AgentConfig()
        if self.config.mode == "rule":
            self.config.w_llm = 0.0
            self.config.w_skill = 1.0
        elif self.config.mode == "llm":
            self.config.w_skill = 0.0
            self.config.w_llm = 1.0

    # ------------------------------------------------------------ 提示词
    def build_prompt(self, task: TaskPacket) -> str:
        snapshot = task.snapshot
        table = snapshot.merged_table() if hasattr(snapshot, "merged_table") else task.feature_table()
        feat_parts = []
        for key, val in table.items():
            if val is None:
                continue
            if key in {"rsi14", "fund_gross_margin", "fund_roe", "fund_age_days", "fund_event_count",
                       "fund_positive_events", "fund_risk_events"}:
                feat_parts.append(f"{key}={val}")
            elif key.startswith("fund_"):
                feat_parts.append(f"{key}={val:.1f}%")
            else:
                feat_parts.append(f"{key}={val * 100:.1f}%")
        mem_lines = []
        if self.config.use_memory:
            for card in self.memory:
                if card.matches(task.snapshot.regime, task.sector, task.snapshot.values):
                    mem_lines.append(f"- [{card.card_id}] {card.text}")
        parts = [
            "你是股票投研专家 Agent。只使用时间截点及之前的信息，禁止引用未来走势。",
            f"时间截点 {task.as_of}｜{task.name}({task.symbol})｜板块 {task.sector}｜市场状态 {task.snapshot.regime}",
            "量价特征（截至 as_of 的不复权日线）：" + "，".join(feat_parts),
        ]
        fund_parts = [p for p in feat_parts if p.startswith("fund_")]
        if fund_parts:
            parts.append("财报/事件特征（首次披露口径，缺失即无数据）：" + "，".join(fund_parts))
            if task.snapshot.announcements:
                parts.append("近期公告标题：" + "；".join(task.snapshot.announcements[:4]))
        parts.append(self.skill.prompt_text())
        if mem_lines:
            parts.append("历史验证经验（演化窗口验证通过）：")
            parts.extend(mem_lines[:4])
        parts.append(
            '只输出JSON：{"direction":1|0|-1,"confidence":0.0-1.0,"thesis":"不超过40字",'
            '"cited_features":["特征名"],"risk_flag":true|false}'
        )
        return "\n".join(parts)

    # ------------------------------------------------------------ 推理
    def predict(self, task: TaskPacket) -> Prediction:
        signals = standardized_signals(task.snapshot.values)
        weights = self.skill.effective_weights(task.snapshot.regime)
        norm = sum(abs(w) for w in weights.values()) or 1.0
        skill_score = sum(weights.get(k, 0.0) * signals.get(k, 0.0) for k in weights) / norm

        memory_delta = 0.0
        memory_ids: List[str] = []
        if self.config.use_memory:
            for card in self.memory:
                if card.matches(task.snapshot.regime, task.sector, task.snapshot.values):
                    memory_delta += MEMORY_ACTION_SIGN.get(card.action, 0.0) * card.strength
                    memory_ids.append(card.card_id)
        memory_delta = max(-0.5, min(0.5, memory_delta))

        llm_direction: Optional[int] = None
        llm_conf = 0.0
        thesis = ""
        cited: List[str] = []
        risk_flag = False
        llm_raw = ""
        prompt_tokens = completion_tokens = 0
        latency = 0.0
        reflection_used = False

        if self.config.mode in {"llm", "hybrid"} and self.llm is not None:
            prompt = self.build_prompt(task)
            resp = self.llm.chat([{"role": "user", "content": prompt}])
            parsed = extract_json(resp.text)
            prompt_tokens += resp.prompt_tokens
            completion_tokens += resp.completion_tokens
            latency += resp.latency_s
            llm_raw = resp.text
            if self.config.single_turn_reflection:
                critique_prompt = (
                    prompt
                    + "\n\n你的初稿："
                    + (resp.text or "(空)")
                    + "\n请仅依据上面给定的特征表与技能/经验检查初稿是否引用了不存在的数据、"
                    "或与特征表矛盾，然后输出修订后的 JSON（结构不变）。"
                )
                resp2 = self.llm.chat([{"role": "user", "content": critique_prompt}])
                parsed2 = extract_json(resp2.text)
                prompt_tokens += resp2.prompt_tokens
                completion_tokens += resp2.completion_tokens
                latency += resp2.latency_s
                reflection_used = True
                if parsed2 is not None:
                    parsed = parsed2
                    llm_raw = resp2.text
            if parsed is not None:
                llm_direction = _coerce_direction(parsed.get("direction"))
                llm_conf = _coerce_confidence(parsed.get("confidence"))
                thesis = str(parsed.get("thesis", ""))[:200]
                raw_cited = parsed.get("cited_features") or []
                cited = [str(x) for x in raw_cited if isinstance(x, (str, int))][:6]
                risk_flag = bool(parsed.get("risk_flag", False))

        llm_score = (llm_direction or 0) * llm_conf if llm_direction is not None else 0.0
        z = self.config.w_skill * skill_score + self.config.w_llm * llm_score + memory_delta

        threshold = self.skill.flat_threshold
        if z > threshold:
            direction = 1
        elif z < -threshold:
            direction = -1
        else:
            direction = 0

        conf_skill = min(1.0, abs(z) / max(3 * threshold, 0.3))
        confidence = conf_skill if self.config.mode == "rule" else min(1.0, 0.5 * conf_skill + 0.5 * (llm_conf or conf_skill))

        if not thesis:
            thesis = self._fallback_thesis(task, signals, weights, skill_score, memory_ids)
        if not cited:
            cited = _top_cited(signals, weights)

        return Prediction(
            task_id=task.task_id,
            as_of=task.as_of,
            symbol=task.symbol,
            sector=task.sector,
            window=task.window,
            direction=direction,
            confidence=confidence,
            score=z,
            thesis=thesis,
            cited_features=cited,
            risk_flag=risk_flag,
            skill_version=self.skill.version,
            memory_ids=memory_ids,
            skill_score=skill_score,
            llm_score=llm_score,
            memory_delta=memory_delta,
            llm_direction=llm_direction,
            llm_raw=llm_raw[:800],
            reflection_used=reflection_used,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_s=latency,
        )

    def _fallback_thesis(
        self,
        task: TaskPacket,
        signals: Dict[str, float],
        weights: Dict[str, float],
        skill_score: float,
        memory_ids: List[str],
    ) -> str:
        top = _top_cited(signals, weights, limit=3)
        stance = "偏多" if skill_score > 0 else "偏空" if skill_score < 0 else "中性"
        mem = f"；命中经验 {len(memory_ids)} 条" if memory_ids else ""
        return f"{task.snapshot.regime} 市场下 {stance}，主导特征 {'/'.join(top)}{mem}。"

    def version_fingerprint(self) -> str:
        blob = json.dumps(
            {
                "skill": self.skill.to_dict(),
                "memory": [c.to_dict() for c in self.memory],
                "config": {
                    "mode": self.config.mode,
                    "w_skill": self.config.w_skill,
                    "w_llm": self.config.w_llm,
                    "use_memory": self.config.use_memory,
                    "reflection": self.config.single_turn_reflection,
                },
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def _coerce_direction(value) -> Optional[int]:
    try:
        d = int(round(float(value)))
    except (TypeError, ValueError):
        return None
    return d if d in (-1, 0, 1) else None


def _coerce_confidence(value) -> float:
    try:
        c = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, c))


def _top_cited(signals: Dict[str, float], weights: Dict[str, float], limit: int = 3) -> List[str]:
    ranked = sorted(
        ((k, abs(weights.get(k, 0.0) * v)) for k, v in signals.items() if k in weights),
        key=lambda kv: kv[1],
        reverse=True,
    )
    return [k for k, _ in ranked[:limit]]


def predict_batch(agent: StockExpertAgent, tasks: Sequence[TaskPacket], concurrency: int = 2) -> List[Prediction]:
    """并发受控（≤2）地批量预测；单任务失败不影响整批（由上层统计）。"""
    if concurrency <= 1 or len(tasks) <= 1:
        return [agent.predict(t) for t in tasks]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(2, concurrency)) as pool:
        return list(pool.map(agent.predict, tasks))
