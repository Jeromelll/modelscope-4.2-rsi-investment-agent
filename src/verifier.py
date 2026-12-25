"""确定性过程评分（对应课题 4.2「严格防前视泄露的可复核过程评分协议」）。

全部检查由程序完成，**不使用大模型自评**：

- ``timeliness``      : 推理文本中不得出现晚于 ``as_of`` 的日期；快照本身由 PIT 硬门保证。
- ``numeric_accuracy``: 文本里出现的数值必须能在特征表中找到对应（容差内），否则记为未核验数值。
- ``logic_consistency``: 方向与引用特征信号、文本极性关键词是否一致。
- ``citation_exists`` : 引用的特征名必须真实存在于任务包特征表。

任一未来日期引用会触发 ``leak_suspect``，该任务过程分直接归零并单独统计。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .agent import Prediction, standardized_signals
from .features import FEATURE_KEYS
from .tasks import TaskPacket

DATE_PATTERN = re.compile(r"(20\d{2})[-/年](\d{1,2})[-/月](\d{1,2})")
NUMBER_PATTERN = re.compile(r"-?\d+(?:\.\d+)?%?")
# 特征名/窗口名里的数字不是「数值主张」，核验前先剔除：
# - 特征标识符（mom5 / ma20_gap / rel_bench_20 / rsi14 / fund_rev_yoy 等）
# - 时间窗口写法（20 日、3 轮）、轮次（第 2 轮）、经验条数（命中经验 3 条）
NON_CLAIM_PATTERN = re.compile(
    r"(?:RSI|MA)\s*\d+"
    r"|\b[a-zA-Z][a-zA-Z_]*\d+[a-zA-Z0-9_]*\b"
    r"|\d+\s*(?:日|天|周|月|年|个交易日)"
    r"|第\s*\d+\s*[轮次]"
    r"|命中经验\s*\d+\s*条"
)

BULL_WORDS = ["看多", "上涨", "偏多", "走强", "买入", "反弹", "上行", "突破"]
BEAR_WORDS = ["看空", "下跌", "偏空", "走弱", "卖出", "回调", "下行", "破位"]

WEIGHTS = {
    "timeliness": 0.30,
    "numeric_accuracy": 0.30,
    "logic_consistency": 0.25,
    "citation_exists": 0.15,
}


@dataclass
class ProcessScore:
    task_id: str
    timeliness: float
    numeric_accuracy: float
    logic_consistency: float
    citation_exists: float
    process_score: float
    leak_suspect: bool = False
    unverified_numbers: List[str] = field(default_factory=list)
    future_dates: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "timeliness": round(self.timeliness, 4),
            "numeric_accuracy": round(self.numeric_accuracy, 4),
            "logic_consistency": round(self.logic_consistency, 4),
            "citation_exists": round(self.citation_exists, 4),
            "process_score": round(self.process_score, 4),
            "leak_suspect": self.leak_suspect,
            "unverified_numbers": self.unverified_numbers,
            "future_dates": self.future_dates,
            "notes": self.notes,
        }


def _feature_value_candidates(values: Dict[str, Optional[float]]) -> List[float]:
    cands: List[float] = []
    for key, val in values.items():
        if val is None:
            continue
        cands.append(val)  # 原始小数
        cands.append(val * 100.0)  # 百分比口径
        cands.append(round(val, 1))
        cands.append(round(val * 100.0, 1))
        cands.append(round(val * 100.0, 2))
    return cands


def _numeric_check(thesis: str, values: Dict[str, Optional[float]], tolerance: float = 0.15) -> tuple:
    """返回 (得分, 未核验数值列表)。无数字时视为不扣分但记 note。"""
    text = NON_CLAIM_PATTERN.sub(" ", thesis or "")
    tokens = NUMBER_PATTERN.findall(text)
    if not tokens:
        return 1.0, []
    cands = _feature_value_candidates(values)
    unmatched: List[str] = []
    for tok in tokens:
        raw = tok.rstrip("%")
        try:
            num = float(raw)
        except ValueError:
            continue
        if any(abs(num - c) <= max(tolerance, abs(c) * 0.02) for c in cands):
            continue
        unmatched.append(tok)
    score = 1.0 - len(unmatched) / max(1, len(tokens))
    return max(0.0, score), unmatched


def _date_check(thesis: str, as_of: str) -> tuple:
    future: List[str] = []
    for match in DATE_PATTERN.finditer(thesis or ""):
        y, m, d = match.groups()
        iso = f"{int(y):04d}-{int(m):02d}-{int(d):02d}"
        if iso > as_of:
            future.append(iso)
    return (0.0 if future else 1.0), future


def _logic_check(pred: Prediction, task: TaskPacket) -> tuple:
    notes: List[str] = []
    score = 1.0
    signals = standardized_signals(task.snapshot.values)
    cited = [c for c in pred.cited_features if c in signals]
    if pred.direction != 0 and cited:
        agree = 0
        total = 0
        for name in cited:
            sig = signals.get(name, 0.0)
            if abs(sig) < 0.05:
                continue
            total += 1
            if (sig > 0 and pred.direction > 0) or (sig < 0 and pred.direction < 0):
                agree += 1
        if total and agree / total < 0.5:
            score -= 0.4
            notes.append("引用特征信号与方向多数相反")
    text = (pred.thesis or "")
    bull = any(w in text for w in BULL_WORDS)
    bear = any(w in text for w in BEAR_WORDS)
    if pred.direction > 0 and bear and not bull:
        score -= 0.4
        notes.append("文本极性偏空但方向为多")
    if pred.direction < 0 and bull and not bear:
        score -= 0.4
        notes.append("文本极性偏多但方向为空")
    if pred.direction == 0 and (bull or bear):
        score -= 0.2
        notes.append("观望方向但文本给出明确极性")
    values = task.snapshot.values
    fund = task.snapshot.fundamentals or {}
    high_risk = (
        (values.get("vol20") or 0.0) > 0.45
        or (values.get("dd20") or 0.0) < -0.12
        or (fund.get("fund_risk_events") or 0.0) >= 2
        or ((fund.get("fund_np_yoy") is not None) and fund["fund_np_yoy"] <= -30.0)
    )
    if high_risk and not pred.risk_flag:
        score -= 0.2
        notes.append("高波动/深回撤未提示风险")
    return max(0.0, score), notes


def score_prediction(pred: Prediction, task: TaskPacket) -> ProcessScore:
    values = task.snapshot.values
    timeliness, future_dates = _date_check(pred.thesis, task.as_of)
    numeric, unmatched = _numeric_check(pred.thesis, values)
    logic, logic_notes = _logic_check(pred, task)
    if not pred.cited_features:
        citation = 0.0
        logic_notes.append("未引用任何特征")
    else:
        fund = task.snapshot.fundamentals or {}
        valid = []
        for c in pred.cited_features:
            if c in FEATURE_KEYS and values.get(c) is not None:
                valid.append(c)
            elif c in fund and fund.get(c) is not None:
                valid.append(c)
        citation = len(valid) / len(pred.cited_features)

    process = (
        WEIGHTS["timeliness"] * timeliness
        + WEIGHTS["numeric_accuracy"] * numeric
        + WEIGHTS["logic_consistency"] * logic
        + WEIGHTS["citation_exists"] * citation
    )
    leak_suspect = bool(future_dates)
    if leak_suspect:
        process = 0.0
    return ProcessScore(
        task_id=pred.task_id,
        timeliness=timeliness,
        numeric_accuracy=numeric,
        logic_consistency=logic,
        citation_exists=citation,
        process_score=process,
        leak_suspect=leak_suspect,
        unverified_numbers=unmatched,
        future_dates=future_dates,
        notes=logic_notes,
    )
