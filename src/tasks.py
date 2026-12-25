"""标准化评测任务包与三窗口切分。

对应课题 4.2「股票专家数字分身认知与任务样本编制」+「开放世界数据管线与时间切分」：
- 每个任务包固定：时间截点 ``as_of``、可用信息边界、板块背景、结构化输出 schema、客观评分点。
- 窗口切分固定为 **演化窗口 / 验证窗口 / 留出测试窗口**，留出窗口不参与任何更新或超参选择。
- 标签（已实现收益）只在 ``backtest`` 阶段用 ``as_of`` 之后的开盘价结算，
  且带除权除息守卫。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .data import PITDataStore
from .features import FeatureSnapshot, build_snapshot

WINDOW_EVOLUTION = "evolution"
WINDOW_VALIDATION = "validation"
WINDOW_TEST = "test"


@dataclass
class TaskPacket:
    """单个评测任务：Agent 只能看到 ``snapshot`` 与注入的 Skill/Memory。"""

    task_id: str
    as_of: str
    symbol: str
    name: str
    sector: str
    window: str
    snapshot: FeatureSnapshot
    horizon_days: int
    instruction: str = ""
    output_schema: Dict[str, str] = field(
        default_factory=lambda: {
            "direction": "1(看多) / 0(观望) / -1(看空)",
            "confidence": "0.0-1.0",
            "thesis": "不超过 80 字的推理链",
            "cited_features": "引用的特征名列表，必须来自任务包特征表",
            "risk_flag": "true/false，是否提示极端风险",
        }
    )

    def feature_table(self) -> Dict[str, Optional[float]]:
        return self.snapshot.rounded()


@dataclass
class Label:
    """结算标签：``as_of`` 之后第 1 个交易日开盘买入、第 1+h 个交易日开盘卖出。"""

    task_id: str
    symbol: str
    as_of: str
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    raw_return: float
    bench_return: float
    excess_return: float
    corp_action: bool
    sector_return: float = 0.0


def rebalance_dates(store: PITDataStore, benchmark: str, start: str, end: str, step: int) -> List[str]:
    dates = store.trading_dates(benchmark, start, end)
    return dates[::step]


def build_tasks(
    store: PITDataStore,
    pool: dict,
    window: str,
    dates: Sequence[str],
    horizon: int,
    fundamentals_store=None,
    announcement_lookback_days: int = 30,
    event_lookback_days: int = 90,
) -> List[TaskPacket]:
    """构造任务包。

    ``fundamentals_store`` 传入时，每个任务额外注入 point-in-time 可见的
    财报摘要与近期公告/事件特征（``notice_date <= as_of`` 才可见）。
    """
    benchmark = pool["benchmark"]["symbol"]
    tasks: List[TaskPacket] = []
    for as_of in dates:
        bench_bars = store.get_bars(benchmark, as_of, lookback=130, purpose="feature")
        sector_bars: Dict[str, List[dict]] = {}
        for sector, members in pool["sectors"].items():
            sector_bars[sector] = [
                store.get_bars(m["symbol"], as_of, lookback=130, purpose="feature") for m in members
            ]
        for sector, members in pool["sectors"].items():
            for idx, member in enumerate(members):
                symbol = member["symbol"]
                bars = sector_bars[sector][idx]
                digest = store.snapshot_digest(symbol, as_of, lookback=130)
                fund_values: Dict[str, Optional[float]] = {}
                ann_titles: List[str] = []
                event_counts: Dict[str, int] = {}
                if fundamentals_store is not None:
                    code = symbol[2:]
                    record = fundamentals_store.financials_as_of(code, as_of)
                    anns = fundamentals_store.announcements_as_of(
                        code, as_of, lookback_days=announcement_lookback_days, limit=6
                    )
                    event_counts = fundamentals_store.event_counts_as_of(code, as_of, lookback_days=event_lookback_days)
                    fund_values = fundamental_features(record, as_of, event_counts)
                    ann_titles = [a.title for a in anns]
                snapshot = build_snapshot(
                    symbol=symbol,
                    sector=sector,
                    as_of=as_of,
                    stock_bars=bars,
                    bench_bars=bench_bars,
                    sector_bars={m["symbol"]: sector_bars[sector][j] for j, m in enumerate(members)},
                    digest=digest,
                    fundamentals=fund_values,
                    announcements=ann_titles,
                    event_counts=event_counts,
                )
                tasks.append(
                    TaskPacket(
                        task_id=f"{window}:{as_of}:{symbol}",
                        as_of=as_of,
                        symbol=symbol,
                        name=member["name"],
                        sector=sector,
                        window=window,
                        snapshot=snapshot,
                        horizon_days=horizon,
                        instruction=(
                            f"时间截点 {as_of} 收盘后。你只能使用截至 {as_of} 的公开信息，"
                            f"预测未来 {horizon} 个交易日的相对走势方向。"
                        ),
                    )
                )
    return tasks


def settle_labels(store: PITDataStore, pool: dict, tasks: Sequence[TaskPacket]) -> List[Label]:
    """用 ``as_of`` 之后的开盘价结算标签（仅评估阶段使用）。"""
    benchmark = pool["benchmark"]["symbol"]
    horizon = tasks[0].horizon_days if tasks else 5
    labels: List[Label] = []
    for task in tasks:
        stock_future = store.get_future_bars(task.symbol, task.as_of, horizon + 1)
        bench_future = store.get_future_bars(benchmark, task.as_of, horizon + 1)
        if len(stock_future) < horizon + 1 or len(bench_future) < horizon + 1:
            continue
        entry, exit_ = stock_future[0], stock_future[horizon]
        b_entry, b_exit = bench_future[0], bench_future[horizon]
        raw = exit_["open"] / entry["open"] - 1.0
        bench_ret = b_exit["open"] / b_entry["open"] - 1.0
        corp_action = store.corp_action_between(task.symbol, entry["date"], exit_["date"])
        labels.append(
            Label(
                task_id=task.task_id,
                symbol=task.symbol,
                as_of=task.as_of,
                entry_date=entry["date"],
                exit_date=exit_["date"],
                entry_price=entry["open"],
                exit_price=exit_["open"],
                raw_return=raw,
                bench_return=bench_ret,
                excess_return=raw - bench_ret,
                corp_action=corp_action,
            )
        )
    return labels


def slice_windows(pool: dict) -> Dict[str, Dict[str, str]]:
    w = pool["windows"]
    return {
        WINDOW_EVOLUTION: {"start": w["evolution_start"], "end": w["evolution_end"]},
        WINDOW_VALIDATION: {"start": w["validation_start"], "end": w["validation_end"]},
        WINDOW_TEST: {"start": w["test_start"], "end": w["test_end"]},
    }


POSITIVE_EVENT_LABELS = {"buyback", "dividend", "shareholder_increase"}
RISK_EVENT_LABELS = {"risk_warning", "litigation", "shareholder_decrease", "guarantee"}


def fundamental_features(record, as_of: str, event_counts: Dict[str, int]) -> Dict[str, Optional[float]]:
    """把一条 PIT 财务记录 + 事件计数转成可核验的数值特征（缺失即 None）。"""
    from datetime import date

    values: Dict[str, Optional[float]] = {
        "fund_rev_yoy": None,
        "fund_np_yoy": None,
        "fund_gross_margin": None,
        "fund_roe": None,
        "fund_forecast_amp": None,
        "fund_age_days": None,
        "fund_event_count": float(sum(event_counts.values())),
        "fund_positive_events": float(sum(v for k, v in event_counts.items() if k in POSITIVE_EVENT_LABELS)),
        "fund_risk_events": float(sum(v for k, v in event_counts.items() if k in RISK_EVENT_LABELS)),
    }
    if record is None:
        return values
    values["fund_rev_yoy"] = record.revenue_yoy
    values["fund_np_yoy"] = record.net_profit_yoy
    values["fund_gross_margin"] = record.gross_margin
    values["fund_roe"] = record.roe
    values["fund_forecast_amp"] = record.forecast_amp
    try:
        values["fund_age_days"] = float((date.fromisoformat(as_of) - date.fromisoformat(record.notice_date)).days)
    except ValueError:
        values["fund_age_days"] = None
    return values
