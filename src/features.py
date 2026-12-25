"""确定性特征层：只用 ``as_of`` 及之前的不复权行情计算。

特征清单（全部可被 Agent 引用，并可被 ``verifier`` 逐项核验数值）：
- mom5 / mom20 / mom60      : 5/20/60 交易日收盘动量
- rsi14                     : 14 日 Wilder RSI
- vol20                     : 20 日年化波动率
- ma20_gap / ma60_gap       : 收盘相对 20/60 日均线偏离
- dd20                      : 距 20 日最高点的回撤
- rel_bench_20              : 相对基准（沪深300）20 日超额收益
- rel_sector_20             : 相对所属板块等权指数 20 日超额收益
- sector_mom20              : 板块等权 20 日动量（行业背景）
- bench_mom20               : 基准 20 日动量（市场背景）
- regime                    : 市场状态标签（up / down / range），仅用 as_of 前数据判定
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence


def _closes(bars: Sequence[dict]) -> List[float]:
    return [b["close"] for b in bars]


def _pct_change(series: Sequence[float], lookback: int) -> Optional[float]:
    if len(series) <= lookback:
        return None
    prev, cur = series[-1 - lookback], series[-1]
    if prev <= 0:
        return None
    return cur / prev - 1.0


def rsi_wilder(closes: Sequence[float], period: int = 14) -> Optional[float]:
    if len(closes) < period + 1:
        return None
    gains, losses = [], []
    for i in range(1, period + 1):
        delta = closes[i] - closes[i - 1]
        gains.append(max(delta, 0.0))
        losses.append(max(-delta, 0.0))
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    for i in range(period + 1, len(closes)):
        delta = closes[i] - closes[i - 1]
        avg_gain = (avg_gain * (period - 1) + max(delta, 0.0)) / period
        avg_loss = (avg_loss * (period - 1) + max(-delta, 0.0)) / period
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def annualised_vol(closes: Sequence[float], window: int = 20) -> Optional[float]:
    if len(closes) < window + 1:
        return None
    rets = [closes[i] / closes[i - 1] - 1.0 for i in range(len(closes) - window, len(closes))]
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
    return math.sqrt(var) * math.sqrt(252)


def sma(closes: Sequence[float], window: int) -> Optional[float]:
    if len(closes) < window:
        return None
    return sum(closes[-window:]) / window


def drawdown_from_high(closes: Sequence[float], window: int = 20) -> Optional[float]:
    if len(closes) < window:
        return None
    peak = max(closes[-window:])
    if peak <= 0:
        return None
    return closes[-1] / peak - 1.0


def market_regime(bench_closes: Sequence[float]) -> str:
    """只用 as_of 前数据的市场状态标签。"""
    ma60 = sma(bench_closes, 60)
    mom20 = _pct_change(bench_closes, 20)
    if ma60 is None or mom20 is None:
        return "unknown"
    last = bench_closes[-1]
    if last > ma60 * 1.02 and mom20 > 0.02:
        return "up"
    if last < ma60 * 0.98 and mom20 < -0.02:
        return "down"
    return "range"


@dataclass
class FeatureSnapshot:
    symbol: str
    sector: str
    as_of: str
    values: Dict[str, Optional[float]]
    regime: str
    digest: str
    last_close: float
    # 财报/事件上下文（point-in-time 可见部分；无数据时为空字典）
    fundamentals: Dict[str, Optional[float]] = field(default_factory=dict)
    announcements: List[str] = field(default_factory=list)
    event_counts: Dict[str, int] = field(default_factory=dict)

    def rounded(self) -> Dict[str, Optional[float]]:
        out: Dict[str, Optional[float]] = {}
        for key, val in self.values.items():
            if val is None:
                out[key] = None
            elif key == "rsi14":
                out[key] = round(val, 1)
            elif key in {"vol20"}:
                out[key] = round(val, 4)
            else:
                out[key] = round(val, 4)
        return out

    def merged_table(self) -> Dict[str, Optional[float]]:
        """特征表 = 量价特征 + 财报/事件特征（财报缺失时键值为 None）。"""
        table = self.rounded()
        for key in FUNDAMENTAL_FEATURE_KEYS:
            table[key] = self.fundamentals.get(key)
        return table


FEATURE_KEYS = [
    "mom5",
    "mom20",
    "mom60",
    "rsi14",
    "vol20",
    "ma20_gap",
    "ma60_gap",
    "dd20",
    "rel_bench_20",
    "rel_sector_20",
    "sector_mom20",
    "bench_mom20",
]

# 财报/事件类特征（可选，缺失时为 None）
FUNDAMENTAL_FEATURE_KEYS = [
    "fund_rev_yoy",
    "fund_np_yoy",
    "fund_gross_margin",
    "fund_roe",
    "fund_forecast_amp",
    "fund_age_days",
    "fund_event_count",
    "fund_positive_events",
    "fund_risk_events",
]


def build_snapshot(
    symbol: str,
    sector: str,
    as_of: str,
    stock_bars: Sequence[dict],
    bench_bars: Sequence[dict],
    sector_bars: Dict[str, Sequence[dict]],
    digest: str,
    fundamentals: Optional[Dict[str, Optional[float]]] = None,
    announcements: Optional[List[str]] = None,
    event_counts: Optional[Dict[str, int]] = None,
) -> FeatureSnapshot:
    """由已截断的 K 线构造特征快照（调用方保证全部来自 ``date <= as_of``）。"""
    closes = _closes(stock_bars)
    bench_closes = _closes(bench_bars)
    sector_closes = [_closes(b) for b in sector_bars.values() if len(b) > 0]

    def sector_index_mom(lookback: int) -> Optional[float]:
        vals = [m for m in (_pct_change(c, lookback) for c in sector_closes) if m is not None]
        if not vals:
            return None
        return sum(vals) / len(vals)

    mom20 = _pct_change(closes, 20)
    bench_mom20 = _pct_change(bench_closes, 20)
    sector_mom20 = sector_index_mom(20)
    ma20 = sma(closes, 20)
    ma60 = sma(closes, 60)

    values: Dict[str, Optional[float]] = {
        "mom5": _pct_change(closes, 5),
        "mom20": mom20,
        "mom60": _pct_change(closes, 60),
        "rsi14": rsi_wilder(closes, 14),
        "vol20": annualised_vol(closes, 20),
        "ma20_gap": (closes[-1] / ma20 - 1.0) if ma20 else None,
        "ma60_gap": (closes[-1] / ma60 - 1.0) if ma60 else None,
        "dd20": drawdown_from_high(closes, 20),
        "rel_bench_20": (mom20 - bench_mom20) if (mom20 is not None and bench_mom20 is not None) else None,
        "rel_sector_20": (mom20 - sector_mom20) if (mom20 is not None and sector_mom20 is not None) else None,
        "sector_mom20": sector_mom20,
        "bench_mom20": bench_mom20,
    }
    return FeatureSnapshot(
        symbol=symbol,
        sector=sector,
        as_of=as_of,
        values=values,
        regime=market_regime(bench_closes),
        digest=digest,
        last_close=closes[-1],
        fundamentals=dict(fundamentals or {}),
        announcements=list(announcements or []),
        event_counts=dict(event_counts or {}),
    )
