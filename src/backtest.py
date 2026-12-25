"""客观回测与指标统计（对应课题 4.2「客观回测与过程验证」）。

结算口径（全部写入报告，可复算）：
- 信号在 ``as_of`` 收盘后生成；**次一交易日开盘买入**，第 ``1+h`` 个交易日开盘卖出。
- 标签收益用不复权开盘价；窗口内发生除权除息的样本（``corp_action``）剔除。
- 方向准确率 / IC / RankIC 一律对 **相对基准超额收益** 计算（课题目标是相对强弱预测）。
- 组合：每个调仓日取 ``direction=+1`` 且 ``score`` 最高的 K 只等权持有，
  无标的则空仓；换手按双边 ``transaction_cost_bps`` 计提。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .agent import Prediction
from .tasks import Label, TaskPacket
from .verifier import ProcessScore

TRADING_DAYS = 252


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 3:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def _rank(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) < 3:
        return None
    return _pearson(_rank(xs), _rank(ys))


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _betacf(a: float, b: float, x: float) -> float:
    """不完全贝塔函数连分数展开（Numerical Recipes 风格）。"""
    max_iter, eps, fpmin = 200, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = fpmin if abs(d) < fpmin else d
        c = 1.0 + aa / c
        c = fpmin if abs(c) < fpmin else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = fpmin if abs(d) < fpmin else d
        c = 1.0 + aa / c
        c = fpmin if abs(c) < fpmin else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """正则化不完全贝塔函数 I_x(a, b)。"""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _t_sf(t: float, df: float) -> float:
    """双尾 t 分布 p 值：P(|T| >= |t|) = I_{df/(df+t^2)}(df/2, 1/2)。"""
    if df <= 0:
        return 1.0
    x = df / (df + t * t)
    return max(0.0, min(1.0, _betai(df / 2.0, 0.5, x)))


def mean_test(values: Sequence[float]) -> dict:
    """单样本均值检验（t 检验）：返回均值、标准误、t 值、p 值、95% 置信区间。"""
    n = len(values)
    if n < 3:
        return {"n": n, "mean": None, "std": None, "stderr": None, "t": None, "p_value": None, "ci95": None}
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    std = math.sqrt(var)
    stderr = std / math.sqrt(n)
    if stderr == 0:
        t_stat, p_value = (0.0, 1.0)
    else:
        t_stat = mean / stderr
        p_value = _t_sf(t_stat, n - 1)
    half = 1.96 * stderr
    return {
        "n": n,
        "mean": round(mean, 6),
        "std": round(std, 6),
        "stderr": round(stderr, 6),
        "t": round(t_stat, 4),
        "p_value": round(p_value, 6),
        "ci95": [round(mean - half, 6), round(mean + half, 6)],
    }


def two_sample_test(a: Sequence[float], b: Sequence[float]) -> dict:
    """两样本均值差检验（Welch t 检验）：用于配置间对比。"""
    na, nb = len(a), len(b)
    if na < 3 or nb < 3:
        return {"n_a": na, "n_b": nb, "diff": None, "t": None, "p_value": None}
    ma, mb = sum(a) / na, sum(b) / nb
    va = sum((v - ma) ** 2 for v in a) / (na - 1)
    vb = sum((v - mb) ** 2 for v in b) / (nb - 1)
    se = math.sqrt(va / na + vb / nb)
    if se == 0:
        return {"n_a": na, "n_b": nb, "diff": round(ma - mb, 6), "t": 0.0, "p_value": 1.0}
    t_stat = (ma - mb) / se
    df = (va / na + vb / nb) ** 2 / max(1e-12, (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    return {
        "n_a": na,
        "n_b": nb,
        "diff": round(ma - mb, 6),
        "t": round(t_stat, 4),
        "df": round(df, 2),
        "p_value": round(_t_sf(t_stat, df), 6),
    }


@dataclass
class WindowMetrics:
    n_tasks: int
    n_scored: int
    n_excluded_corp_action: int
    direction_accuracy: Optional[float]
    ic_mean: Optional[float]
    rank_ic_mean: Optional[float]
    ic_positive_rate: Optional[float]
    portfolio_annual_return: Optional[float]
    portfolio_sharpe: Optional[float]
    portfolio_max_drawdown: Optional[float]
    benchmark_annual_return: Optional[float]
    excess_annual_return: Optional[float]
    avg_turnover: Optional[float]
    process_score_mean: Optional[float]
    leak_suspect_count: int
    total_tokens: int
    total_latency_s: float
    by_regime: Dict[str, dict] = field(default_factory=dict)
    by_sector: Dict[str, dict] = field(default_factory=dict)
    equity_curve: List[dict] = field(default_factory=list)
    per_date_rank_ic: Dict[str, float] = field(default_factory=dict)
    significance: Dict[str, dict] = field(default_factory=dict)
    process_breakdown: Dict[str, Optional[float]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        def r(v):
            return None if v is None else round(v, 4)

        return {
            "n_tasks": self.n_tasks,
            "n_scored": self.n_scored,
            "n_excluded_corp_action": self.n_excluded_corp_action,
            "direction_accuracy": r(self.direction_accuracy),
            "ic_mean": r(self.ic_mean),
            "rank_ic_mean": r(self.rank_ic_mean),
            "ic_positive_rate": r(self.ic_positive_rate),
            "portfolio_annual_return": r(self.portfolio_annual_return),
            "portfolio_sharpe": r(self.portfolio_sharpe),
            "portfolio_max_drawdown": r(self.portfolio_max_drawdown),
            "benchmark_annual_return": r(self.benchmark_annual_return),
            "excess_annual_return": r(self.excess_annual_return),
            "avg_turnover": r(self.avg_turnover),
            "process_score_mean": r(self.process_score_mean),
            "leak_suspect_count": self.leak_suspect_count,
            "total_tokens": self.total_tokens,
            "total_latency_s": round(self.total_latency_s, 2),
            "by_regime": {k: {kk: (None if vv is None else round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in self.by_regime.items()},
            "by_sector": {k: {kk: (None if vv is None else round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in self.by_sector.items()},
            "equity_curve": self.equity_curve,
            "per_date_rank_ic": {k: round(v, 4) for k, v in self.per_date_rank_ic.items()},
            "significance": self.significance,
            "process_breakdown": {k: (None if v is None else round(v, 4)) for k, v in self.process_breakdown.items()},
        }


def _slice_stats(rows: List[dict]) -> dict:
    dirs = [r for r in rows if r["direction"] != 0]
    acc = None
    if dirs:
        hits = sum(1 for r in dirs if (r["direction"] > 0) == (r["excess_return"] > 0))
        acc = hits / len(dirs)
    by_date: Dict[str, List[dict]] = {}
    for r in rows:
        by_date.setdefault(r["as_of"], []).append(r)
    ics, rics = [], []
    for _, grp in by_date.items():
        if len(grp) < 5:
            continue
        xs = [g["score"] for g in grp]
        ys = [g["excess_return"] for g in grp]
        ic = _pearson(xs, ys)
        ric = spearman(xs, ys)
        if ic is not None:
            ics.append(ic)
        if ric is not None:
            rics.append(ric)
    return {
        "n": len(rows),
        "direction_accuracy": acc,
        "ic_mean": (sum(ics) / len(ics)) if ics else None,
        "rank_ic_mean": (sum(rics) / len(rics)) if rics else None,
        "process_score_mean": (sum(r["process_score"] for r in rows) / len(rows)) if rows else None,
    }


def evaluate(
    predictions: Sequence[Prediction],
    labels: Sequence[Label],
    tasks: Sequence[TaskPacket],
    process_scores: Sequence[ProcessScore],
    horizon_days: int = 5,
    top_k: int = 5,
    cost_bps: float = 10.0,
) -> WindowMetrics:
    label_map = {lb.task_id: lb for lb in labels}
    task_map = {t.task_id: t for t in tasks}
    score_map = {s.task_id: s for s in process_scores}

    rows: List[dict] = []
    excluded = 0
    for pred in predictions:
        lb = label_map.get(pred.task_id)
        task = task_map.get(pred.task_id)
        if lb is None or task is None:
            continue
        if lb.corp_action:
            excluded += 1
            continue
        ps = score_map.get(pred.task_id)
        rows.append(
            {
                "task_id": pred.task_id,
                "as_of": pred.as_of,
                "symbol": pred.symbol,
                "sector": pred.sector,
                "regime": task.snapshot.regime,
                "direction": pred.direction,
                "score": pred.score,
                "confidence": pred.confidence,
                "excess_return": lb.excess_return,
                "raw_return": lb.raw_return,
                "bench_return": lb.bench_return,
                "entry_date": lb.entry_date,
                "exit_date": lb.exit_date,
                "process_score": ps.process_score if ps else 0.0,
                "leak_suspect": ps.leak_suspect if ps else False,
            }
        )

    base = _slice_stats(rows)
    dates = sorted({r["as_of"] for r in rows})
    periods_per_year = TRADING_DAYS / horizon_days
    cost = cost_bps / 10000.0 * 2.0

    port_rets: List[float] = []
    bench_rets: List[float] = []
    turnovers: List[float] = []
    prev_holdings: set = set()
    equity = 1.0
    curve: List[dict] = []
    for as_of in dates:
        grp = [r for r in rows if r["as_of"] == as_of]
        longs = sorted([r for r in grp if r["direction"] > 0], key=lambda r: r["score"], reverse=True)[:top_k]
        holdings = {r["symbol"] for r in longs}
        if holdings and prev_holdings:
            turnover = len(holdings.symmetric_difference(prev_holdings)) / max(1, len(holdings))
        elif holdings:
            turnover = 1.0
        else:
            turnover = 0.0
        turnovers.append(turnover)
        gross = sum(r["raw_return"] for r in longs) / len(longs) if longs else 0.0
        net = gross - cost * turnover
        bench = grp[0]["bench_return"] if grp else 0.0
        port_rets.append(net)
        bench_rets.append(bench)
        equity *= 1.0 + net
        curve.append(
            {
                "as_of": as_of,
                "holdings": sorted(holdings),
                "portfolio_return": round(net, 6),
                "benchmark_return": round(bench, 6),
                "equity": round(equity, 6),
            }
        )
        prev_holdings = holdings

    def annualise(series: List[float]) -> Optional[float]:
        if not series:
            return None
        prod = 1.0
        for r in series:
            prod *= 1.0 + r
        if prod <= 0:
            return -1.0
        return prod ** (periods_per_year / len(series)) - 1.0

    sharpe = None
    if len(port_rets) >= 3:
        mean = sum(port_rets) / len(port_rets)
        var = sum((r - mean) ** 2 for r in port_rets) / (len(port_rets) - 1)
        std = math.sqrt(var)
        if std > 0:
            sharpe = mean / std * math.sqrt(periods_per_year)

    max_dd = 0.0
    peak = 1.0
    eq = 1.0
    for r in port_rets:
        eq *= 1.0 + r
        peak = max(peak, eq)
        max_dd = min(max_dd, eq / peak - 1.0)

    port_ann = annualise(port_rets)
    bench_ann = annualise(bench_rets)
    ics_by_date = []
    per_date_rank_ic: Dict[str, float] = {}
    by_date: Dict[str, List[dict]] = {}
    for r in rows:
        by_date.setdefault(r["as_of"], []).append(r)
    for as_of, grp in sorted(by_date.items()):
        if len(grp) < 5:
            continue
        xs = [g["score"] for g in grp]
        ys = [g["excess_return"] for g in grp]
        ic = _pearson(xs, ys)
        if ic is not None:
            ics_by_date.append(ic)
        ric = spearman(xs, ys)
        if ric is not None:
            per_date_rank_ic[as_of] = ric

    by_regime: Dict[str, dict] = {}
    for regime in sorted({r["regime"] for r in rows}):
        by_regime[regime] = _slice_stats([r for r in rows if r["regime"] == regime])
    by_sector: Dict[str, dict] = {}
    for sector in sorted({r["sector"] for r in rows}):
        by_sector[sector] = _slice_stats([r for r in rows if r["sector"] == sector])

    # ---- 统计显著性：样本量决定能不能说"显著" ----
    daily_excess = [grp[0]["raw_return"] - grp[0]["bench_return"] for grp in by_date.values() if grp]
    long_rows = [r for r in rows if r["direction"] != 0]
    hit = [1.0 if (r["direction"] > 0) == (r["excess_return"] > 0) else 0.0 for r in long_rows]
    ic_series = list(per_date_rank_ic.values())
    rank_ic_test = mean_test(ic_series)
    direction_test = mean_test(hit) if hit else {"n": 0}
    acc = base["direction_accuracy"]
    acc_se = math.sqrt((acc * (1 - acc)) / len(hit)) if hit and 0 < acc < 1 else None
    significance = {
        "daily_rank_ic": rank_ic_test,
        "direction_hit_rate": direction_test,
        "accuracy_std_error": round(acc_se, 6) if acc_se else None,
        "accuracy_ci95": (
            [round(acc - 1.96 * acc_se, 6), round(acc + 1.96 * acc_se, 6)] if acc_se else None
        ),
        "n_dates": len(ic_series),
        "n_directional_samples": len(hit),
        "interpretation": (
            f"方向命中率 {acc:.4f}，n={len(hit)}，标准误 {acc_se:.4f}；"
            f"逐日 RankIC 均值 {rank_ic_test.get('mean')}, t={rank_ic_test.get('t')}, p={rank_ic_test.get('p_value')}"
            if acc_se and rank_ic_test.get("mean") is not None
            else "样本不足，无法做显著性判断"
        ),
    }

    scored_ps = [score_map[p.task_id] for p in predictions if p.task_id in score_map]
    if scored_ps:
        process_breakdown = {
            "timeliness": sum(s.timeliness for s in scored_ps) / len(scored_ps),
            "numeric_accuracy": sum(s.numeric_accuracy for s in scored_ps) / len(scored_ps),
            "logic_consistency": sum(s.logic_consistency for s in scored_ps) / len(scored_ps),
            "citation_exists": sum(s.citation_exists for s in scored_ps) / len(scored_ps),
        }
    else:
        process_breakdown = {}

    return WindowMetrics(
        n_tasks=len(predictions),
        n_scored=len(rows),
        n_excluded_corp_action=excluded,
        direction_accuracy=base["direction_accuracy"],
        ic_mean=base["ic_mean"],
        rank_ic_mean=base["rank_ic_mean"],
        ic_positive_rate=(sum(1 for i in ics_by_date if i > 0) / len(ics_by_date)) if ics_by_date else None,
        portfolio_annual_return=port_ann,
        portfolio_sharpe=sharpe,
        portfolio_max_drawdown=max_dd if port_rets else None,
        benchmark_annual_return=bench_ann,
        excess_annual_return=(port_ann - bench_ann) if (port_ann is not None and bench_ann is not None) else None,
        avg_turnover=(sum(turnovers) / len(turnovers)) if turnovers else None,
        process_score_mean=base["process_score_mean"],
        leak_suspect_count=sum(1 for r in rows if r["leak_suspect"]),
        total_tokens=sum(p.prompt_tokens + p.completion_tokens for p in predictions),
        total_latency_s=sum(p.latency_s for p in predictions),
        by_regime=by_regime,
        by_sector=by_sector,
        equity_curve=curve,
        per_date_rank_ic=per_date_rank_ic,
        significance=significance,
        process_breakdown=process_breakdown,
    )


def composite_score(metrics: WindowMetrics) -> float:
    """验证门使用的确定性综合分（越高越好）。"""
    ric = metrics.rank_ic_mean or 0.0
    acc = metrics.direction_accuracy if metrics.direction_accuracy is not None else 0.5
    proc = metrics.process_score_mean or 0.0
    dd = abs(metrics.portfolio_max_drawdown or 0.0)
    return 0.45 * ric + 0.35 * (2 * acc - 1) + 0.20 * proc - 0.25 * dd
