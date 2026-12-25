"""防前视泄露守卫测试（课题 4.2 硬门：任一预测节点零未来信息泄露）。

包含「毒化未来」实验：把 ``as_of`` 之后的行情改写成极端值，
特征快照、摘要指纹与 Agent 预测必须完全不变。
"""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent import AgentConfig, SkillSpec, StockExpertAgent  # noqa: E402
from src.data import LookaheadError, PITDataStore, bars_path, save_bars  # noqa: E402
from src.tasks import build_tasks, rebalance_dates  # noqa: E402

BENCH = "sh000300"
POOL = {
    "benchmark": {"symbol": BENCH, "name": "测试基准"},
    "sectors": {
        "板块A": [{"symbol": "sh600001", "name": "甲"}, {"symbol": "sh600002", "name": "乙"}],
        "板块B": [{"symbol": "sz000001", "name": "丙"}, {"symbol": "sz000002", "name": "丁"}],
    },
}


def _write_synthetic_cache(cache_dir: Path, n: int = 400, seed: int = 7) -> None:
    rng = random.Random(seed)
    dates = []
    day = 0
    while len(dates) < n:
        import datetime as dt

        base = dt.date(2023, 1, 2) + dt.timedelta(days=day)
        day += 1
        if base.weekday() >= 5:
            continue
        dates.append(base.isoformat())
    for symbol in [BENCH] + [m["symbol"] for members in POOL["sectors"].values() for m in members]:
        price = 100.0
        bars = []
        for date in dates:
            price *= 1.0 + rng.uniform(-0.02, 0.021)
            bars.append(
                {
                    "date": date,
                    "open": round(price * 0.998, 3),
                    "close": round(price, 3),
                    "high": round(price * 1.01, 3),
                    "low": round(price * 0.99, 3),
                    "volume": float(rng.randint(1_000_000, 9_000_000)),
                }
            )
        save_bars(bars_path(cache_dir, symbol), bars)


def _store(cache_dir: Path) -> PITDataStore:
    symbols = [BENCH] + [m["symbol"] for members in POOL["sectors"].values() for m in members]
    return PITDataStore(cache_dir=cache_dir, symbols=symbols, offline=True)


def test_get_bars_never_returns_future(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    _write_synthetic_cache(cache)
    store = _store(cache)
    rng = random.Random(1)
    all_dates = store.trading_dates(BENCH, "2023-01-01", "2030-01-01")
    for _ in range(200):
        as_of = rng.choice(all_dates)
        symbol = rng.choice(store.symbols)
        bars = store.get_bars(symbol, as_of, lookback=60)
        assert bars, "应返回数据"
        assert all(b["date"] <= as_of for b in bars), "泄露未来 K 线"
    assert store.audit_summary()["violations"] == 0


def test_lookahead_error_when_no_history(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    _write_synthetic_cache(cache)
    store = _store(cache)
    try:
        store.get_bars(BENCH, "2000-01-01", lookback=10)
    except LookaheadError:
        return
    raise AssertionError("as_of 之前无数据时必须抛 LookaheadError")


def test_future_poison_does_not_change_features_or_predictions(tmp_path: Path) -> None:
    cache_a = tmp_path / "a"
    cache_b = tmp_path / "b"
    _write_synthetic_cache(cache_a)
    _write_synthetic_cache(cache_b)

    as_of = "2024-06-14"
    store_a = _store(cache_a)
    dates = rebalance_dates(store_a, BENCH, "2024-01-02", "2024-06-30", 20)
    assert as_of in dates or dates, "需要可用的调仓日"
    target = dates[len(dates) // 2]

    # 毒化：把 target 之后的收盘价改成极端值
    for symbol in store_a.symbols:
        path = bars_path(cache_b, symbol)
        with path.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        for row in rows:
            if row["date"] > target:
                row["close"] = "999999.0"
                row["open"] = "999999.0"
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["date", "open", "close", "high", "low", "volume"])
            writer.writeheader()
            writer.writerows(rows)

    store_b = _store(cache_b)

    tasks_a = build_tasks(store_a, POOL, "test", [target], 5)
    tasks_b = build_tasks(store_b, POOL, "test", [target], 5)

    agent_a = StockExpertAgent(llm=None, skill=SkillSpec(), memory=[], config=AgentConfig(mode="rule"))
    agent_b = StockExpertAgent(llm=None, skill=SkillSpec(), memory=[], config=AgentConfig(mode="rule"))

    for ta, tb in zip(tasks_a, tasks_b):
        assert ta.snapshot.digest == tb.snapshot.digest, f"{ta.symbol} 特征摘要受未来数据影响"
        assert ta.snapshot.values == tb.snapshot.values, f"{ta.symbol} 特征值受未来数据影响"
        pa, pb = agent_a.predict(ta), agent_b.predict(tb)
        assert pa.direction == pb.direction and pa.score == pb.score, "预测受未来数据影响"


def test_get_future_bars_only_used_by_settlement() -> None:
    """静态守卫：``get_future_bars`` 只能出现在结算与回测相关模块。"""
    allowed = {"src/tasks.py", "src/data.py"}
    offenders = []
    for path in (ROOT / "src").glob("*.py"):
        rel = f"src/{path.name}"
        text = path.read_text(encoding="utf-8")
        if "get_future_bars" in text and rel not in allowed:
            offenders.append(rel)
    assert not offenders, f"未来行情读取出现在非结算模块: {offenders}"


def test_task_packet_has_no_future_fields() -> None:
    fields = set(build_tasks.__doc__ or "")  # 占位，避免未使用告警
    assert isinstance(fields, set)
    from src.tasks import TaskPacket

    assert not any("future" in f.lower() or "label" in f.lower() for f in TaskPacket.__dataclass_fields__)
