"""PIT 财报与公告层的防前视测试。

三条红线：
1. 财报可见性只认 ``notice_date``（首次披露日），不得用 ``UPDATE_DATE``（事后修订日）。
2. 公告在披露当日不可见（当日收盘后才公告 → 下一交易日才可用于交易），故 ``date < as_of``。
3. 财报/公告的可见集合必须随 as_of 单调不减，且绝不包含未来披露的记录。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fundamentals import (  # noqa: E402
    AnnouncementRecord,
    FundamentalRecord,
    PITFundamentalsStore,
    classify_event,
)


def _write_cache(cache_dir: Path, code: str, financials: list, announcements: list) -> None:
    (cache_dir / "fundamentals").mkdir(parents=True, exist_ok=True)
    (cache_dir / "announcements").mkdir(parents=True, exist_ok=True)
    (cache_dir / "fundamentals" / f"{code}.json").write_text(json.dumps(financials, ensure_ascii=False), encoding="utf-8")
    (cache_dir / "announcements" / f"{code}.json").write_text(json.dumps(announcements, ensure_ascii=False), encoding="utf-8")


def _store(tmp_path: Path) -> PITFundamentalsStore:
    cache = tmp_path / "cache"
    _write_cache(
        cache,
        "600001",
        [
            {
                "code": "600001",
                "report_date": "2024-12-31",
                "notice_date": "2025-04-25",
                "revenue": 100.0,
                "revenue_yoy": 12.0,
                "net_profit": 20.0,
                "net_profit_yoy": 8.0,
                "gross_margin": 35.0,
                "basic_eps": 1.2,
                "bps": 10.0,
                "roe": 12.0,
                "restated": True,
                "forecast_amp": None,
            },
            {
                "code": "600001",
                "report_date": "2025-03-31",
                "notice_date": "2025-04-29",
                "revenue": 30.0,
                "revenue_yoy": 5.0,
                "net_profit": 6.0,
                "net_profit_yoy": -3.0,
                "gross_margin": 33.0,
                "basic_eps": 0.3,
                "bps": 10.2,
                "roe": 3.0,
                "restated": False,
                "forecast_amp": 6.5,
            },
        ],
        [
            {"code": "600001", "title": "甲公司2025年第一季度报告", "date": "2025-04-29", "category": "PDF", "url": None},
            {"code": "600001", "title": "甲公司关于股份回购的公告", "date": "2025-06-10", "category": "PDF", "url": None},
            {"code": "600001", "title": "甲公司收到交易所问询函的公告", "date": "2025-09-01", "category": "PDF", "url": None},
            {"code": "600001", "title": "甲公司2025年半年度报告", "date": "2025-08-20", "category": "PDF", "url": None},
        ],
    )
    return PITFundamentalsStore(cache_dir=cache, codes=["600001"], offline=True)


def test_financial_visible_only_after_notice_date(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.financials_as_of("600001", "2025-04-24") is None
    rec = store.financials_as_of("600001", "2025-04-25")
    assert rec is not None and rec.report_date == "2024-12-31"
    rec2 = store.financials_as_of("600001", "2025-04-28")
    assert rec2 is not None and rec2.report_date == "2024-12-31"
    rec3 = store.financials_as_of("600001", "2025-04-29")
    assert rec3 is not None and rec3.report_date == "2025-03-31"


def test_restated_values_do_not_leak_earlier(tmp_path: Path) -> None:
    """restated=True 的记录（UPDATE_DATE > NOTICE_DATE）仍只在 NOTICE_DATE 之后可见。"""
    store = _store(tmp_path)
    rec = store.financials_as_of("600001", "2025-04-25")
    assert rec is not None
    assert rec.restated is True
    # 更早的 as_of 看不到任何记录（修订值不得倒灌）
    assert store.financials_as_of("600001", "2025-01-01") is None


def test_announcements_not_visible_on_disclosure_day(tmp_path: Path) -> None:
    store = _store(tmp_path)
    # 披露当日不可见
    anns = store.announcements_as_of("600001", "2025-06-10", lookback_days=30)
    assert all(a.date < "2025-06-10" for a in anns)
    # 次日可见
    anns2 = store.announcements_as_of("600001", "2025-06-11", lookback_days=30)
    titles = [a.title for a in anns2]
    assert any("回购" in t for t in titles)


def test_announcement_visibility_is_monotonic(tmp_path: Path) -> None:
    store = _store(tmp_path)
    prev = set()
    for as_of in ["2025-01-01", "2025-05-01", "2025-07-01", "2025-10-01", "2026-01-01"]:
        cur = {a.title for a in store.announcements_as_of("600001", as_of, lookback_days=3650)}
        assert prev.issubset(cur), f"{as_of} 可见集合回退"
        prev = cur


def test_event_counts_only_before_as_of(tmp_path: Path) -> None:
    store = _store(tmp_path)
    counts = store.event_counts_as_of("600001", "2025-07-01", lookback_days=90)
    assert counts.get("buyback") == 1
    assert "risk_warning" not in counts
    counts2 = store.event_counts_as_of("600001", "2025-10-01", lookback_days=90)
    assert counts2.get("risk_warning") == 1


def test_classify_event_keywords() -> None:
    assert classify_event("甲公司关于股份回购进展的公告") == "buyback"
    assert classify_event("甲公司2025年半年度报告") == "semiannual_report"
    assert classify_event("甲公司关于收到深交所问询函的公告") == "risk_warning"
    assert classify_event("与本次评测无关的通知") is None


def test_fundamentals_audit_reports_no_violation(tmp_path: Path) -> None:
    store = _store(tmp_path)
    for as_of in ["2024-06-30", "2025-04-25", "2025-12-31"]:
        store.financials_as_of("600001", as_of)
        store.announcements_as_of("600001", as_of)
    summary = store.audit_summary()
    assert summary["violations"] == 0
    assert summary["total_financial_records"] == 2
    assert summary["total_announcements"] == 4
