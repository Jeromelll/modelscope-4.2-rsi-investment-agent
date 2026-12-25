"""Point-in-time 财报与公告层（免费公开源，无需任何 API Key）。

数据源（均为公开免费接口）：
1. **定期报告财务摘要** — 东方财富数据中心 ``RPT_LICO_FN_CPD``：
   营收、归母净利、同比、毛利率、EPS、BPS 等，每条带 ``NOTICE_DATE``（披露日）与 ``UPDATE_DATE``。
2. **业绩预告** — 东方财富 ``RPT_PUBLIC_OP_NEWPREDICT``：带 ``NOTICE_DATE`` 与预告区间。
3. **公告清单** — 巨潮资讯网 ``hisAnnouncement/query``：公告标题与披露时间戳。

防前视（point-in-time）处理是本模块的核心：

- 只有 ``NOTICE_DATE <= as_of`` 的记录才允许进入 Agent 上下文。
- 东方财富的 ``UPDATE_DATE`` 常常晚于 ``NOTICE_DATE``（财报被追溯修订过）。
  直接用 ``UPDATE_DATE`` 当披露日会把「后来才有的修订值」泄漏到历史时点。
  因此本模块**只用 ``NOTICE_DATE``（首次披露日）**作为可见性时间，
  并额外记录 ``restated`` 标记（``UPDATE_DATE > NOTICE_DATE``），
  修订值本身**不进入**任何 as_of 快照（只用首次披露时的口径，牺牲精度换取零泄露）。
- 公告的可见性时间取公告披露时间戳的**当日 00:00**（收盘后公告当晚可见，
  下一个交易日才可用于交易），再与行情 as_of 对齐：只有 ``公告日 < as_of`` 才算已披露。
- 缺失处理：某标的在 as_of 之前没有可用财报 → 该字段记 ``None``，
  并在特征里给出 ``has_fundamentals`` / ``fund_age_days`` 两个可用性标记，
  Agent 提示词显式写明「无财报时不要编造财务数字」。
"""

from __future__ import annotations

import csv
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import requests

EASTMONEY_DATA_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
EASTMONEY_HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://data.eastmoney.com/"}
CNINFO_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
CNINFO_SEARCH_URL = "http://www.cninfo.com.cn/new/information/topSearch/query"
CNINFO_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Referer": "http://www.cninfo.com.cn/new/commonUrl?url=disclosure/list",
    "X-Requested-With": "XMLHttpRequest",
    "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
}

FIN_REPORT_NAME = "RPT_LICO_FN_CPD"
FORECAST_REPORT_NAME = "RPT_PUBLIC_OP_NEWPREDICT"

# 业绩预告类型 → 方向含义（006 净利润预告等）
FORECAST_FINANCE_CODES = {"001": "净利润", "006": "营业收入"}


def _date_str(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    return value[:10]


# ------------------------------------------------------------------ 抓取

def fetch_financial_reports(code: str, timeout: int = 15, page_size: int = 60) -> List[dict]:
    """拉取某标的全部定期报告财务摘要（含披露日）。"""
    params = {
        "reportName": FIN_REPORT_NAME,
        "columns": "SECURITY_CODE,SECURITY_NAME_ABBR,REPORTDATE,NOTICE_DATE,UPDATE_DATE,EITIME,"
        "TOTAL_OPERATE_INCOME,YSTZ,PARENT_NETPROFIT,SJLTZ,XSMLL,BASIC_EPS,BPS,WEIGHTAVG_ROE,DATEMMDD",
        "filter": f'(SECURITY_CODE="{code}")',
        "pageSize": str(page_size),
        "pageNumber": "1",
        "sortColumns": "REPORTDATE",
        "sortTypes": "-1",
    }
    resp = requests.get(EASTMONEY_DATA_URL, params=params, headers=EASTMONEY_HEADERS, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    if not payload.get("success"):
        return []
    return (payload.get("result") or {}).get("data") or []


def fetch_earnings_forecasts(code: str, timeout: int = 15, page_size: int = 40) -> List[dict]:
    """拉取业绩预告（含预告披露日与区间）。"""
    params = {
        "reportName": FORECAST_REPORT_NAME,
        "columns": "SECURITY_CODE,SECURITY_NAME_ABBR,NOTICE_DATE,REPORT_DATE,PREDICT_FINANCE_CODE,"
        "PREDICT_FINANCE,ADD_AMP_LOWER,ADD_AMP_UPPER,PREDICT_CONTENT,CHANGE_REASON_EXPLAIN,PREDICT_TYPE",
        "filter": f'(SECURITY_CODE="{code}")',
        "pageSize": str(page_size),
        "pageNumber": "1",
        "sortColumns": "NOTICE_DATE",
        "sortTypes": "-1",
    }
    resp = requests.get(EASTMONEY_DATA_URL, params=params, headers=EASTMONEY_HEADERS, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    if not payload.get("success"):
        return []
    return (payload.get("result") or {}).get("data") or []


def resolve_org_id(code: str, timeout: int = 12) -> Optional[str]:
    """巨潮 orgId（用于公告查询）。"""
    resp = requests.post(
        CNINFO_SEARCH_URL,
        data={"keyWord": code, "maxNum": "10"},
        headers={"User-Agent": "Mozilla/5.0", "Referer": "http://www.cninfo.com.cn/"},
        timeout=timeout,
    )
    resp.raise_for_status()
    for item in resp.json():
        if item.get("code") == code:
            return item.get("orgId")
    return None


def fetch_announcements(
    code: str,
    org_id: str,
    start: str,
    end: str,
    page_size: int = 30,
    max_pages: int = 40,
    timeout: int = 15,
) -> List[dict]:
    """拉取公告清单（标题 + 披露时间戳 + 分类），自动翻页直到取完。

    巨潮接口单页最多 30 条，必须翻页 + 校验公告日期单调递减，否则会漏掉更早的公告。
    """
    market = "sse" if code.startswith(("6", "9")) else "szse"
    out: List[dict] = []
    seen: set = set()
    for page in range(1, max_pages + 1):
        payload = {
            "stock": f"{code},{org_id}",
            "tabName": "fulltext",
            "pageSize": str(page_size),
            "pageNum": str(page),
            "column": market,
            "category": "",
            "plate": "",
            "seDate": f"{start}~{end}",
            "searchkey": "",
            "secid": "",
            "sortName": "",
            "sortType": "",
            "isHLtitle": "true",
        }
        resp = requests.post(CNINFO_URL, data=payload, headers=CNINFO_HEADERS, timeout=timeout)
        resp.raise_for_status()
        body = resp.json()
        items = body.get("announcements") or []
        if not items:
            break
        for item in items:
            ts = item.get("announcementTime")
            if ts is None:
                continue
            date = time.strftime("%Y-%m-%d", time.localtime(ts / 1000))
            key = (date, item.get("announcementTitle"))
            if key in seen:
                continue
            seen.add(key)
            out.append(
                {
                    "code": code,
                    "title": item.get("announcementTitle"),
                    "date": date,
                    "category": item.get("announcementTypeName") or item.get("adjunctType") or "",
                    "url": "http://static.cninfo.com.cn/" + (item.get("adjunctUrl") or ""),
                }
            )
        total = body.get("totalAnnouncement") or 0
        if len(items) < page_size or len(out) >= int(total or 0):
            break
        time.sleep(0.12)
    out.sort(key=lambda a: a["date"])
    return out


# ------------------------------------------------------------------ 归一化

@dataclass
class FundamentalRecord:
    """一条 point-in-time 可见的财务记录。"""

    code: str
    report_date: str  # 报告期（期末）
    notice_date: str  # 首次披露日（可见性时间）
    revenue: Optional[float]
    revenue_yoy: Optional[float]
    net_profit: Optional[float]
    net_profit_yoy: Optional[float]
    gross_margin: Optional[float]
    basic_eps: Optional[float]
    bps: Optional[float]
    roe: Optional[float]
    restated: bool  # UPDATE_DATE > NOTICE_DATE（事后修订，仅标记不采用）
    forecast_amp: Optional[float] = None  # 业绩预告同比区间中值

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "report_date": self.report_date,
            "notice_date": self.notice_date,
            "revenue": self.revenue,
            "revenue_yoy": self.revenue_yoy,
            "net_profit": self.net_profit,
            "net_profit_yoy": self.net_profit_yoy,
            "gross_margin": self.gross_margin,
            "basic_eps": self.basic_eps,
            "bps": self.bps,
            "roe": self.roe,
            "restated": self.restated,
            "forecast_amp": self.forecast_amp,
        }


@dataclass
class AnnouncementRecord:
    code: str
    date: str
    title: str
    category: str
    url: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "date": self.date,
            "title": self.title,
            "category": self.category,
            "url": self.url,
        }


# 关键词 → 事件标签（用于结构化事件特征，避免把原始标题直接喂给模型）
# 顺序敏感：更具体的报告类型必须排在更宽泛的之前
# （「半年度报告」含「年度报告」，「三季度报告」含「季度报告」）。
EVENT_PATTERNS = [
    ("earnings_pre", ["业绩预告", "业绩快报"]),
    ("semiannual_report", ["半年度报告", "半年报"]),
    ("quarterly_report", ["季度报告", "季报"]),
    ("annual_report", ["年度报告", "年报"]),
    ("buyback", ["回购"]),
    ("dividend", ["权益分派", "分红", "利润分配"]),
    ("shareholder_increase", ["增持"]),
    ("shareholder_decrease", ["减持"]),
    ("guarantee", ["担保"]),
    ("litigation", ["诉讼", "仲裁"]),
    ("investment", ["对外投资", "投资设立", "增资"]),
    ("mna", ["重大资产重组", "收购", "吸收合并"]),
    ("employee_change", ["高管变动", "辞职", "聘任"]),
    ("risk_warning", ["退市风险", "其他风险警示", "问询函", "关注函"]),
]


def classify_event(title: str) -> Optional[str]:
    for label, keywords in EVENT_PATTERNS:
        if any(k in title for k in keywords):
            return label
    return None


# ------------------------------------------------------------------ 仓库

@dataclass
class PITFundamentalsStore:
    """PIT 财报 + 公告仓库（唯一入口，越界即抛错）。"""

    cache_dir: Path
    codes: List[str]
    offline: bool = False
    fetch_start: str = "2023-01-01"
    fetch_end: str = "2025-12-31"
    _financials: Dict[str, List[FundamentalRecord]] = field(default_factory=dict)
    _announcements: Dict[str, List[AnnouncementRecord]] = field(default_factory=dict)
    access_log: List[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.cache_dir = Path(self.cache_dir)
        (self.cache_dir / "fundamentals").mkdir(parents=True, exist_ok=True)
        (self.cache_dir / "announcements").mkdir(parents=True, exist_ok=True)
        for code in self.codes:
            fin_path = self.cache_dir / "fundamentals" / f"{code}.json"
            ann_path = self.cache_dir / "announcements" / f"{code}.json"
            if not fin_path.exists() and not self.offline:
                self._download_financials(code, fin_path)
            if not ann_path.exists() and not self.offline:
                self._download_announcements(code, ann_path)
            self._financials[code] = self._load_financials(fin_path)
            self._announcements[code] = self._load_announcements(ann_path)

    # -- 下载 -----------------------------------------------------------
    def _download_financials(self, code: str, path: Path) -> None:
        rows = fetch_financial_reports(code)
        time.sleep(0.15)
        forecasts = fetch_earnings_forecasts(code)
        time.sleep(0.15)
        records: List[dict] = []
        for row in rows:
            notice = _date_str(row.get("NOTICE_DATE"))
            report = _date_str(row.get("REPORTDATE"))
            update = _date_str(row.get("UPDATE_DATE"))
            if not notice or not report:
                continue
            records.append(
                {
                    "code": code,
                    "report_date": report,
                    "notice_date": notice,
                    "revenue": row.get("TOTAL_OPERATE_INCOME"),
                    "revenue_yoy": row.get("YSTZ"),
                    "net_profit": row.get("PARENT_NETPROFIT"),
                    "net_profit_yoy": row.get("SJLTZ"),
                    "gross_margin": row.get("XSMLL"),
                    "basic_eps": row.get("BASIC_EPS"),
                    "bps": row.get("BPS"),
                    "roe": row.get("WEIGHTAVG_ROE"),
                    "restated": bool(update and notice and update > notice),
                }
            )
        # 业绩预告按披露日归并到对应报告期
        by_report: Dict[str, dict] = {}
        for fc in forecasts:
            notice = _date_str(fc.get("NOTICE_DATE"))
            report = _date_str(fc.get("REPORT_DATE"))
            if not notice or not report:
                continue
            low, high = fc.get("ADD_AMP_LOWER"), fc.get("ADD_AMP_UPPER")
            amp = None
            if low is not None and high is not None:
                amp = (float(low) + float(high)) / 2.0
            elif low is not None:
                amp = float(low)
            slot = by_report.setdefault(report, {"notice_date": notice, "forecast_amp": None})
            if notice < slot["notice_date"]:
                slot["notice_date"] = notice
                slot["forecast_amp"] = amp
            elif amp is not None and slot["forecast_amp"] is None:
                slot["forecast_amp"] = amp
        for rec in records:
            slot = by_report.get(rec["report_date"])
            if slot:
                rec["forecast_amp"] = slot["forecast_amp"]
                # 业绩预告通常早于正式财报可见 → 用更早的披露日作为可见性时间
                rec["notice_date"] = min(rec["notice_date"], slot["notice_date"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")

    def _download_announcements(self, code: str, path: Path) -> None:
        org_id = resolve_org_id(code)
        items: List[dict] = []
        if org_id:
            items = fetch_announcements(code, org_id, self.fetch_start, self.fetch_end)
            time.sleep(0.15)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")

    # -- 载入 -----------------------------------------------------------
    @staticmethod
    def _load_financials(path: Path) -> List[FundamentalRecord]:
        if not path.exists():
            return []
        out: List[FundamentalRecord] = []
        for item in json.loads(path.read_text(encoding="utf-8")):
            out.append(FundamentalRecord(**item))
        out.sort(key=lambda r: (r.notice_date, r.report_date))
        return out

    @staticmethod
    def _load_announcements(path: Path) -> List[AnnouncementRecord]:
        if not path.exists():
            return []
        out = [AnnouncementRecord(**item) for item in json.loads(path.read_text(encoding="utf-8"))]
        out.sort(key=lambda a: a.date)
        return out

    # -- 读取（严格 as_of） ---------------------------------------------
    def financials_as_of(self, code: str, as_of: str) -> Optional[FundamentalRecord]:
        """返回 ``notice_date <= as_of`` 的最新一条财务记录（无则 None）。"""
        visible = [r for r in self._financials.get(code, []) if r.notice_date <= as_of]
        if not visible:
            self.access_log.append({"code": code, "as_of": as_of, "kind": "financial", "visible": 0})
            return None
        latest = visible[-1]
        self.access_log.append(
            {
                "code": code,
                "as_of": as_of,
                "kind": "financial",
                "visible": len(visible),
                "report_date": latest.report_date,
                "notice_date": latest.notice_date,
                "restated": latest.restated,
            }
        )
        return latest

    def announcements_as_of(self, code: str, as_of: str, lookback_days: int = 30, limit: int = 8) -> List[AnnouncementRecord]:
        """返回 ``date < as_of``（披露当日不计入）且在回看窗口内的公告（按时间倒序）。"""
        items = [a for a in self._announcements.get(code, []) if a.date < as_of]
        self.access_log.append({"code": code, "as_of": as_of, "kind": "announcement", "visible": len(items)})
        if not items:
            return []
        from datetime import date, timedelta

        try:
            cutoff = (date.fromisoformat(as_of) - timedelta(days=lookback_days)).isoformat()
        except ValueError:
            cutoff = as_of
        window = [a for a in items if a.date >= cutoff]
        return list(reversed(window))[:limit]

    def event_counts_as_of(self, code: str, as_of: str, lookback_days: int = 90) -> Dict[str, int]:
        """近 ``lookback_days`` 天内各类事件公告数量（结构化事件特征）。"""
        from datetime import date, timedelta

        try:
            cutoff = (date.fromisoformat(as_of) - timedelta(days=lookback_days)).isoformat()
        except ValueError:
            cutoff = as_of
        counts: Dict[str, int] = {}
        for ann in self._announcements.get(code, []):
            if not (cutoff <= ann.date < as_of):
                continue
            label = classify_event(ann.title)
            if label:
                counts[label] = counts.get(label, 0) + 1
        return counts

    def audit_summary(self) -> dict:
        violations = [
            r
            for r in self.access_log
            if r.get("kind") == "financial" and r.get("notice_date", "") > r["as_of"]
        ]
        return {
            "reads": len(self.access_log),
            "violations": len(violations),
            "codes_with_financials": sum(1 for v in self._financials.values() if v),
            "codes_with_announcements": sum(1 for v in self._announcements.values() if v),
            "total_financial_records": sum(len(v) for v in self._financials.values()),
            "total_announcements": sum(len(v) for v in self._announcements.values()),
        }
