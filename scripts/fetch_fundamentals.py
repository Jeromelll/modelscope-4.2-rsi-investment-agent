#!/usr/bin/env python3
"""拉取 PIT 财报与公告缓存（东方财富 + 巨潮公开免费接口，无需 Key）。

用法：
    python3 scripts/fetch_fundamentals.py
    python3 scripts/fetch_fundamentals.py --offline   # 只用已有缓存
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fundamentals import (  # noqa: E402
    fetch_announcements,
    fetch_earnings_forecasts,
    fetch_financial_reports,
    resolve_org_id,
)

CACHE = ROOT / "data" / "cache"


def main() -> int:
    parser = argparse.ArgumentParser(description="拉取 PIT 财报与公告缓存")
    parser.add_argument("--config", default=str(ROOT / "configs" / "pool.json"))
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    codes = [m["symbol"][2:] for members in cfg["sectors"].values() for m in members]

    fin_dir = CACHE / "fundamentals"
    ann_dir = CACHE / "announcements"
    fin_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    ok, failed = 0, []
    for code in codes:
        fin_path = fin_dir / f"{code}.json"
        ann_path = ann_dir / f"{code}.json"
        if not fin_path.exists():
            try:
                rows = fetch_financial_reports(code)
                forecasts = fetch_earnings_forecasts(code)
                records = []
                for row in rows:
                    notice = (row.get("NOTICE_DATE") or "")[:10]
                    report = (row.get("REPORTDATE") or "")[:10]
                    update = (row.get("UPDATE_DATE") or "")[:10]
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
                fin_path.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
                print(f"[ok] {code} 财报 {len(records)} 条")
                ok += 1
            except Exception as exc:  # noqa: BLE001
                failed.append(f"{code}/financials: {exc}")
            time.sleep(0.2)
        else:
            ok += 1
        if not ann_path.exists():
            try:
                org_id = resolve_org_id(code)
                items = fetch_announcements(code, org_id, args.start, args.end) if org_id else []
                ann_path.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
                print(f"[ok] {code} 公告 {len(items)} 条")
                ok += 1
            except Exception as exc:  # noqa: BLE001
                failed.append(f"{code}/announcements: {exc}")
            time.sleep(0.2)
        else:
            ok += 1

    print(f"完成：成功 {ok} 项，失败 {len(failed)} 项")
    for item in failed:
        print("  -", item)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
