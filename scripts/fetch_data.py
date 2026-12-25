#!/usr/bin/env python3
"""预拉取公开行情并写入 data/cache（新浪免费接口，无需任何 Key）。

用法：
    python3 scripts/fetch_data.py
    python3 scripts/fetch_data.py --config configs/pool.json --end 2025-12-31
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import adj_path, bars_path, fetch_daily, fetch_sina_adj_factors, save_bars, save_factors  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="拉取公开日线行情（不复权）+ 前复权因子")
    parser.add_argument("--config", default=str(ROOT / "configs" / "pool.json"))
    parser.add_argument("--cache-dir", default=str(ROOT / "data" / "cache"))
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    start = args.start or cfg["windows"]["data_start"]
    end = args.end or cfg["windows"]["data_end"]
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    symbols = [cfg["benchmark"]["symbol"]]
    for members in cfg["sectors"].values():
        symbols.extend(m["symbol"] for m in members)

    ok, failed = 0, []
    for symbol in symbols:
        bpath = bars_path(cache_dir, symbol)
        if not bpath.exists():
            try:
                bars = fetch_daily(symbol, start, end)
                if not bars:
                    failed.append(f"{symbol}: 空数据")
                    continue
                save_bars(bpath, bars)
                print(f"[ok] {symbol} 日线 {len(bars)} 根 {bars[0]['date']}~{bars[-1]['date']}")
                ok += 1
            except Exception as exc:  # noqa: BLE001
                failed.append(f"{symbol}: {exc}")
            time.sleep(0.2)
        else:
            ok += 1
        apath = adj_path(cache_dir, symbol)
        if not apath.exists():
            try:
                factors = fetch_sina_adj_factors(symbol)
                save_factors(apath, factors)
                print(f"[ok] {symbol} 复权因子 {len(factors)} 条")
            except Exception as exc:  # noqa: BLE001
                failed.append(f"{symbol}/adj: {exc}")
            time.sleep(0.2)

    print(f"完成：成功 {ok} 个标的，失败 {len(failed)} 项")
    for item in failed:
        print("  -", item)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
