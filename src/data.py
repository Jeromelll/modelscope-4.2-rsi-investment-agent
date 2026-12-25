"""Point-in-time 行情数据层。

设计要点（对应课题 4.2「开放世界数据管线与时间切分」）：

1. 数据源全部为公开免费接口，**不需要任何 API Key、不产生费用**：
   - 主源：新浪 ``CN_MarketDataService.getKLineData``（日线，**不复权**，单次最多 1023 根）；
   - 复权因子：新浪 ``realstock/company/{symbol}/qfq.js``（用于识别窗口内除权除息）；
   - 备源：腾讯 ``fqkline``（该接口对本机当前返回 501 挑战页，保留作可切换备源）。
2. 特征与标签一律用 **不复权** 价格计算：前复权价由「未来」的分红送转回溯调整得到，
   用它算历史特征会把未来公司行为泄漏进 ``as_of`` 之前的信息集。
3. 复权因子在持仓窗口内发生变化，说明窗口内发生除权除息，该窗口标记为
   ``corp_action`` 并从指标统计中剔除（否则收益失真）。
4. ``PITDataStore.get_bars`` 只返回 ``date <= as_of`` 的行，越界抛 ``LookaheadError``；
   每次读取写入 ``access_log``，供「时间截点泄露核验」使用。
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import requests

SINA_KLINE_URL = "https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData"
SINA_ADJ_URL = "https://finance.sina.com.cn/realstock/company/{symbol}/qfq.js"
TENCENT_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"

BAR_FIELDS = ["date", "open", "close", "high", "low", "volume"]
HEADERS = {"Referer": "https://finance.sina.com.cn/", "User-Agent": "Mozilla/5.0 (research-pit-fetch)"}


class LookaheadError(RuntimeError):
    """越界读取未来数据时抛出（防前视泄露硬门）。"""


# ------------------------------------------------------------------ 抓取

def fetch_sina_kline(symbol: str, datalen: int = 1023, timeout: int = 20) -> List[dict]:
    """新浪日线（不复权）。``symbol`` 形如 ``sh600519`` / ``sz000858`` / 指数代码。"""
    resp = requests.get(
        SINA_KLINE_URL,
        params={"symbol": symbol, "scale": "240", "ma": "no", "datalen": str(datalen)},
        headers=HEADERS,
        timeout=timeout,
    )
    resp.raise_for_status()
    rows = resp.json()
    bars = [
        {
            "date": r["day"],
            "open": float(r["open"]),
            "close": float(r["close"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "volume": float(r["volume"]),
        }
        for r in rows
    ]
    bars.sort(key=lambda b: b["date"])
    return bars


def fetch_sina_adj_factors(symbol: str, timeout: int = 20) -> Dict[str, float]:
    """前复权因子序列（``{生效日: 因子}``）。因子变化即发生除权除息。"""
    resp = requests.get(SINA_ADJ_URL.format(symbol=symbol), headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    text = resp.text
    pairs = re.findall(r'"d"\s*:\s*"(\d{4}-\d{2}-\d{2})"\s*,\s*"f"\s*:\s*"([0-9.eE+-]+)"', text)
    return {d: float(f) for d, f in pairs}


def fetch_tencent_daily(symbol: str, start: str, end: str, adjust: str = "bfq", timeout: int = 20) -> List[dict]:
    """腾讯日线备源（当前网络环境返回 501，保留以便换环境时切换）。"""
    param = f"{symbol},day,{start},{end},900,{adjust}"
    resp = requests.get(TENCENT_URL, params={"param": param}, timeout=timeout)
    resp.raise_for_status()
    data = resp.json().get("data", {}).get(symbol, {})
    rows = data.get(f"{adjust}day") or data.get("day") or []
    bars = [
        {
            "date": r[0],
            "open": float(r[1]),
            "close": float(r[2]),
            "high": float(r[3]),
            "low": float(r[4]),
            "volume": float(r[5]),
        }
        for r in rows
        if len(r) >= 6
    ]
    bars.sort(key=lambda b: b["date"])
    return bars


def fetch_daily(symbol: str, start: str, end: str, adjust: str = "bfq", timeout: int = 20) -> List[dict]:
    """主源优先、备源兜底。返回区间 ``[start, end]`` 内的不复权日线。"""
    bars: List[dict] = []
    try:
        bars = fetch_sina_kline(symbol, timeout=timeout)
    except Exception:  # noqa: BLE001
        bars = fetch_tencent_daily(symbol, start, end, adjust, timeout=timeout)
    return [b for b in bars if start <= b["date"] <= end]


# ------------------------------------------------------------------ 缓存

def bars_path(cache_dir: Path, symbol: str) -> Path:
    return cache_dir / f"{symbol}_bfq.csv"


def adj_path(cache_dir: Path, symbol: str) -> Path:
    return cache_dir / f"{symbol}_adj.csv"


def save_bars(path: Path, bars: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=BAR_FIELDS)
        writer.writeheader()
        for bar in bars:
            writer.writerow(bar)


def load_bars(path: Path) -> List[dict]:
    with path.open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    bars = [
        {
            "date": r["date"],
            "open": float(r["open"]),
            "close": float(r["close"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "volume": float(r["volume"]),
        }
        for r in rows
    ]
    bars.sort(key=lambda b: b["date"])
    return bars


def save_factors(path: Path, factors: Dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["date", "factor"])
        for date in sorted(factors):
            writer.writerow([date, factors[date]])


def load_factors(path: Path) -> Dict[str, float]:
    with path.open("r", newline="", encoding="utf-8") as fh:
        return {row["date"]: float(row["factor"]) for row in csv.DictReader(fh)}


# ------------------------------------------------------------------ 仓库

@dataclass
class AccessRecord:
    symbol: str
    as_of: str
    n_bars: int
    first_date: str
    last_date: str
    purpose: str


@dataclass
class PITDataStore:
    """带时间截点硬门的行情仓库（唯一取数入口）。"""

    cache_dir: Path
    symbols: List[str]
    fetch_start: str = "2023-01-01"
    fetch_end: str = "2025-12-31"
    offline: bool = False
    _bars: Dict[str, List[dict]] = field(default_factory=dict)
    _factors: Dict[str, Dict[str, float]] = field(default_factory=dict)
    _factor_dates: Dict[str, List[str]] = field(default_factory=dict)
    access_log: List[AccessRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.cache_dir = Path(self.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        for symbol in self.symbols:
            bfile = bars_path(self.cache_dir, symbol)
            afile = adj_path(self.cache_dir, symbol)
            if not bfile.exists():
                if self.offline:
                    raise FileNotFoundError(f"离线模式下缺少缓存: {bfile}")
                bars = fetch_daily(symbol, self.fetch_start, self.fetch_end)
                if not bars:
                    raise RuntimeError(f"拉取失败或无数据: {symbol}")
                save_bars(bfile, bars)
                time.sleep(0.2)
            if not afile.exists() and not self.offline:
                try:
                    factors = fetch_sina_adj_factors(symbol)
                except Exception:  # noqa: BLE001
                    factors = {}
                save_factors(afile, factors)
                time.sleep(0.2)
            self._bars[symbol] = load_bars(bfile)
            self._factors[symbol] = load_factors(afile) if afile.exists() else {}
            self._factor_dates[symbol] = sorted(self._factors[symbol])

    # ---------------------------------------------------------------- 读取
    def trading_dates(self, symbol: str, start: str, end: str) -> List[str]:
        return [b["date"] for b in self._bars[symbol] if start <= b["date"] <= end]

    def date_range(self, symbol: str) -> tuple:
        bars = self._bars[symbol]
        return (bars[0]["date"], bars[-1]["date"]) if bars else ("", "")

    def get_bars(self, symbol: str, as_of: str, lookback: int = 120, purpose: str = "agent") -> List[dict]:
        """只返回 ``date <= as_of`` 的最近 ``lookback`` 根 K 线（唯一 Agent 取数入口）。"""
        bars = [b for b in self._bars[symbol] if b["date"] <= as_of]
        if not bars:
            raise LookaheadError(f"{symbol} 在 as_of={as_of} 之前无可用数据")
        if bars[-1]["date"] > as_of:  # 防御式断言，正常路径不可达
            raise LookaheadError(f"{symbol} 返回了未来数据: {bars[-1]['date']} > {as_of}")
        window = bars[-lookback:]
        self.access_log.append(
            AccessRecord(
                symbol=symbol,
                as_of=as_of,
                n_bars=len(window),
                first_date=window[0]["date"],
                last_date=window[-1]["date"],
                purpose=purpose,
            )
        )
        return [dict(b) for b in window]

    def get_future_bars(self, symbol: str, as_of: str, n: int) -> List[dict]:
        """回测专用：取 ``as_of`` 之后的原始行情，仅用于结算已实现收益。

        禁止在 Agent 上下文、特征与 RSI 候选评估中调用（``tests/test_no_lookahead.py`` 守卫）。
        """
        return [dict(b) for b in self._bars[symbol] if b["date"] > as_of][:n]

    def adj_factor(self, symbol: str, date: str) -> Optional[float]:
        """``date`` 当日生效的前复权因子（取不晚于该日的最近一次生效值）。"""
        dates = self._factor_dates.get(symbol, [])
        if not dates:
            return None
        applicable = [d for d in dates if d <= date]
        if not applicable:
            return None
        return self._factors[symbol][applicable[-1]]

    def corp_action_between(self, symbol: str, start_date: str, end_date: str) -> bool:
        """``(start_date, end_date]`` 区间内是否发生除权除息（复权因子变化）。"""
        dates = self._factor_dates.get(symbol, [])
        return any(start_date < d <= end_date for d in dates)

    def snapshot_digest(self, symbol: str, as_of: str, lookback: int = 120) -> str:
        bars = self.get_bars(symbol, as_of, lookback, purpose="digest")
        blob = json.dumps(bars, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def audit_summary(self) -> dict:
        violations = [r for r in self.access_log if r.last_date > r.as_of]
        return {
            "reads": len(self.access_log),
            "violations": len(violations),
            "unique_symbols": len({r.symbol for r in self.access_log}),
            "purposes": sorted({r.purpose for r in self.access_log}),
            "symbols_with_adj_factors": sum(1 for v in self._factors.values() if v),
        }
