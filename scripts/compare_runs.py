#!/usr/bin/env python3
"""对比多个实验运行的留出窗口结果（MVP vs 全池、带/不带 PIT 财报）。

用法：
    python3 scripts/compare_runs.py --runs mvp-qwen05b-v3 fullpool-baseline fullpool-fund
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FIELDS = [
    ("n_scored", "样本数", "{:d}"),
    ("direction_accuracy", "方向准确率", "{:.4f}"),
    ("ic_mean", "IC", "{:+.4f}"),
    ("rank_ic_mean", "RankIC", "{:+.4f}"),
    ("portfolio_sharpe", "夏普", "{:+.3f}"),
    ("portfolio_max_drawdown", "最大回撤", "{:.4f}"),
    ("portfolio_annual_return", "年化收益", "{:+.4f}"),
    ("process_score_mean", "过程分", "{:.4f}"),
    ("total_tokens", "Token", "{:d}"),
]


def load(run_id: str) -> dict:
    path = ROOT / "experiments" / run_id / "metrics.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(val, template) -> str:
    if val is None:
        return "n/a"
    try:
        return template.format(val)
    except (ValueError, TypeError):
        return str(val)


def main() -> int:
    parser = argparse.ArgumentParser(description="对比实验运行")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    runs = {}
    for run_id in args.runs:
        data = load(run_id)
        if data:
            runs[run_id] = data
    if not runs:
        print("没有可用运行")
        return 1

    configs: list[str] = []
    for data in runs.values():
        for name in data["config_order"]:
            if name not in configs:
                configs.append(name)

    lines = ["| 运行 | 配置 | 样本数 | 方向准确率 | 命中率95%CI | IC | RankIC | RankIC p | 夏普 | 最大回撤 | 过程分 | Token |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for run_id, data in runs.items():
        pool = data["config"]["pool_summary"]
        for name in data["config_order"]:
            m = data["test_metrics"].get(name)
            if not m:
                continue
            sig = m.get("significance", {}) or {}
            ric = sig.get("daily_rank_ic", {}) or {}
            ci = sig.get("accuracy_ci95") or [None, None]
            ci_txt = f"[{ci[0]:.3f},{ci[1]:.3f}]" if ci[0] is not None else "n/a"
            cells = [
                f"{run_id}({pool['n_stocks']}只{'/财' if data.get('with_fundamentals') else ''})",
                name,
                fmt(m.get("n_scored"), "{:d}"),
                fmt(m.get("direction_accuracy"), "{:.4f}"),
                ci_txt,
                fmt(m.get("ic_mean"), "{:+.4f}"),
                fmt(m.get("rank_ic_mean"), "{:+.4f}"),
                fmt(ric.get("p_value"), "{:.4f}"),
                fmt(m.get("portfolio_sharpe"), "{:+.3f}"),
                fmt(m.get("portfolio_max_drawdown"), "{:.4f}"),
                fmt(m.get("process_score_mean"), "{:.4f}"),
                fmt(m.get("total_tokens"), "{:d}"),
            ]
            lines.append("| " + " | ".join(cells) + " |")

    out = "\n".join(lines)
    print(out)
    if args.out:
        Path(args.out).write_text(out + "\n", encoding="utf-8")
        print(f"\n已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
