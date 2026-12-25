#!/usr/bin/env python3
"""端到端实验：数据 → 任务包 → 基线 / RSI 变体 → 留出窗口评估 → 报告与 demo。

示例（零费用、全本地）：
    python3 scripts/run_experiment.py --mode hybrid --model qwen2.5:0.5b --run-id mvp-01
    python3 scripts/run_experiment.py --mode rule --run-id smoke-rule      # 不调用 LLM，秒级跑通
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent import AgentConfig, MemoryCard, Prediction, SkillSpec, StockExpertAgent, predict_batch  # noqa: E402
from src.backtest import WindowMetrics, evaluate  # noqa: E402
from src.data import PITDataStore  # noqa: E402
from src.fundamentals import PITFundamentalsStore  # noqa: E402
from src.llm import LLMClient  # noqa: E402
from src.reporting import write_artifacts  # noqa: E402
from src.rsi import VARIANTS, run_rsi_loop  # noqa: E402
from src.tasks import (  # noqa: E402
    WINDOW_EVOLUTION,
    WINDOW_TEST,
    WINDOW_VALIDATION,
    build_tasks,
    rebalance_dates,
    settle_labels,
    slice_windows,
)
from src.verifier import score_prediction  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="课题 4.2 RSI 股票投研智能体实验")
    p.add_argument("--config", default=str(ROOT / "configs" / "pool.json"))
    p.add_argument("--mode", default="hybrid", choices=["rule", "llm", "hybrid"])
    p.add_argument("--model", default="qwen2.5:0.5b")
    p.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    p.add_argument("--api-key-env", default="MODELSCOPE_API_KEY")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--step", type=int, default=None, help="调仓步长（交易日），默认取配置")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--run-id", default=None)
    p.add_argument("--offline", action="store_true", help="只用 data/cache，不联网")
    p.add_argument("--variants", default="full,no_memory,no_skill,no_feedback")
    p.add_argument("--with-fundamentals", action="store_true", help="注入 PIT 财报与公告特征")
    p.add_argument("--announcement-lookback-days", type=int, default=30)
    p.add_argument("--event-lookback-days", type=int, default=90)
    p.add_argument("--cache", default=str(ROOT / "experiments" / "llm_cache.jsonl"))
    p.add_argument("--out", default=str(ROOT / "experiments"))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    budget = cfg["budget"]
    windows = cfg["windows"]
    step = args.step or windows["rebalance_step"]
    seed = args.seed if args.seed is not None else budget["seed"]
    horizon = windows["horizon_days"]
    cost_bps = budget["transaction_cost_bps"]
    run_id = args.run_id or dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    random.seed(seed)

    symbols = [cfg["benchmark"]["symbol"]]
    for members in cfg["sectors"].values():
        symbols.extend(m["symbol"] for m in members)

    store = PITDataStore(
        cache_dir=ROOT / "data" / "cache",
        symbols=symbols,
        fetch_start=windows["data_start"],
        fetch_end=windows["data_end"],
        offline=args.offline,
    )

    fundamentals_store = None
    if args.with_fundamentals:
        codes = [m["symbol"][2:] for members in cfg["sectors"].values() for m in members]
        fundamentals_store = PITFundamentalsStore(
            cache_dir=ROOT / "data" / "cache",
            codes=codes,
            offline=args.offline,
            fetch_start=windows["data_start"],
            fetch_end=windows["data_end"],
        )
        print(f"[fundamentals] 财报记录 {sum(len(v) for v in fundamentals_store._financials.values())} 条，"
              f"公告 {sum(len(v) for v in fundamentals_store._announcements.values())} 条")

    win = slice_windows(cfg)
    benchmark = cfg["benchmark"]["symbol"]
    tasks_by_window: Dict[str, List] = {}
    labels_by_window: Dict[str, List] = {}
    for name in (WINDOW_EVOLUTION, WINDOW_VALIDATION, WINDOW_TEST):
        dates = rebalance_dates(store, benchmark, win[name]["start"], win[name]["end"], step)
        tasks = build_tasks(
            store,
            cfg,
            name,
            dates,
            horizon,
            fundamentals_store=fundamentals_store,
            announcement_lookback_days=args.announcement_lookback_days,
            event_lookback_days=args.event_lookback_days,
        )
        tasks_by_window[name] = tasks
        labels_by_window[name] = settle_labels(store, cfg, tasks)
        print(f"[{name}] 调仓日 {len(dates)} 个，任务 {len(tasks)} 条，标签 {len(labels_by_window[name])} 条")

    llm: Optional[LLMClient] = None
    if args.mode in {"llm", "hybrid"}:
        llm = LLMClient(
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            temperature=budget["temperature"],
            max_tokens=budget["max_completion_tokens"],
            frequency_penalty=budget.get("frequency_penalty", 0.4),
            cache_path=Path(args.cache),
        )

    base_skill = SkillSpec()
    base_memory: List[MemoryCard] = []

    def make_agent(skill: SkillSpec, memory: Sequence[MemoryCard], use_memory: bool = True, reflection: bool = False) -> StockExpertAgent:
        config = AgentConfig(
            mode=args.mode,
            use_memory=use_memory,
            single_turn_reflection=reflection,
            max_completion_tokens=budget["max_completion_tokens"],
        )
        return StockExpertAgent(llm=llm, skill=skill, memory=list(memory), config=config)

    test_tasks = tasks_by_window[WINDOW_TEST]
    test_labels = labels_by_window[WINDOW_TEST]

    def run_test(agent: StockExpertAgent, name: str) -> tuple:
        preds = predict_batch(agent, test_tasks, concurrency=2)
        pscores = [score_prediction(p, t) for p, t in zip(preds, test_tasks)]
        metrics = evaluate(preds, test_labels, test_tasks, pscores, horizon_days=horizon, top_k=args.top_k, cost_bps=cost_bps)
        return preds, metrics

    config_order: List[str] = []
    test_metrics: Dict[str, dict] = {}
    sample_predictions: List[dict] = []

    def register(name: str, preds: List[Prediction], metrics: WindowMetrics, keep_samples: bool = False) -> None:
        config_order.append(name)
        test_metrics[name] = metrics.to_dict()
        if keep_samples:
            sample_predictions.extend(p.to_dict() for p in preds[:24])
        print(f"[test] {name}: RankIC={metrics.rank_ic_mean} acc={metrics.direction_accuracy} sharpe={metrics.portfolio_sharpe} process={metrics.process_score_mean}")

    # 1) 基线：确定性规则（零 Token）
    rule_agent = StockExpertAgent(llm=None, skill=base_skill, memory=[], config=AgentConfig(mode="rule", use_memory=False))
    preds, metrics = run_test(rule_agent, "rule_baseline")
    register("rule_baseline", preds, metrics, keep_samples=True)

    # 2) 基线：无更新 LLM 数字分身（Qwen，v0 技能 + 空记忆）
    # 3) 对照：仅单次任务内反思（非 RSI）
    if llm is not None:
        llm_base_agent = make_agent(base_skill, base_memory, use_memory=False)
        preds, metrics = run_test(llm_base_agent, "llm_no_update")
        register("llm_no_update", preds, metrics)

        reflect_agent = make_agent(base_skill, base_memory, use_memory=False, reflection=True)
        preds, metrics = run_test(reflect_agent, "single_turn_reflection")
        register("single_turn_reflection", preds, metrics)
    else:
        print("[skip] rule 模式不运行 LLM 配置（llm_no_update / single_turn_reflection）")

    # 4) RSI 变体：演化窗口归因 → 验证门 → 接纳/回滚
    rsi_runs: Dict[str, dict] = {}
    versions_dir = ROOT / "versions" / run_id
    versions_dir.mkdir(parents=True, exist_ok=True)
    journal_path = versions_dir / "rsi_journal.jsonl"
    if journal_path.exists():
        journal_path.unlink()  # 同一 run-id 重跑时不保留上一轮日志
    for variant in [v.strip() for v in args.variants.split(",") if v.strip()]:
        if variant not in VARIANTS:
            print(f"跳过未知变体 {variant}")
            continue
        name = f"rsi_{variant}"
        run = run_rsi_loop(
            agent_factory=lambda s, m, variant=variant: make_agent(s, m, use_memory=(variant != "no_memory")),
            evolution_tasks=tasks_by_window[WINDOW_EVOLUTION],
            evolution_labels=labels_by_window[WINDOW_EVOLUTION],
            validation_tasks=tasks_by_window[WINDOW_VALIDATION],
            validation_labels=labels_by_window[WINDOW_VALIDATION],
            base_skill=base_skill,
            base_memory=base_memory,
            rounds=args.rounds,
            variant=variant,
            seed=seed,
            horizon_days=horizon,
            top_k=args.top_k,
            cost_bps=cost_bps,
            journal_path=journal_path,
            gate_params=cfg.get("gate"),
        )
        rsi_runs[name] = run.to_dict()
        (versions_dir / f"skill_{variant}.json").write_text(
            json.dumps(run.final_skill.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (versions_dir / f"memory_{variant}.json").write_text(
            json.dumps([c.to_dict() for c in run.final_memory], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        final_agent = make_agent(run.final_skill, run.final_memory, use_memory=(variant != "no_memory"))
        preds, metrics = run_test(final_agent, name)
        register(name, preds, metrics)
        print(f"[rsi] {name}: 接纳 {run.accepted_rounds} 回滚 {run.rolled_back_rounds}")

    result = {
        "run_id": run_id,
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "config": {
            "pool_summary": {
                "n_sectors": len(cfg["sectors"]),
                "n_stocks": sum(len(v) for v in cfg["sectors"].values()),
                "benchmark": cfg["benchmark"]["name"],
            },
            "windows": {**windows, "rebalance_step": step},
            "budget": budget,
            "gate": cfg.get("gate"),
            "with_fundamentals": bool(args.with_fundamentals),
            "announcement_lookback_days": args.announcement_lookback_days,
            "event_lookback_days": args.event_lookback_days,
        },
        "agent": {"mode": args.mode, "w_skill": 0.6 if args.mode != "llm" else 0.0, "w_llm": 0.4 if args.mode != "rule" else 0.0},
        "config_order": config_order,
        "test_metrics": test_metrics,
        "rsi_runs": rsi_runs,
        "audit": store.audit_summary(),
        "fundamentals_audit": fundamentals_store.audit_summary() if fundamentals_store else None,
        "with_fundamentals": bool(args.with_fundamentals),
        "leak_summary": {name: m.get("leak_suspect_count", 0) for name, m in test_metrics.items()},
        "corp_action_summary": {name: m.get("n_excluded_corp_action", 0) for name, m in test_metrics.items()},
        "llm": llm.usage_dict() if llm else {"calls": 0, "note": "rule 模式未调用 LLM"},
        "sample_predictions": sample_predictions,
    }

    out_dir = Path(args.out) / run_id
    paths = write_artifacts(result, out_dir)
    (out_dir / "predictions_sample.json").write_text(
        json.dumps(sample_predictions, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("产物：")
    for key, value in paths.items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
