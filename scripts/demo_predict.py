#!/usr/bin/env python3
"""单任务交互演示：给定时间截点与标的，展示快照 → 技能/记忆 → 预测 → 过程评分。

示例：
    python3 scripts/demo_predict.py --symbol sh600519 --as-of 2025-12-31 \
        --skill versions/mvp-qwen05b/skill_full.json \
        --memory versions/mvp-qwen05b/memory_full.json \
        --model qwen2.5:0.5b --offline
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent import AgentConfig, MemoryCard, SkillSpec, StockExpertAgent  # noqa: E402
from src.data import PITDataStore  # noqa: E402
from src.llm import LLMClient  # noqa: E402
from src.tasks import build_tasks  # noqa: E402
from src.verifier import score_prediction  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="课题 4.2 单任务预测演示")
    p.add_argument("--config", default=str(ROOT / "configs" / "mvp_pool.json"))
    p.add_argument("--symbol", default="sh600519")
    p.add_argument("--as-of", default="2025-12-31")
    p.add_argument("--skill", default=None, help="skill JSON（默认 v0）")
    p.add_argument("--memory", default=None, help="memory JSON（默认空）")
    p.add_argument("--mode", default="hybrid", choices=["rule", "llm", "hybrid"])
    p.add_argument("--model", default="qwen2.5:0.5b")
    p.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    symbols = [cfg["benchmark"]["symbol"]]
    for members in cfg["sectors"].values():
        symbols.extend(m["symbol"] for m in members)
    store = PITDataStore(cache_dir=ROOT / "data" / "cache", symbols=symbols, offline=args.offline)

    tasks = build_tasks(store, cfg, "demo", [args.as_of], cfg["windows"]["horizon_days"])
    task = next((t for t in tasks if t.symbol == args.symbol), None)
    if task is None:
        print(f"标的 {args.symbol} 不在股票池中；可选：{[t.symbol for t in tasks]}")
        return 1

    skill = SkillSpec.from_dict(json.loads(Path(args.skill).read_text(encoding="utf-8"))) if args.skill else SkillSpec()
    memory = [MemoryCard.from_dict(d) for d in json.loads(Path(args.memory).read_text(encoding="utf-8"))] if args.memory else []

    llm = None
    if args.mode in {"llm", "hybrid"}:
        llm = LLMClient(
            model=args.model,
            base_url=args.base_url,
            temperature=cfg["budget"]["temperature"],
            max_tokens=cfg["budget"]["max_completion_tokens"],
            frequency_penalty=cfg["budget"].get("frequency_penalty", 0.4),
        )
    agent = StockExpertAgent(llm=llm, skill=skill, memory=memory, config=AgentConfig(mode=args.mode, use_memory=True))
    pred = agent.predict(task)
    ps = score_prediction(pred, task)

    output = {
        "task": {
            "as_of": task.as_of,
            "symbol": task.symbol,
            "name": task.name,
            "sector": task.sector,
            "regime": task.snapshot.regime,
            "info_boundary": f"date <= {task.as_of}",
            "snapshot_digest": task.snapshot.digest,
        },
        "features": task.feature_table(),
        "active_skill": skill.to_dict(),
        "memory_hits": pred.memory_ids,
        "prediction": pred.to_dict(),
        "process_score": ps.to_dict(),
        "disclaimer": "仅用于学术科研与开源评测，不构成任何投资建议。",
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
