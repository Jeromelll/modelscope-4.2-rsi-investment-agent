#!/usr/bin/env python3
"""生成提交包清单（文件路径、大小、sha256），用于提交包完整性与复现校验。"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "logs"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    files = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        files.append(
            {
                "path": str(rel),
                "size": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    manifest = {
        "project": "魔搭 AI 公开赛 2027 · 课题 4.2 · RSI 股票投研智能体",
        "git_head": head,
        "n_files": len(files),
        "total_bytes": sum(f["size"] for f in files),
        "files": files,
    }
    out = ROOT / "SUBMISSION_MANIFEST.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"写入 {out}：{len(files)} 个文件，{manifest['total_bytes'] / 1024:.1f} KB，HEAD={head[:8]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
