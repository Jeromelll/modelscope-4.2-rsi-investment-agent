"""OpenAI 兼容 LLM 客户端。

免费路径（默认）：本机 Ollama 上的开源 Qwen（如 ``qwen2.5:0.5b`` / ``qwen2.5:7b``），
零 API 费用、零 Key、离线可复现。

可选路径：ModelScope API-Inference（``https://api-inference.modelscope.cn/v1``），
官方参赛指南说明平台提供免费调用额度；通过环境变量 ``MODELSCOPE_API_KEY`` 传入，
**代码与仓库中不写入任何 Key**。

统一返回 ``LLMResponse``：文本、token 用量、时延、模型名，便于成本与预算统计。
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import requests


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    model: str
    backend: str
    error: Optional[str] = None


@dataclass
class LLMUsage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    errors: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def add(self, resp: LLMResponse) -> None:
        with self._lock:
            self.calls += 1
            self.prompt_tokens += resp.prompt_tokens
            self.completion_tokens += resp.completion_tokens
            self.latency_s += resp.latency_s
            if resp.error:
                self.errors += 1

    def as_dict(self) -> dict:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "latency_s": round(self.latency_s, 3),
            "avg_latency_s": round(self.latency_s / self.calls, 3) if self.calls else 0.0,
            "errors": self.errors,
        }


@dataclass
class LLMClient:
    """最小 OpenAI 兼容客户端（不依赖 openai SDK，纯 requests）。

    ``cache_path`` 非空时按 ``sha256(model+temperature+max_tokens+messages)`` 落盘缓存，
    同一实验重跑不再重复推理（省 CPU、保证复算一致）。
    """

    model: str = "qwen2.5:0.5b"
    base_url: str = "http://127.0.0.1:11434/v1"
    api_key_env: str = "MODELSCOPE_API_KEY"
    api_key: Optional[str] = None
    temperature: float = 0.0
    max_tokens: int = 90
    frequency_penalty: float = 0.4
    timeout: int = 60
    cache_path: Optional[Path] = None
    usage: LLMUsage = field(default_factory=LLMUsage)
    backend: str = "ollama"
    cache_hits: int = 0
    _cache: Dict[str, dict] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self.api_key = self.api_key or os.environ.get(self.api_key_env) or ""
        self.backend = "modelscope" if "modelscope" in self.base_url else "ollama"
        if self.cache_path:
            self.cache_path = Path(self.cache_path)
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            if self.cache_path.exists():
                for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    self._cache[rec["key"]] = rec

    def _cache_key(self, messages: List[Dict[str, str]], json_mode: bool) -> str:
        blob = json.dumps(
            {
                "model": self.model,
                "base_url": self.base_url,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "json_mode": json_mode,
                "messages": messages,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _store(self, key: str, record: dict) -> None:
        if not self.cache_path:
            return
        with self._lock:
            self._cache[key] = record
            with self.cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def chat(self, messages: List[Dict[str, str]], json_mode: bool = True) -> LLMResponse:
        key = self._cache_key(messages, json_mode)
        cached = self._cache.get(key)
        if cached:
            self.cache_hits += 1
            out = LLMResponse(
                text=cached.get("text", ""),
                prompt_tokens=int(cached.get("prompt_tokens", 0) or 0),
                completion_tokens=int(cached.get("completion_tokens", 0) or 0),
                latency_s=0.0,
                model=self.model,
                backend=self.backend,
                error=cached.get("error"),
            )
            self.usage.add(out)
            return out

        url = f"{self.base_url.rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.backend == "ollama" and self.frequency_penalty:
            payload["frequency_penalty"] = self.frequency_penalty
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        start = time.time()
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            body = resp.json()
            usage = body.get("usage", {}) or {}
            out = LLMResponse(
                text=body["choices"][0]["message"]["content"],
                prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
                completion_tokens=int(usage.get("completion_tokens", 0) or 0),
                latency_s=time.time() - start,
                model=self.model,
                backend=self.backend,
            )
        except Exception as exc:  # 网络/格式错误一律降级为可统计的失败
            out = LLMResponse(
                text="",
                prompt_tokens=0,
                completion_tokens=0,
                latency_s=time.time() - start,
                model=self.model,
                backend=self.backend,
                error=str(exc),
            )
        self._store(
            key,
            {
                "key": key,
                "text": out.text,
                "prompt_tokens": out.prompt_tokens,
                "completion_tokens": out.completion_tokens,
                "error": out.error,
            },
        )
        self.usage.add(out)
        return out

    def usage_dict(self) -> dict:
        data = self.usage.as_dict()
        data["model"] = self.model
        data["backend"] = self.backend
        data["cache_hits"] = self.cache_hits
        return data


def extract_json(text: str) -> Optional[dict]:
    """从模型输出中稳健地解析 JSON 对象（容忍代码围栏与前后缀）。"""
    if not text:
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    blob = cleaned[start : end + 1]
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        return None
