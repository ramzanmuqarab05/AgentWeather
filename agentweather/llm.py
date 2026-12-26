"""LLM access with logging and a fallback chain.

call order: LLM_MODELS[0] (with retries) -> LLM_MODELS[1] ... -> None (caller uses a template).
Every attempt is written to the agent call log (prompt, response, latency, status); every failed
attempt (HTTP error, timeout, invalid/unparseable output, missing key) also to the failure log.
Works with any OpenAI-compatible endpoint; defaults to the free Groq API.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd
import requests

from .config import KEYS, LLM_BASE_URL, LLM_MODELS, LLM_RETRIES, LLM_TIMEOUT_S


@dataclass
class AgentLog:
    run_id: str
    calls: list[dict] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)

    def record(self, **kw) -> dict:
        rec = {"call_id": uuid.uuid4().hex, "run_id": self.run_id,
               "timestamp": pd.Timestamp.now(tz="UTC").tz_localize(None), **kw}
        rec["prompt"] = str(rec.get("prompt", ""))[:6000]
        rec["response"] = str(rec.get("response", ""))[:6000]
        rec["error"] = str(rec.get("error", ""))[:1000]
        self.calls.append(rec)
        if rec["status"] != "success":
            self.failures.append(dict(rec))
        return rec


def _post(model: str, system: str, prompt: str, json_mode: bool, temperature: float) -> str:
    body = {"model": model, "temperature": temperature, "max_tokens": 3000,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
    if "gpt-oss" in model:  # reasoning models: keep hidden reasoning short so it does not eat max_tokens
        body["reasoning_effort"] = "low"
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    r = requests.post(f"{LLM_BASE_URL}/chat/completions", json=body, timeout=LLM_TIMEOUT_S,
                      headers={"Authorization": f"Bearer {KEYS.groq}"})
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    return r.json()["choices"][0]["message"]["content"]


def call_llm(log: AgentLog, agent: str, system: str, prompt: str, *, json_mode: bool = False,
             validate: Callable[[str], object] | None = None, temperature: float = 0.4):
    """Returns (parsed_or_text, model) or (None, None) when every model failed."""
    if not KEYS.groq:
        log.record(agent=agent, model="none", prompt=prompt, response="", latency_ms=0.0,
                   status="skipped_no_key", attempt=0, error="GROQ_API_KEY not configured; template fallback used")
        return None, None
    for model in LLM_MODELS:
        for attempt in range(1, LLM_RETRIES + 1):
            t0, text = time.perf_counter(), ""
            try:
                text = _post(model, system, prompt, json_mode, temperature)
                latency = (time.perf_counter() - t0) * 1000
                parsed = validate(text) if validate else text
                log.record(agent=agent, model=model, prompt=prompt, response=text, latency_ms=latency,
                           status="success", attempt=attempt, error="")
                return parsed, model
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:  # bad output: try next model
                log.record(agent=agent, model=model, prompt=prompt, response=text,
                           latency_ms=(time.perf_counter() - t0) * 1000, status="invalid_response",
                           attempt=attempt, error=repr(exc))
                break
            except Exception as exc:  # network / HTTP / rate limit: retry with backoff
                log.record(agent=agent, model=model, prompt=prompt, response="",
                           latency_ms=(time.perf_counter() - t0) * 1000,
                           status="timeout" if isinstance(exc, requests.Timeout) else "error",
                           attempt=attempt, error=repr(exc))
                time.sleep(min(2 ** attempt, 8))
    return None, None


def parse_json(required_keys: list[str] | None = None):
    def _v(text: str):
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        for k in required_keys or []:
            if k not in data:
                raise KeyError(f"missing key {k}")
        return data
    return _v
