"""1-second deterministic output-sanity gate (structured JSON, factual QA, n-gram repetition loop)."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import httpx

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_']+")


@dataclass
class SanityGateResult:
    passed: bool
    json_ok: bool
    factual_ok: bool
    repetition_ok: bool
    details: dict[str, Any] = field(default_factory=dict)


def detect_ngram_repetition_loop(
    text: str,
    *,
    n: int = 4,
    max_repeats: int = 4,
) -> tuple[bool, str | None]:
    """Return `(has_loop, offending_ngram)` when a sequence repeats degenerately."""
    tokens = _TOKEN_RE.findall(text.lower())
    if len(tokens) < n * 2:
        return False, None

    counts: Counter[tuple[str, ...]] = Counter()
    for i in range(len(tokens) - n + 1):
        gram = tuple(tokens[i : i + n])
        counts[gram] += 1
        if counts[gram] >= max_repeats:
            return True, " ".join(gram)
    return False, None


def evaluate_sanity_outputs(
    *,
    json_output: str,
    factual_output: str,
    sample_output: str | None = None,
) -> SanityGateResult:
    """Evaluate raw model outputs against structured JSON, factual QA, and repetition-loop checks."""
    # 1. Structured JSON check: expects {"status": "ok", "sum": 12} (or valid JSON with sum==12)
    json_ok = False
    json_error: str | None = None
    match = _JSON_BLOCK_RE.search(json_output.strip())
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict) and parsed.get("sum") == 12:
                json_ok = True
            else:
                json_error = f"Unexpected JSON payload: {parsed!r}"
        except json.JSONDecodeError as exc:
            json_error = f"Invalid JSON: {exc}"
    else:
        json_error = "No JSON object found in output"

    # 2. Short factual QA check (capital of France -> Paris)
    factual_ok = "paris" in factual_output.lower()

    # 3. N-gram repetition loop check across all generated text
    combined_sample = "\n".join(filter(None, [json_output, factual_output, sample_output or ""]))
    has_loop, repeated_gram = detect_ngram_repetition_loop(combined_sample)
    repetition_ok = not has_loop

    passed = json_ok and factual_ok and repetition_ok
    return SanityGateResult(
        passed=passed,
        json_ok=json_ok,
        factual_ok=factual_ok,
        repetition_ok=repetition_ok,
        details={
            "json_error": json_error,
            "repeated_ngram": repeated_gram,
            "json_preview": json_output[:160],
            "factual_preview": factual_output[:160],
        },
    )


async def _chat_once(client: httpx.AsyncClient, model: str, prompt: str, max_tokens: int = 48) -> str:
    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": model,
            "stream": False,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        },
    )
    resp.raise_for_status()
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or "")


async def run_sanity_gate(
    *,
    base_url: str,
    model: str,
    sample_output: str | None = None,
    headers: dict[str, str] | None = None,
    timeout_s: float = 15.0,
) -> SanityGateResult:
    """Run the 1-second deterministic output-sanity gate against an OpenAI-compatible endpoint."""
    async with httpx.AsyncClient(
        base_url=base_url.rstrip("/"),
        headers=headers or {},
        timeout=timeout_s,
    ) as client:
        json_out = await _chat_once(
            client,
            model,
            'Reply ONLY with valid JSON: {"status": "ok", "sum": 12} (where sum is 7 + 5).',
            max_tokens=40,
        )
        factual_out = await _chat_once(
            client,
            model,
            "What is the capital city of France? Reply with just the city name.",
            max_tokens=16,
        )

    return evaluate_sanity_outputs(
        json_output=json_out,
        factual_output=factual_out,
        sample_output=sample_output,
    )
