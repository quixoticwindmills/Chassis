"""1-second deterministic output-sanity gate (structured JSON, factual QA, n-gram repetition loop)."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import httpx

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_TOKEN_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)?", re.UNICODE)


@dataclass
class SanityGateResult:
    passed: bool
    json_ok: bool
    factual_ok: bool
    repetition_ok: bool
    details: dict[str, Any] = field(default_factory=dict)


def strip_thinking_blocks(text: str) -> str:
    """Remove `<think>...</think>` reasoning blocks before scoring final model answers."""
    return _THINK_BLOCK_RE.sub("", text).strip()


def extract_json_objects(text: str) -> list[str]:
    """Extract top-level balanced `{...}` JSON candidate strings while respecting quoted strings."""
    candidates: list[str] = []
    depth = 0
    start: int | None = None
    in_string = False
    escape = False

    for idx, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append(text[start : idx + 1])
                start = None
    return candidates


def detect_ngram_repetition_loop(
    text: str,
    *,
    n: int = 4,
    max_repeats: int = 5,
) -> tuple[bool, str | None]:
    """Return `(has_loop, offending_ngram)` when a sequence repeats degenerately."""
    normalized = unicodedata.normalize("NFKC", text).lower()
    tokens = _TOKEN_RE.findall(normalized)
    if len(tokens) < n * 2:
        return False, None

    # Natural prose can legitimately repeat common n-grams more often in longer passages.
    threshold = max(max_repeats, 6) if len(tokens) > 80 else max_repeats
    counts: Counter[tuple[str, ...]] = Counter()
    for i in range(len(tokens) - n + 1):
        gram = tuple(tokens[i : i + n])
        counts[gram] += 1
        if counts[gram] >= threshold:
            return True, " ".join(gram)
    return False, None


def evaluate_sanity_outputs(
    *,
    json_output: str,
    factual_output: str,
    sample_output: str | None = None,
) -> SanityGateResult:
    """Evaluate raw model outputs against structured JSON, factual QA, and repetition-loop checks."""
    clean_json = strip_thinking_blocks(json_output)
    clean_factual = strip_thinking_blocks(factual_output)

    # 1. Structured JSON check: expects valid JSON dict with sum==12
    json_ok = False
    json_error: str | None = None
    candidates = extract_json_objects(clean_json)
    if candidates:
        last_err: str | None = None
        for cand in candidates:
            try:
                parsed = json.loads(cand)
                if isinstance(parsed, dict) and parsed.get("sum") == 12:
                    json_ok = True
                    last_err = None
                    break
                last_err = f"Unexpected JSON payload: {parsed!r}"
            except json.JSONDecodeError as exc:
                last_err = f"Invalid JSON: {exc}"
        if not json_ok:
            json_error = last_err
    else:
        json_error = "No JSON object found in output"

    # 2. Short factual QA check (capital of France -> Paris)
    factual_ok = "paris" in clean_factual.lower()

    # 3. N-gram repetition loop check across all generated text
    combined_sample = "\n".join(filter(None, [clean_json, clean_factual, sample_output or ""]))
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
            "json_preview": clean_json[:160],
            "factual_preview": clean_factual[:160],
        },
    )


async def _chat_once(
    client: httpx.AsyncClient,
    model: str,
    prompt: str,
    *,
    max_tokens: int = 48,
    enable_thinking: bool | None = None,
) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "stream": False,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if enable_thinking is False:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    resp = await client.post("/v1/chat/completions", json=payload)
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
    reasoning_mode: str = "auto",
    config: Any | None = None,
) -> SanityGateResult:
    """Run the 1-second deterministic output-sanity gate against an OpenAI-compatible endpoint."""
    mode = reasoning_mode
    if mode == "auto" and config is not None:
        config_mode = getattr(config, "reasoning_mode", None)
        if isinstance(config_mode, str) and config_mode.strip():
            mode = config_mode.strip()
        else:
            runtime = getattr(config, "runtime", None)
            if runtime is not None:
                mode = str(getattr(runtime, "reasoning_mode", "auto") or "auto")
    is_thinking = mode != "off"
    json_max_tokens = 512 if is_thinking else 48
    factual_max_tokens = 512 if is_thinking else 16
    enable_thinking = False if is_thinking else None

    async with httpx.AsyncClient(
        base_url=base_url.rstrip("/"),
        headers=headers or {},
        timeout=timeout_s,
    ) as client:
        json_out = await _chat_once(
            client,
            model,
            (
                'Compute 7 + 5 and reply ONLY with a valid JSON object containing keys '
                '"status" (set to "ok") and "sum" (the integer result).'
            ),
            max_tokens=json_max_tokens,
            enable_thinking=enable_thinking,
        )
        factual_out = await _chat_once(
            client,
            model,
            "What is the capital city of France? Reply with just the city name.",
            max_tokens=factual_max_tokens,
            enable_thinking=enable_thinking,
        )

    return evaluate_sanity_outputs(
        json_output=json_out,
        factual_output=factual_out,
        sample_output=sample_output,
    )
