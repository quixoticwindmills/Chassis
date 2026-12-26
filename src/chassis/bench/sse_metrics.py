"""Thinking-model-safe client-observed SSE metrics and optional engine timings extraction."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import httpx

from chassis.engines.base import EngineAdapter, EngineTimings


@dataclass
class SseMetricResult:
    prompt_tokens: int
    generated_tokens: int
    client_ttft_ms: float
    client_effective_prefill_tps: float
    client_decode_tps: float
    client_wall_tps: float
    engine_timings: EngineTimings | None = None
    output_text: str = ""
    reasoning_text: str = ""
    raw_chunks: int = 0


def compute_sse_metrics(
    *,
    t_request_sent: float,
    t_first_token: float,
    t_last_token: float,
    prompt_tokens: int,
    generated_tokens: int,
    engine_timings: EngineTimings | None = None,
    output_text: str = "",
    reasoning_text: str = "",
    raw_chunks: int = 0,
) -> SseMetricResult:
    """Compute cross-engine normalized client SSE metrics per CONCEPT.md Section 5."""
    ttft_s = max(1e-6, t_first_token - t_request_sent)
    decode_s = max(1e-6, t_last_token - t_first_token)
    wall_s = max(1e-6, t_last_token - t_request_sent)

    client_ttft_ms = round(ttft_s * 1000.0, 3)
    client_effective_prefill_tps = round(prompt_tokens / ttft_s, 3)
    if generated_tokens > 1:
        client_decode_tps = round((generated_tokens - 1) / decode_s, 3)
    else:
        client_decode_tps = round(generated_tokens / wall_s, 3)
    client_wall_tps = round(generated_tokens / wall_s, 3)

    return SseMetricResult(
        prompt_tokens=prompt_tokens,
        generated_tokens=generated_tokens,
        client_ttft_ms=client_ttft_ms,
        client_effective_prefill_tps=client_effective_prefill_tps,
        client_decode_tps=client_decode_tps,
        client_wall_tps=client_wall_tps,
        engine_timings=engine_timings,
        output_text=output_text,
        reasoning_text=reasoning_text,
        raw_chunks=raw_chunks,
    )


async def measure_sse_completion(
    *,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 128,
    temperature: float = 0.0,
    estimated_prompt_tokens: int | None = None,
    adapter: EngineAdapter | None = None,
    headers: dict[str, str] | None = None,
    timeout_s: float = 120.0,
) -> SseMetricResult:
    """Stream `/v1/chat/completions` and record thinking-model-safe client SSE + engine timings.

    `t_first_token` triggers on the FIRST non-empty `content` OR `reasoning_content` delta so
    thinking models never misreport chain-of-thought duration as TTFT.
    """
    payload = {
        "model": model,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": int(max_tokens),
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
    }

    t_request_sent = time.perf_counter()
    t_first_token: float | None = None
    t_last_token: float | None = None
    chunk_token_count = 0
    usage_prompt_tokens: int | None = None
    usage_completion_tokens: int | None = None
    engine_timings: EngineTimings | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    raw_chunks = 0

    async with httpx.AsyncClient(
        base_url=base_url.rstrip("/"),
        headers=headers or {},
        timeout=httpx.Timeout(connect=10.0, read=timeout_s, write=30.0, pool=10.0),
    ) as client, client.stream("POST", "/v1/chat/completions", json=payload) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                frame: dict[str, Any] = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            raw_chunks += 1
            now = time.perf_counter()

            if "error" in frame and frame["error"]:
                err = frame["error"]
                err_msg = err.get("message", err) if isinstance(err, dict) else err
                raise RuntimeError(f"SSE stream returned error payload: {err_msg}")

            # Optional engine-reported timings (e.g. llama-server / ninfer-serve)
            if adapter is not None:
                extracted = adapter.extract_engine_timings(frame)
                if extracted is not None:
                    engine_timings = extracted
            elif isinstance(frame.get("timings"), dict):
                t = frame["timings"]
                engine_timings = EngineTimings(
                    prefill_tps=t.get("prompt_per_second"),
                    decode_tps=t.get("predicted_per_second"),
                    prompt_eval_ms=t.get("prompt_ms"),
                )

            usage = frame.get("usage")
            if isinstance(usage, dict):
                if isinstance(usage.get("prompt_tokens"), int):
                    usage_prompt_tokens = int(usage["prompt_tokens"])
                if isinstance(usage.get("completion_tokens"), int):
                    usage_completion_tokens = int(usage["completion_tokens"])

            choices = frame.get("choices")
            if isinstance(choices, list) and choices:
                delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
                if isinstance(delta, dict):
                    content = delta.get("content")
                    reasoning = delta.get("reasoning_content")
                    if not (isinstance(reasoning, str) and reasoning):
                        reasoning = delta.get("reasoning")
                    has_non_empty = False
                    if isinstance(content, str) and content:
                        content_parts.append(content)
                        has_non_empty = True
                    if isinstance(reasoning, str) and reasoning:
                        reasoning_parts.append(reasoning)
                        has_non_empty = True
                    if has_non_empty:
                        if t_first_token is None:
                            t_first_token = now
                        t_last_token = now
                        chunk_token_count += 1

    t_done = time.perf_counter()
    if t_first_token is None:
        t_first_token = t_done
    if t_last_token is None:
        t_last_token = t_done

    n_prompt = (
        usage_prompt_tokens
        if usage_prompt_tokens is not None
        else (estimated_prompt_tokens if estimated_prompt_tokens is not None else max(1, len(prompt) // 4))
    )
    n_gen = usage_completion_tokens if usage_completion_tokens is not None else chunk_token_count
    if n_gen <= 0:
        raise RuntimeError("SSE stream completed with zero generated tokens")

    return compute_sse_metrics(
        t_request_sent=t_request_sent,
        t_first_token=t_first_token,
        t_last_token=t_last_token,
        prompt_tokens=n_prompt,
        generated_tokens=n_gen,
        engine_timings=engine_timings,
        output_text="".join(content_parts),
        reasoning_text="".join(reasoning_parts),
        raw_chunks=raw_chunks,
    )
