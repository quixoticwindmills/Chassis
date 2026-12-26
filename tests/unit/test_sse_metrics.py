"""Unit tests for thinking-model-safe SSE metrics and cache-busting non-repetitive corpus."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from chassis.bench.corpus import make_cold_prompt
from chassis.bench.sse_metrics import compute_sse_metrics, measure_sse_completion
from chassis.engines.registry import build_registry


def test_corpus_cold_prompt_is_unique_and_non_repetitive() -> None:
    p1, n1 = make_cold_prompt(1024, seed=42)
    p2, n2 = make_cold_prompt(1024, seed=42)
    assert n1 != n2
    assert f"[bench-nonce:{n1}]" in p1
    assert p1 != p2
    assert len(p1) >= 2800
    assert len(p1) <= int(1024 * 3.0)


def test_compute_sse_metrics_exact_formulas() -> None:
    res = compute_sse_metrics(
        t_request_sent=10.0,
        t_first_token=10.25,  # 250ms TTFT
        t_last_token=11.25,  # 1.0s decode for 101 tokens -> (101-1)/1.0 = 100 tok/s
        prompt_tokens=1000,
        generated_tokens=101,
    )
    assert res.client_ttft_ms == pytest.approx(250.0)
    assert res.client_effective_prefill_tps == pytest.approx(4000.0)
    assert res.client_decode_tps == pytest.approx(100.0)
    assert res.client_wall_tps == pytest.approx(101.0 / 1.25, rel=1e-3)


@pytest.mark.asyncio
async def test_sse_metrics_triggers_ttft_on_reasoning_content_for_thinking_models() -> None:
    """Ensure thinking models emitting `reasoning_content` before `content` record TTFT on first reasoning delta."""

    class ThinkingSseHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()

            # Immediate reasoning_content tokens (50ms TTFT), followed by a 250ms thinking chain, then content!
            time.sleep(0.03)
            frames = [
                {"choices": [{"index": 0, "delta": {"reasoning_content": "Let me think"}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {"reasoning_content": " carefully."}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {"content": "Final"}, "finish_reason": None}]},
                {
                    "choices": [{"index": 0, "delta": {"content": " answer."}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 4},
                    "timings": {"prompt_per_second": 2100.0, "predicted_per_second": 75.0, "prompt_ms": 18.0},
                },
            ]
            for idx, frame in enumerate(frames):
                self.wfile.write(f"data: {json.dumps(frame)}\n\n".encode())
                self.wfile.flush()
                if idx == 1:
                    time.sleep(0.22)  # Long thinking gap before `content` starts
                else:
                    time.sleep(0.02)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer(("127.0.0.1", 0), ThinkingSseHandler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        res = await measure_sse_completion(
            base_url=f"http://127.0.0.1:{port}",
            model="qwen4-35b:thinking",
            prompt="Explain P2P.",
            max_tokens=16,
            adapter=build_registry().get("llama.cpp:baseline"),
        )
        # TTFT MUST be ~30-150ms (when reasoning_content arrived), NOT >=250ms (when content arrived)!
        assert res.client_ttft_ms < 200.0
        assert res.prompt_tokens == 500
        assert res.generated_tokens == 4
        assert "Let me think" in res.reasoning_text
        assert "Final answer." in res.output_text
        assert res.engine_timings is not None
        assert res.engine_timings.decode_tps == pytest.approx(75.0)
    finally:
        server.shutdown()
        server.server_close()
