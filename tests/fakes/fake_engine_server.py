#!/usr/bin/env python3
"""Standalone FakeEngineServer (stdlib-only) emulating llama-server OpenAI + Anthropic SSE.

Can be executed directly as a fake engine binary inside `chassis _worker` and `bwrap --unshare-net`.
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import signal
import socket
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HELP_TEXT = """usage: fake-llama-server [options]
  --host HOST                 Host address to listen on
  --port PORT                 Port to listen on
  -m, --model PATH            Model file path
  -c, --ctx-size N            Context size
  --parallel N                Number of parallel decode configs
  -ctk TYPE                   KV cache K type
  -ctv TYPE                   KV cache V type
  --jinja                     Enable Jinja chat template engine
  --chat-template-file PATH   Custom Jinja template file
  --lora PATH                 LoRA adapter path
  --lora-init-without-apply   Load LoRA adapters without applying by default
  --preset NAME               llamAmpere card preset
  --moe-ram-mib N             llamAmpere MoE hot-expert RAM budget
  --sjkvarn-body-type TYPE    llamAmpere SJ-KVaRN body layout
  --embd-host                 llamAmpere keep untied token embeddings in host RAM
  --embd-gpu                  llamAmpere keep token embeddings on GPU
  --draft-temp-scale SCALE    llamAmpere DFlash-2 proposal temperature scale
  --moe-cache-prior FLOAT     llamAmpere decode-only MoE cache-prior bonus
  --moe-cache-prior-code-dyn  llamAmpere dynamic coding-mode cache-prior protection
  --split-mode MODE           Multi-GPU split mode
"""


def _make_handler(model_name: str, extra_args: list[str]) -> type[BaseHTTPRequestHandler]:
    class FakeEngineHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._send_json(200, {"status": "ok", "pid": os.getpid()})
                return
            if parsed.path == "/v1/models":
                self._send_json(
                    200,
                    {"object": "list", "data": [{"id": model_name, "object": "model"}]},
                )
                return
            if parsed.path == "/debug/env":
                self._send_json(200, {"env": dict(os.environ), "argv": sys.argv, "extra": extra_args})
                return
            if parsed.path == "/debug/egress":
                qs = parse_qs(parsed.query)
                host = qs.get("host", ["1.1.1.1"])[0]
                port = int(qs.get("port", ["80"])[0])
                try:
                    sock = socket.create_connection((host, port), timeout=1.0)
                    sock.close()
                    self._send_json(200, {"connected": True, "errno": None})
                except OSError as exc:
                    err_name = errno.errorcode.get(exc.errno or 0, str(exc.errno))
                    self._send_json(200, {"connected": False, "errno": err_name, "detail": str(exc)})
                return
            if parsed.path == "/debug/fs":
                qs = parse_qs(parsed.query)
                target = qs.get("path", [""])[0]
                try:
                    content = Path(target).read_text(encoding="utf-8")
                    self._send_json(200, {"readable": True, "content": content})
                except OSError as exc:
                    self._send_json(200, {"readable": False, "error": str(exc)})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception:
                body = {}
            stream = bool(body.get("stream", False))

            if self.path == "/v1/chat/completions":
                messages = body.get("messages") or []
                last_prompt = str(messages[-1].get("content", "")) if messages and isinstance(messages[-1], dict) else ""
                if not stream:
                    if "capital city of france" in last_prompt.lower():
                        reply = "Paris"
                    elif "valid json" in last_prompt.lower():
                        reply = '{"status": "ok", "sum": 12}'
                    else:
                        reply = "Hello from fake engine"
                    self._send_json(
                        200,
                        {
                            "id": "chatcmpl-fake",
                            "object": "chat.completion",
                            "model": body.get("model", model_name),
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": reply},
                                    "finish_reason": "stop",
                                }
                            ],
                            "timings": {
                                "prompt_per_second": 1500.0,
                                "predicted_per_second": 95.5,
                                "prompt_ms": 12.5,
                            },
                        },
                    )
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                tokens = ["Hello", " ", "streamed", " ", "world"]
                for tok in tokens:
                    chunk = {
                        "id": "chatcmpl-fake",
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(0.02)
                done_chunk = {
                    "id": "chatcmpl-fake",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "timings": {
                        "prompt_per_second": 1400.0,
                        "predicted_per_second": 92.0,
                        "prompt_ms": 14.0,
                    },
                }
                self.wfile.write(f"data: {json.dumps(done_chunk)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            if self.path == "/v1/messages":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                ev1 = {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Anthropic OK"}}
                self.wfile.write(f"event: content_block_delta\ndata: {json.dumps(ev1)}\n\n".encode())
                self.wfile.write(b"event: message_stop\ndata: {\"type\": \"message_stop\"}\n\n")
                self.wfile.flush()
                return

            self._send_json(404, {"error": "unknown endpoint"})

    return FakeEngineHandler


def main() -> int:
    if "--help" in sys.argv or "-h" in sys.argv:
        sys.stdout.write(HELP_TEXT)
        sys.stdout.flush()
        return 0

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("-m", "--model", default="fake-model.gguf")
    args, unknown = parser.parse_known_args()

    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((args.host, args.port), _make_handler(Path(args.model).stem, unknown))

    def _shutdown(_signum: int, _frame: object) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    try:
        server.serve_forever(poll_interval=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
