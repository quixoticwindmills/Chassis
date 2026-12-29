"""Unit tests for Phase 3.1a benchmark accuracy fixes across sanity, corpus, estimator, sse_metrics, and matrix."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from chassis.bench.corpus import build_corpus_prompt, make_cold_prompt
from chassis.bench.estimator import estimate_max_n_ctx, estimate_memory_footprint
from chassis.bench.matrix import (
    build_matrix_row,
    export_matrix_csv,
    export_matrix_jsonl,
    scrub_text,
)
from chassis.bench.probes import ProbeStepMeasurement, run_max_context_probe
from chassis.bench.runner import _ActiveTrialSampler, _snapshot_gpu_metrics
from chassis.bench.sanity import (
    detect_ngram_repetition_loop,
    evaluate_sanity_outputs,
    extract_json_objects,
    run_sanity_gate,
)
from chassis.bench.sse_metrics import measure_sse_completion
from chassis.core.models import (
    GpuInfo,
    HardwareProfile,
    HostMemoryInfo,
    KvQuant,
    ModelArtifact,
    RunConfig,
    ConfigPlacement,
    ConfigRuntime,
)


def _dual_gpu_hw() -> HardwareProfile:
    return HardwareProfile(
        os_name="Linux",
        driver_version="570.124.04.01",
        p2p_ready=True,
        gpus=[
            GpuInfo(
                index=0,
                pool="gpu0",
                name="NVIDIA GeForce RTX 3090",
                gpu_uuid="GPU-0000",
                pci_bus_id="0000:09:00.0",
                sm_major=8,
                sm_minor=6,
                sm_arch="sm_86",
                vram_total_mib=24576,
                vram_usable_mib=23552,
                pcie_gen=4,
                pcie_width=16,
            ),
            GpuInfo(
                index=1,
                pool="gpu1",
                name="NVIDIA GeForce RTX 4090",
                gpu_uuid="GPU-1111",
                pci_bus_id="0000:0a:00.0",
                sm_major=8,
                sm_minor=9,
                sm_arch="sm_89",
                vram_total_mib=24576,
                vram_usable_mib=23552,
                pcie_gen=3,
                pcie_width=8,
            ),
        ],
        host_memory=HostMemoryInfo(
            ram_total_mib=65536, ram_usable_mib=58000, ram_available_mib=48000
        ),
    )


def _hybrid_artifact() -> ModelArtifact:
    return ModelArtifact(
        artifact_id="sha256:hybrid",
        name="Hybrid-SWA-Model",
        path="/models/hybrid.gguf",
        format="gguf",
        size_bytes=12 * 1024 * 1024 * 1024,
        sha256="c" * 64,
        arch="llama",
        n_layer=32,
        n_head_kv=8,
        head_dim=128,
        n_ctx_train=131072,
        metadata={"sliding_window": 2048, "effective_kv_ratio": 0.25},
    )


def test_thinking_model_sanity_strips_think_and_uses_balanced_braces() -> None:
    json_out = (
        '<think>Let me compute 7 + 5. Maybe {"draft": 11}? No, 7 + 5 = 12.</think>\n'
        'Result: {"status": "ok", "sum": 12}'
    )
    factual_out = "<think>France's capital is Paris.</think>Paris"
    res = evaluate_sanity_outputs(json_output=json_out, factual_output=factual_out)
    assert res.passed is True
    assert res.json_ok is True
    assert res.factual_ok is True
    assert res.repetition_ok is True

    objs = extract_json_objects('prefix {"a": {"b": "}"}} middle {"status": "ok", "sum": 12} suffix')
    assert len(objs) == 2
    assert json.loads(objs[1]) == {"status": "ok", "sum": 12}


def test_sanity_repetition_detector_avoids_natural_prose_false_positive() -> None:
    prose = (
        "In the case of distributed consensus, operators check the invariant carefully. "
        "In the case of PCIe transfers, memory mapping reduces host copies. "
        "In the case of WAL checkpoints, readers remain unblocked during flushes. "
        "In the case of quantization, calibration preserves accuracy across layers."
    )
    has_loop, gram = detect_ngram_repetition_loop(prose)
    assert has_loop is False
    assert gram is None

    degenerate = "looping output phrase now " * 8
    has_loop2, gram2 = detect_ngram_repetition_loop(degenerate)
    assert has_loop2 is True
    assert gram2 == "looping output phrase now"


@pytest.mark.asyncio
async def test_run_sanity_gate_sends_enable_thinking_false_and_no_answer_leak() -> None:
    captured_payloads: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_payloads.append(body)
            user_prompt = body["messages"][0]["content"]
            content = '{"status": "ok", "sum": 12}' if "7 + 5" in user_prompt else "Paris"
            resp = json.dumps({"choices": [{"message": {"content": f"<think>ok</think>{content}"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        res = await run_sanity_gate(
            base_url=f"http://127.0.0.1:{port}",
            model="thinking-model",
            reasoning_mode="auto",
        )
        assert res.passed is True
        assert len(captured_payloads) == 2
        for payload in captured_payloads:
            assert payload["max_tokens"] >= 512
            assert payload.get("chat_template_kwargs") == {"enable_thinking": False}
        # Ensure JSON prompt does not leak the literal expected sum `"sum": 12`
        assert "12" not in captured_payloads[0]["messages"][0]["content"]
        assert "paris" not in captured_payloads[1]["messages"][0]["content"].lower()
    finally:
        server.shutdown()
        server.server_close()


def test_corpus_85_fill_stays_within_n_ctx_with_headroom() -> None:
    n_ctx = 4096
    gen_tokens = 256
    target_fill = int(n_ctx * 0.85)  # 3481 tokens
    prompt = build_corpus_prompt(target_fill, max_n_ctx=n_ctx, gen_tokens=gen_tokens)
    assert len(prompt) == int(target_fill * 3.0)

    # Even if caller asks for 99% fill, headroom cap reserves gen_tokens + 256
    capped, _nonce = make_cold_prompt(int(n_ctx * 0.99), max_n_ctx=n_ctx, gen_tokens=gen_tokens)
    assert len(capped) == int((n_ctx - gen_tokens - 256) * 3.0)


def test_estimator_effective_kv_tokens_and_moe_alignment() -> None:
    art_swa = _hybrid_artifact().model_copy(
        update={"size_bytes": 19 * 1024 * 1024 * 1024, "n_ctx_train": 262144}
    )
    art_full = art_swa.model_copy(update={"metadata": {}})

    max_swa = estimate_max_n_ctx(artifact=art_swa, target_vram_mib=23552, kv_quant=KvQuant(k="q8_0", v="q8_0"))
    max_full = estimate_max_n_ctx(artifact=art_full, target_vram_mib=23552, kv_quant=KvQuant(k="q8_0", v="q8_0"))
    assert max_swa > max_full

    est = estimate_memory_footprint(
        artifact=art_swa,
        n_ctx=max_swa,
        target_vram_mib=23552,
        kv_quant=KvQuant(k="q8_0", v="q8_0"),
    )
    assert est.fits_vram is True

    # MoE offload without explicit moe_ram_mib should be consistent between both functions
    big_moe = art_full.model_copy(update={"size_bytes": 28 * 1024 * 1024 * 1024})
    moe_ctx = estimate_max_n_ctx(
        artifact=big_moe,
        target_vram_mib=23552,
        offload_strategy="moe_ram_offload",
        kv_quant=KvQuant(k="q8_0", v="q8_0"),
    )
    assert moe_ctx >= 2048


@pytest.mark.asyncio
async def test_probe_cpu_only_uses_host_ram_not_24576_fallback() -> None:
    hw = HardwareProfile(
        os_name="Linux",
        driver_version="570.124.04.01",
        gpus=[],
        host_memory=HostMemoryInfo(
            ram_total_mib=131072, ram_usable_mib=100000, ram_available_mib=90000
        ),
    )
    art = _hybrid_artifact().model_copy(update={"size_bytes": 30 * 1024 * 1024 * 1024, "n_ctx_train": 16384})
    cpu_slot = RunConfig(
        config_id="cpu-only-slot",
        status="uncalibrated",
        artifact_id=art.artifact_id,
        engine_component="llama.cpp:baseline",
        placement=ConfigPlacement(gpus=[], offload_strategy="vram_only"),
        runtime=ConfigRuntime(n_ctx=4096, parallel=1, kv_quant=KvQuant(k="q8_0", v="q8_0")),
    )
    seen_ctxs: list[int] = []

    async def _eval(n_ctx: int) -> ProbeStepMeasurement:
        seen_ctxs.append(n_ctx)
        return ProbeStepMeasurement(n_ctx=n_ctx, succeeded=True, decode_tps=12.0)

    res = await run_max_context_probe(config=cpu_slot, artifact=art, hw=hw, evaluator=_eval)
    # With 100 GiB host RAM (vs old hardcoded 24 GiB fallback), 30 GiB weights fit with full n_ctx_train!
    assert res.analytical_seed_n_ctx == 16384
    assert all(c <= 16384 for c in seen_ctxs)


@pytest.mark.asyncio
async def test_sse_metrics_reasoning_field_error_payload_and_zero_tokens() -> None:
    mode = {"value": "reasoning"}

    class Handler(BaseHTTPRequestHandler):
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
            if mode["value"] == "reasoning":
                frames = [
                    {"choices": [{"index": 0, "delta": {"reasoning": "step 1"}, "finish_reason": None}]},
                    {"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]},
                ]
            elif mode["value"] == "error":
                frames = [{"error": {"message": "context length exceeded"}}]
            else:
                frames = [{"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
            for frame in frames:
                self.wfile.write(f"data: {json.dumps(frame)}\n\n".encode())
                self.wfile.flush()
                time.sleep(0.01)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        res = await measure_sse_completion(
            base_url=f"http://127.0.0.1:{port}",
            model="m",
            prompt="hi",
        )
        assert "step 1" in res.reasoning_text
        assert res.output_text == "ok"
        assert res.generated_tokens == 2

        mode["value"] = "error"
        with pytest.raises(RuntimeError, match="context length exceeded"):
            await measure_sse_completion(base_url=f"http://127.0.0.1:{port}", model="m", prompt="hi")

        mode["value"] = "zero"
        with pytest.raises(RuntimeError, match="zero generated tokens"):
            await measure_sse_completion(base_url=f"http://127.0.0.1:{port}", model="m", prompt="hi")
    finally:
        server.shutdown()
        server.server_close()


def test_matrix_jsonl_scrubbing_driver_version_preservation_and_trial_gpu_pcie() -> None:
    assert scrub_text("570.124.04.01") == "570.124.04.01"
    assert scrub_text("192.168.1.42") == "<redacted-ip>"
    assert scrub_text("/home/alice/model.gguf") == "<redacted-path>/model.gguf"

    hw = _dual_gpu_hw()
    row = build_matrix_row(
        hw=hw,
        artifact_label="my-model",
        artifact_sha256="d" * 64,
        quant="Q4_K_M",
        trial={
            "engine_component": "llama.cpp:baseline",
            "engine_version": "b5000",
            "offload_strategy": "vram_only",
            "n_ctx": 8192,
            "parallel": 1,
            "prompt_fill_tokens": 4096,
            "kv_quant_k": "q8_0",
            "kv_quant_v": "q8_0",
        },
        gpu_metrics=[
            {
                "gpu_uuid": "GPU-1111",
                "pci_bus_id": "0000:0a:00.0",
                "gpu_name": "NVIDIA GeForce RTX 4090",
                "vram_total_mib": 24576,
                "peak_vram_mib": 15000,
            }
        ],
    )
    assert row["OS & Driver"] == "Linux / 570.124.04.01"
    assert row["PCIe/P2P"] == "Gen3x8/P2P=yes"

    # Unscrubbed input row must still be scrubbed in CSV and JSONL exports
    dirty_row = {
        **row,
        "Model (Repo + SHA)": "/home/bob/models/test 10.0.0.5 hf_abcdefghijklmno",
        "OS & Driver": "Linux / 570.124.04.01",
    }
    jsonl_obj = json.loads(export_matrix_jsonl([dirty_row]).strip())
    assert "/home/bob" not in jsonl_obj["Model (Repo + SHA)"]
    assert "10.0.0.5" not in jsonl_obj["Model (Repo + SHA)"]
    assert "hf_abcdefghijklmno" not in jsonl_obj["Model (Repo + SHA)"]
    assert jsonl_obj["OS & Driver"] == "Linux / 570.124.04.01"

    csv_text = export_matrix_csv([dirty_row])
    assert "570.124.04.01" in csv_text
    assert "10.0.0.5" not in csv_text


@pytest.mark.asyncio
async def test_snapshot_prefers_worker_process_vram_and_sampler_averages_active_power() -> None:
    class _Mem:
        total = 24 * 1024 * 1024 * 1024
        used = 20 * 1024 * 1024 * 1024  # Includes 2 GiB desktop VRAM

    class _Proc:
        def __init__(self, pid: int, used_bytes: int) -> None:
            self.pid = pid
            self.usedGpuMemory = used_bytes

    class _FakeNvml:
        NVML_TEMPERATURE_GPU = 0

        def __init__(self) -> None:
            self.powers_mw = [200_000, 300_000]
            self.calls = 0

        def nvmlInit(self) -> None:
            pass

        def nvmlShutdown(self) -> None:
            pass

        def nvmlDeviceGetCount(self) -> int:
            return 1

        def nvmlDeviceGetHandleByIndex(self, _idx: int) -> str:
            return "h0"

        def nvmlDeviceGetUUID(self, _h: str) -> bytes:
            return b"GPU-0000"

        def nvmlDeviceGetMemoryInfo(self, _h: str) -> _Mem:
            return _Mem()

        def nvmlDeviceGetComputeRunningProcesses(self, _h: str) -> list[_Proc]:
            return [
                _Proc(999, 2 * 1024 * 1024 * 1024),  # Unrelated desktop app
                _Proc(12345, 18 * 1024 * 1024 * 1024),  # Worker PID
            ]

        def nvmlDeviceGetTemperature(self, _h: str, _s: int) -> int:
            return 68

        def nvmlDeviceGetPowerUsage(self, _h: str) -> int:
            val = self.powers_mw[min(self.calls, len(self.powers_mw) - 1)]
            self.calls += 1
            return val

        def nvmlDeviceGetEnforcedPowerLimit(self, _h: str) -> int:
            return 350_000

        def nvmlDeviceGetCurrentClocksThrottleReasons(self, _h: str) -> int:
            return 0

    hw = _dual_gpu_hw()
    nvml = _FakeNvml()
    snap = _snapshot_gpu_metrics(nvml, hw, {"GPU-0000"}, worker_pids={12345})
    assert snap["GPU-0000"]["vram_used_mib"] == 18 * 1024

    nvml.calls = 0
    sampler = _ActiveTrialSampler(nvml=nvml, hw=hw, target_uuids={"GPU-0000"}, worker_pid=None)
    await sampler.sample_once()
    await sampler.sample_once()
    assert sampler.avg_power_w("GPU-0000") == pytest.approx(250.0)
