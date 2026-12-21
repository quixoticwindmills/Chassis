"""Pause-isolated ephemeral `_worker` benchmark runner with SQLite checkpoint/resume & crash safety."""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import statistics
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import psutil
import yaml

from chassis.bench.corpus import build_corpus_prompt, make_cold_prompt
from chassis.bench.probes import plan_mode_a_trials, plan_mode_b_trials
from chassis.bench.sanity import run_sanity_gate
from chassis.bench.sse_metrics import measure_sse_completion
from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    HardwareProfile,
    KvQuant,
    ModelArtifact,
    SlotConfig,
    utc_now_iso,
)
from chassis.core.recovery import RecoveryJournalManager
from chassis.core.workspace import Workspace
from chassis.db.engine import Database
from chassis.db.repos.audit_repo import AuditRepository
from chassis.db.repos.benchmark_repo import BenchmarkRepository
from chassis.engines.base import EngineAdapter
from chassis.hardware.power import PowerController
from chassis.hardware.probe import MIB, _safe_nvml_call
from chassis.router.client import RouterClient
from chassis.worker.supervisor import run_supervised_worker

PROFILES_DIR = Path(__file__).parent / "profiles"


@dataclass
class BenchProfile:
    name: str
    description: str = ""
    warmup_tokens: int = 128
    gen_tokens: int = 96
    passes: int = 1
    concurrencies: list[int] = field(default_factory=lambda: [1])
    fill_ratios: list[float] = field(default_factory=lambda: [0.10, 0.50])
    context_ladder: list[int] = field(default_factory=lambda: [8192, 16384, 32768, 65536])
    measure_prefix_restore: bool = False
    run_sanity_gate: bool = True
    power_limits_w: list[int] = field(default_factory=list)


def load_bench_profile(name: str, workspace: Workspace | None = None) -> BenchProfile:
    """Load a benchmark profile from `CHASSIS_HOME/config/bench_profiles/` or bundled defaults."""
    candidates: list[Path] = []
    if workspace is not None:
        candidates.append(workspace.bench_profiles_dir / f"{name}.yaml")
    candidates.append(PROFILES_DIR / f"{name}.yaml")

    for path in candidates:
        if path.is_file():
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            return BenchProfile(
                name=str(data.get("name", name)),
                description=str(data.get("description", "")),
                warmup_tokens=int(data.get("warmup_tokens", 128)),
                gen_tokens=int(data.get("gen_tokens", 96)),
                passes=int(data.get("passes", 1)),
                concurrencies=[int(c) for c in data.get("concurrencies", [1])],
                fill_ratios=[float(r) for r in data.get("fill_ratios", [0.10, 0.50])],
                context_ladder=[int(c) for c in data.get("context_ladder", [8192, 16384, 32768, 65536])],
                measure_prefix_restore=bool(data.get("measure_prefix_restore", False)),
                run_sanity_gate=bool(data.get("run_sanity_gate", True)),
                power_limits_w=[int(w) for w in data.get("power_limits_w", [])],
            )
    raise FileNotFoundError(f"Benchmark profile {name!r} not found")


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def _wait_for_worker_ready(port: int, check_endpoint: str = "/health", timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient(timeout=1.5) as client:
        while time.monotonic() < deadline:
            try:
                resp = await client.get(f"http://127.0.0.1:{port}{check_endpoint}")
                if resp.status_code == 200:
                    return
            except Exception:
                pass
            await asyncio.sleep(0.05)
    raise TimeoutError(f"Ephemeral benchmark worker on port {port} did not become ready in {timeout_s}s")


def _snapshot_gpu_metrics(nvml: Any | None, hw: HardwareProfile, target_uuids: set[str]) -> dict[str, dict[str, Any]]:
    """Read live per-GPU VRAM, temp, power, and throttle mask from NVML (or fallback from hw)."""
    result: dict[str, dict[str, Any]] = {}
    if nvml is None:
        for g in hw.gpus:
            if not target_uuids or g.gpu_uuid in target_uuids:
                result[g.gpu_uuid] = {
                    "gpu_uuid": g.gpu_uuid,
                    "pci_bus_id": g.pci_bus_id,
                    "gpu_name": g.name,
                    "vram_total_mib": g.vram_total_mib,
                    "vram_used_mib": 0,
                    "temp_c": None,
                    "power_w": None,
                    "power_limit_w": g.power_default_w,
                    "throttle_mask": 0,
                }
        return result

    initialized = False
    try:
        nvml.nvmlInit()
        initialized = True
        temp_gpu = getattr(nvml, "NVML_TEMPERATURE_GPU", 0)
        count = int(_safe_nvml_call(nvml.nvmlDeviceGetCount, default=0) or 0)
        for idx in range(count):
            h = nvml.nvmlDeviceGetHandleByIndex(idx)
            raw_uuid = _safe_nvml_call(nvml.nvmlDeviceGetUUID, h, default=f"GPU-{idx}")
            uuid_str = raw_uuid.decode() if isinstance(raw_uuid, bytes) else str(raw_uuid)
            if target_uuids and uuid_str not in target_uuids:
                continue
            gpu_info = hw.gpu_by_uuid(uuid_str)
            mem = _safe_nvml_call(nvml.nvmlDeviceGetMemoryInfo, h)
            temp_c = _safe_nvml_call(nvml.nvmlDeviceGetTemperature, h, temp_gpu)
            pwr_mw = _safe_nvml_call(nvml.nvmlDeviceGetPowerUsage, h)
            plim_mw = _safe_nvml_call(nvml.nvmlDeviceGetEnforcedPowerLimit, h)
            throttle = _safe_nvml_call(nvml.nvmlDeviceGetCurrentClocksThrottleReasons, h, default=0)
            result[uuid_str] = {
                "gpu_uuid": uuid_str,
                "pci_bus_id": gpu_info.pci_bus_id if gpu_info else f"0000:{idx:02x}:00.0",
                "gpu_name": gpu_info.name if gpu_info else f"GPU {idx}",
                "vram_total_mib": int(mem.total // MIB) if mem else (gpu_info.vram_total_mib if gpu_info else 0),
                "vram_used_mib": int(mem.used // MIB) if mem else 0,
                "temp_c": int(temp_c) if temp_c is not None else None,
                "power_w": round(float(pwr_mw) / 1000.0, 2) if pwr_mw is not None else None,
                "power_limit_w": round(float(plim_mw) / 1000.0, 2) if plim_mw is not None else None,
                "throttle_mask": int(throttle or 0),
            }
    finally:
        if initialized:
            _safe_nvml_call(nvml.nvmlShutdown)
    return result


def _measure_process_rss_mib(pid: int | None) -> int:
    if pid is None or pid <= 0:
        return 0
    try:
        proc = psutil.Process(pid)
        total = proc.memory_info().rss
        for child in proc.children(recursive=True):
            with contextlib.suppress(Exception):
                total += child.memory_info().rss
        return int(total // MIB)
    except Exception:
        return 0


class BenchmarkRunner:
    """Executes pause-isolated ephemeral `_worker` benchmark sweeps checkpointed to SQLite."""

    def __init__(
        self,
        *,
        workspace: Workspace,
        db: Database,
        config_store: ConfigStore,
        recovery: RecoveryJournalManager,
        router_client: RouterClient | None = None,
        power_controller: PowerController | None = None,
        nvml_backend: Any | None = None,
    ) -> None:
        self.workspace = workspace
        self.db = db
        self.bench_repo = BenchmarkRepository(db)
        self.audit_repo = AuditRepository(db)
        self.config_store = config_store
        self.recovery = recovery
        self.router_client = router_client
        self.power_controller = power_controller
        self.nvml_backend = nvml_backend
        self._cancel_events: dict[str, asyncio.Event] = {}
        self._exclusive_lock = asyncio.Lock()

    def cancel_run(self, run_id: str) -> bool:
        ev = self._cancel_events.get(run_id)
        if ev is not None:
            ev.set()
            return True
        return False

    async def create_sweep_run(
        self,
        *,
        slot: SlotConfig,
        artifact: ModelArtifact,
        engine_version: str,
        mode: str = "target_ctx",
        profile_name: str = "quick",
        kv_quants: list[KvQuant] | None = None,
        power_limits_w: list[int] | None = None,
    ) -> str:
        """Freeze a benchmark sweep plan and create pending trial rows in SQLite for checkpoint/resume."""
        profile = load_bench_profile(profile_name, self.workspace)
        powers = power_limits_w if power_limits_w is not None else profile.power_limits_w

        if mode == "speed_floor":
            trial_specs = plan_mode_b_trials(
                context_tiers=profile.context_ladder,
                parallel=slot.runtime.parallel,
                kv_quant=slot.runtime.kv_quant,
            )
        else:
            trial_specs = plan_mode_a_trials(
                locked_n_ctx=slot.runtime.n_ctx,
                parallel=slot.runtime.parallel,
                kv_quants=kv_quants or [slot.runtime.kv_quant],
                fill_ratios=profile.fill_ratios,
                power_limits_w=powers,
            )

        run_id = f"run-{uuid.uuid4().hex[:12]}"
        await self.bench_repo.create_run(
            run_id=run_id,
            mode=mode,
            profile_name=profile.name,
            slot_id=slot.slot_id,
            artifact_sha256=artifact.sha256,
            config={
                "profile": profile.__dict__,
                "slot_id": slot.slot_id,
                "engine_component": slot.engine_component,
                "engine_version": engine_version,
                "trial_count": len(trial_specs),
            },
            status="queued",
        )

        for seq, spec in enumerate(trial_specs, start=1):
            trial_id = f"{run_id}-t{seq:03d}"
            await self.bench_repo.create_trial(
                trial_id=trial_id,
                run_id=run_id,
                seq=seq,
                engine_component=slot.engine_component,
                engine_version=engine_version,
                offload_strategy=slot.placement.offload_strategy,
                quality_shortcuts=list(slot.runtime.quality_shortcuts),
                n_ctx=int(spec["n_ctx"]),
                parallel=int(spec["parallel"]),
                prompt_fill_tokens=int(spec["prompt_fill_tokens"]),
                kv_quant_k=str(spec["kv_quant_k"]),
                kv_quant_v=str(spec["kv_quant_v"]),
                concurrency=profile.concurrencies[0] if profile.concurrencies else 1,
                power_cap_w=spec.get("power_cap_w"),
                flags=spec.get("flags", {}),
                status="pending",
            )
        return run_id

    async def execute_run(
        self,
        *,
        run_id: str,
        slot: SlotConfig,
        artifact: ModelArtifact,
        adapter: EngineAdapter,
        binary_path: Path,
        hw: HardwareProfile,
        template_path: Path | None = None,
        lora_paths: dict[int, Path] | None = None,
        prefer_systemd: bool = False,
        pause_router: bool = True,
    ) -> dict[str, Any]:
        """Run (or resume) all pending trials of `run_id` inside pause-isolated ephemeral workers."""
        run = await self.bench_repo.get_run(run_id)
        if run is None:
            raise KeyError(f"Benchmark run {run_id!r} not found")

        run_cfg = json.loads(run["config_json"])
        profile_data = run_cfg.get("profile", {})
        passes = max(1, int(profile_data.get("passes", 1)))
        gen_tokens = max(8, int(profile_data.get("gen_tokens", 64)))
        measure_prefix = bool(profile_data.get("measure_prefix_restore", False))
        do_sanity = bool(profile_data.get("run_sanity_gate", True))

        cancel_ev = asyncio.Event()
        self._cancel_events[run_id] = cancel_ev
        baseline_power_w: dict[str, int] = {}
        paused_globally = False

        async with self._exclusive_lock:
            await self.bench_repo.update_run_status(run_id, "running")
            try:
                # 1. Journal & pause llama-swap so client traffic on :8080 cannot reload GPUs mid-sweep
                if pause_router and self.router_client is not None:
                    self.recovery.record_paused_slots(["*"])
                    with contextlib.suppress(Exception):
                        await self.router_client.pause_all()
                        paused_globally = True

                trials = await self.bench_repo.list_trials(run_id)
                target_uuids = {g.gpu_uuid for g in slot.placement.gpus}
                completed_count = 0
                failed_count = 0

                for trial in trials:
                    if cancel_ev.is_set():
                        await self.bench_repo.update_run_status(run_id, "cancelled")
                        return {"run_id": run_id, "status": "cancelled", "completed": completed_count}

                    if trial["status"] in ("passed", "failed", "oom", "skipped"):
                        if trial["status"] == "passed":
                            completed_count += 1
                        continue

                    trial_id = trial["trial_id"]
                    await self.bench_repo.update_trial(
                        trial_id, status="running", started_at=utc_now_iso()
                    )

                    # Apply optional power cap for this trial (recording baseline in recovery_journal)
                    power_cap_w = trial["power_cap_w"]
                    if (
                        power_cap_w is not None
                        and self.power_controller is not None
                        and self.power_controller.enabled
                    ):
                        for binding in slot.placement.gpus:
                            gpu_info = hw.gpu_by_uuid(binding.gpu_uuid)
                            if gpu_info and gpu_info.pci_bus_id not in baseline_power_w and gpu_info.power_default_w:
                                baseline_power_w[gpu_info.pci_bus_id] = int(gpu_info.power_default_w)
                                self.recovery.record_power_baseline(
                                    gpu_info.pci_bus_id, int(gpu_info.power_default_w)
                                )
                            await self.power_controller.set_power_limit(
                                hw, binding.pci_bus_id, int(power_cap_w)
                            )

                    # Build ephemeral trial slot config
                    trial_slot = slot.model_copy(deep=True)
                    trial_slot.runtime.n_ctx = int(trial["n_ctx"])
                    trial_slot.runtime.parallel = int(trial["parallel"])
                    trial_slot.runtime.kv_quant = KvQuant(
                        k=str(trial["kv_quant_k"]), v=str(trial["kv_quant_v"])
                    )
                    port = _free_loopback_port()
                    worker_stop = asyncio.Event()
                    pid_box: list[int] = []

                    def _capture_pid(handle: Any, box: list[int] = pid_box) -> None:
                        box.append(handle.pid)

                    worker_task = asyncio.create_task(
                        run_supervised_worker(
                            workspace=self.workspace,
                            slot=trial_slot,
                            artifact=artifact,
                            adapter=adapter,
                            binary_path=binary_path,
                            port=port,
                            hw=hw,
                            template_path=template_path,
                            lora_paths=lora_paths,
                            prefer_systemd=prefer_systemd,
                            nvml_backend=self.nvml_backend,
                            external_stop_event=worker_stop,
                            on_started=_capture_pid,
                        )
                    )

                    try:
                        await _wait_for_worker_ready(port, adapter.check_endpoint, timeout_s=20.0)
                        worker_pid = pid_box[0] if pid_box else None
                        startup_rss = _measure_process_rss_mib(worker_pid)
                        gpu_start = _snapshot_gpu_metrics(self.nvml_backend, hw, target_uuids)

                        ttfts: list[float] = []
                        prefills: list[float] = []
                        decodes: list[float] = []
                        walls: list[float] = []
                        eng_prefill: float | None = None
                        eng_decode: float | None = None
                        eng_prompt_ms: float | None = None
                        last_output = ""
                        peak_rss = startup_rss
                        peak_gpu = {u: dict(m) for u, m in gpu_start.items()}

                        base_url = f"http://127.0.0.1:{port}"
                        fill_tokens = int(trial["prompt_fill_tokens"])

                        # Cold Prefill passes (cache-busted with unique random nonce each pass)
                        for p_idx in range(passes):
                            prompt_text, _nonce = make_cold_prompt(fill_tokens, seed=42 + p_idx)
                            res = await measure_sse_completion(
                                base_url=base_url,
                                model=trial_slot.slot_id,
                                prompt=prompt_text,
                                max_tokens=gen_tokens,
                                estimated_prompt_tokens=fill_tokens,
                                adapter=adapter,
                            )
                            ttfts.append(res.client_ttft_ms)
                            prefills.append(res.client_effective_prefill_tps)
                            decodes.append(res.client_decode_tps)
                            walls.append(res.client_wall_tps)
                            last_output = res.output_text
                            if res.engine_timings:
                                eng_prefill = res.engine_timings.prefill_tps
                                eng_decode = res.engine_timings.decode_tps
                                eng_prompt_ms = res.engine_timings.prompt_eval_ms

                            peak_rss = max(peak_rss, _measure_process_rss_mib(worker_pid))
                            snap = _snapshot_gpu_metrics(self.nvml_backend, hw, target_uuids)
                            for u, cur in snap.items():
                                if u not in peak_gpu:
                                    peak_gpu[u] = dict(cur)
                                else:
                                    peak_gpu[u]["vram_used_mib"] = max(
                                        peak_gpu[u]["vram_used_mib"], cur["vram_used_mib"]
                                    )
                                    if cur["temp_c"] is not None:
                                        prev_t = peak_gpu[u].get("temp_c")
                                        peak_gpu[u]["temp_c"] = (
                                            cur["temp_c"] if prev_t is None else max(prev_t, cur["temp_c"])
                                        )
                                    peak_gpu[u]["throttle_mask"] |= cur["throttle_mask"]

                        # Optional separate Prefix-Cache Restore phase
                        prefix_restore_ttft: float | None = None
                        if measure_prefix:
                            shared_prompt = build_corpus_prompt(fill_tokens, seed=777, nonce="fixed-prefix")
                            await measure_sse_completion(
                                base_url=base_url,
                                model=trial_slot.slot_id,
                                prompt=shared_prompt,
                                max_tokens=16,
                                estimated_prompt_tokens=fill_tokens,
                                adapter=adapter,
                            )
                            restore_res = await measure_sse_completion(
                                base_url=base_url,
                                model=trial_slot.slot_id,
                                prompt=shared_prompt,
                                max_tokens=16,
                                estimated_prompt_tokens=fill_tokens,
                                adapter=adapter,
                            )
                            prefix_restore_ttft = restore_res.client_ttft_ms

                        # 1-second output-sanity gate
                        sanity_passed: int | None = None
                        sanity_details: str | None = None
                        if do_sanity:
                            sanity = await run_sanity_gate(
                                base_url=base_url,
                                model=trial_slot.slot_id,
                                sample_output=last_output,
                            )
                            sanity_passed = 1 if sanity.passed else 0
                            sanity_details = json.dumps(sanity.details)

                        med_decode = round(statistics.median(decodes), 3)
                        total_power_w = sum(
                            float(g["power_w"]) for g in peak_gpu.values() if g.get("power_w") is not None
                        )
                        toks_per_watt = (
                            round(med_decode / total_power_w, 4) if total_power_w > 0 else None
                        )

                        await self.bench_repo.update_trial(
                            trial_id,
                            status="passed",
                            client_ttft_ms=round(statistics.median(ttfts), 3),
                            client_effective_prefill_tps=round(statistics.median(prefills), 3),
                            client_decode_tps=med_decode,
                            client_wall_tps=round(statistics.median(walls), 3),
                            engine_prefill_tps=eng_prefill,
                            engine_decode_tps=eng_decode,
                            engine_prompt_eval_ms=eng_prompt_ms,
                            prefix_restore_ttft_ms=prefix_restore_ttft,
                            host_startup_rss_mib=startup_rss,
                            host_peak_rss_mib=peak_rss,
                            host_peak_rss_delta_mib=max(0, peak_rss - startup_rss),
                            toks_per_watt=toks_per_watt,
                            sanity_passed=sanity_passed,
                            sanity_details_json=sanity_details,
                            finished_at=utc_now_iso(),
                        )
                        await self.bench_repo.upsert_trial_gpu_metrics(
                            trial_id,
                            [
                                {
                                    "gpu_uuid": u,
                                    "pci_bus_id": m["pci_bus_id"],
                                    "gpu_name": m["gpu_name"],
                                    "vram_total_mib": m["vram_total_mib"],
                                    "peak_vram_mib": m["vram_used_mib"],
                                    "start_temp_c": gpu_start.get(u, {}).get("temp_c"),
                                    "peak_temp_c": m["temp_c"],
                                    "avg_power_w": m["power_w"],
                                    "power_limit_w": m["power_limit_w"],
                                    "throttle_mask": m["throttle_mask"],
                                }
                                for u, m in peak_gpu.items()
                            ],
                        )
                        completed_count += 1
                    except Exception as exc:
                        failed_count += 1
                        await self.bench_repo.update_trial(
                            trial_id,
                            status="failed",
                            error_reason=str(exc),
                            finished_at=utc_now_iso(),
                        )
                    finally:
                        worker_stop.set()
                        with contextlib.suppress(Exception):
                            await asyncio.wait_for(worker_task, timeout=10.0)

                final_status = "completed" if completed_count > 0 or failed_count == 0 else "failed"
                summary = {
                    "completed_trials": completed_count,
                    "failed_trials": failed_count,
                    "total_trials": len(trials),
                }
                await self.bench_repo.update_run_status(run_id, final_status, summary=summary)
                return {"run_id": run_id, "status": final_status, **summary}
            finally:
                # Always restore baseline GPU power limits
                if baseline_power_w and self.power_controller is not None and self.power_controller.enabled:
                    for pci, watts in baseline_power_w.items():
                        with contextlib.suppress(Exception):
                            await self.power_controller.set_power_limit(hw, pci, watts)
                    self.recovery.clear_power_baseline()
                # Always resume paused router slots and clear journal
                if paused_globally and self.router_client is not None:
                    with contextlib.suppress(Exception):
                        await self.router_client.resume_all()
                if pause_router:
                    self.recovery.clear_paused_slots()
                self._cancel_events.pop(run_id, None)
