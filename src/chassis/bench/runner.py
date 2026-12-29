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
from chassis.bench.probes import (
    ProbeStepMeasurement,
    plan_mode_a_trials,
    plan_mode_b_trials,
    run_max_context_probe,
    write_calibrated_capacities_to_config,
)
from chassis.bench.sanity import run_sanity_gate
from chassis.bench.sse_metrics import measure_sse_completion
from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    HardwareProfile,
    KvQuant,
    ModelArtifact,
    RunConfig,
    utc_now_iso,
)
from chassis.core.paths import safe_resolve_under, validate_safe_segment
from chassis.core.recovery import RecoveryJournalManager
from chassis.core.workspace import Workspace
from chassis.db.engine import Database
from chassis.db.repos.audit_repo import AuditRepository
from chassis.db.repos.benchmark_repo import BenchmarkRepository
from chassis.engines.base import EngineAdapter
from chassis.engines.declarative import eval_native_template
from chassis.hardware.nvml import NvmlSession
from chassis.hardware.power import PowerController
from chassis.hardware.probe import MIB, _safe_nvml_call
from chassis.router.client import RouterClient
from chassis.worker.supervisor import (
    WorkerSpecFile,
    run_supervised_worker,
    spawn_ephemeral_worker,
)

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
    safe_name = validate_safe_segment(name, field_name="profile_name", allow_dot_inside=True)
    candidates: list[Path] = []
    if workspace is not None:
        candidates.append(
            safe_resolve_under(workspace.bench_profiles_dir, f"{safe_name}.yaml", allow_self=False)
        )
    candidates.append(safe_resolve_under(PROFILES_DIR, f"{safe_name}.yaml", allow_self=False))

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


def _collect_pid_tree(pid: int | None) -> set[int]:
    """Return the worker PID plus all live descendant PIDs."""
    if pid is None or pid <= 0:
        return set()
    pids = {int(pid)}
    with contextlib.suppress(Exception):
        proc = psutil.Process(int(pid))
        for child in proc.children(recursive=True):
            with contextlib.suppress(Exception):
                pids.add(int(child.pid))
    return pids


def _snapshot_gpu_metrics(
    nvml: Any | None,
    hw: HardwareProfile,
    target_uuids: set[str],
    *,
    worker_pids: set[int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Read live per-GPU VRAM (preferring worker PID tree), temp, power, and throttle mask from NVML."""
    result: dict[str, dict[str, Any]] = {}

    def _fallback_zeros() -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for g in hw.gpus:
            if not target_uuids or g.gpu_uuid in target_uuids:
                out[g.gpu_uuid] = {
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
        return out

    try:
        with NvmlSession(nvml) as active_nvml:
            if active_nvml is None:
                return _fallback_zeros()
            temp_gpu = getattr(active_nvml, "NVML_TEMPERATURE_GPU", 0)
            count = int(_safe_nvml_call(active_nvml.nvmlDeviceGetCount, default=0) or 0)
            for idx in range(count):
                h = active_nvml.nvmlDeviceGetHandleByIndex(idx)
                raw_uuid = _safe_nvml_call(active_nvml.nvmlDeviceGetUUID, h, default=f"GPU-{idx}")
                uuid_str = raw_uuid.decode() if isinstance(raw_uuid, bytes) else str(raw_uuid)
                if target_uuids and uuid_str not in target_uuids:
                    continue
                gpu_info = hw.gpu_by_uuid(uuid_str)
                mem = _safe_nvml_call(active_nvml.nvmlDeviceGetMemoryInfo, h)
                vram_used_mib = int(mem.used // MIB) if mem else 0

                # Prefer per-process VRAM for the ephemeral worker PID tree so desktop VRAM on display GPUs
                # is not double-counted; fall back to device-level VRAM if the worker PID isn't reported.
                if worker_pids and hasattr(active_nvml, "nvmlDeviceGetComputeRunningProcesses"):
                    procs = _safe_nvml_call(active_nvml.nvmlDeviceGetComputeRunningProcesses, h)
                    if procs:
                        proc_bytes = 0
                        matched = False
                        for p in procs:
                            p_pid = getattr(p, "pid", None)
                            if p_pid is not None and int(p_pid) in worker_pids:
                                used_mem = getattr(p, "usedGpuMemory", None)
                                if isinstance(used_mem, int) and used_mem >= 0:
                                    proc_bytes += used_mem
                                    matched = True
                        if matched:
                            vram_used_mib = int(proc_bytes // MIB)

                temp_c = _safe_nvml_call(active_nvml.nvmlDeviceGetTemperature, h, temp_gpu)
                pwr_mw = _safe_nvml_call(active_nvml.nvmlDeviceGetPowerUsage, h)
                plim_mw = _safe_nvml_call(active_nvml.nvmlDeviceGetEnforcedPowerLimit, h)
                throttle = _safe_nvml_call(active_nvml.nvmlDeviceGetCurrentClocksThrottleReasons, h, default=0)
                result[uuid_str] = {
                    "gpu_uuid": uuid_str,
                    "pci_bus_id": gpu_info.pci_bus_id if gpu_info else f"0000:{idx:02x}:00.0",
                    "gpu_name": gpu_info.name if gpu_info else f"GPU {idx}",
                    "vram_total_mib": int(mem.total // MIB) if mem else (gpu_info.vram_total_mib if gpu_info else 0),
                    "vram_used_mib": vram_used_mib,
                    "temp_c": int(temp_c) if temp_c is not None else None,
                    "power_w": round(float(pwr_mw) / 1000.0, 2) if pwr_mw is not None else None,
                    "power_limit_w": round(float(plim_mw) / 1000.0, 2) if plim_mw is not None else None,
                    "throttle_mask": int(throttle or 0),
                }
    except Exception:
        return _fallback_zeros()
    return result or _fallback_zeros()


def _single_proc_anon_rss_bytes(proc: psutil.Process) -> int:
    """Measure anonymous RSS bytes (excluding mmap'd model weights) for a single process."""
    status_path = Path(f"/proc/{proc.pid}/status")
    if status_path.is_file():
        with contextlib.suppress(Exception):
            for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("RssAnon:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    with contextlib.suppress(Exception):
        full = proc.memory_full_info()
        uss = getattr(full, "uss", None)
        if isinstance(uss, int) and uss >= 0:
            return uss
    with contextlib.suppress(Exception):
        return int(proc.memory_info().rss)
    return 0


def _measure_process_rss_mib(pid: int | None) -> int:
    if pid is None or pid <= 0:
        return 0
    try:
        proc = psutil.Process(pid)
        total = _single_proc_anon_rss_bytes(proc)
        for child in proc.children(recursive=True):
            with contextlib.suppress(Exception):
                total += _single_proc_anon_rss_bytes(child)
        return int(total // MIB)
    except Exception:
        return 0


class _ActiveTrialSampler:
    """Async 150ms background sampler capturing live NVML VRAM/power/temp/throttle & anonymous RSS."""

    def __init__(
        self,
        *,
        nvml: Any | None,
        hw: HardwareProfile,
        target_uuids: set[str],
        worker_pid: int | None,
        interval_s: float = 0.15,
        initial_gpu: dict[str, dict[str, Any]] | None = None,
        initial_rss_mib: int = 0,
    ) -> None:
        self.nvml = nvml
        self.hw = hw
        self.target_uuids = target_uuids
        self.worker_pid = worker_pid
        self.interval_s = interval_s
        self.peak_rss_mib = int(initial_rss_mib)
        self.peak_gpu: dict[str, dict[str, Any]] = (
            {u: dict(m) for u, m in initial_gpu.items()} if initial_gpu else {}
        )
        self.start_temp_c: dict[str, int | None] = {
            u: m.get("temp_c") for u, m in self.peak_gpu.items()
        }
        self._power_samples: dict[str, list[float]] = {}
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    def _merge_sample(self, snap: dict[str, dict[str, Any]], rss_mib: int) -> None:
        self.peak_rss_mib = max(self.peak_rss_mib, rss_mib)
        for u, cur in snap.items():
            if u not in self.start_temp_c and cur.get("temp_c") is not None:
                self.start_temp_c[u] = cur["temp_c"]
            if cur.get("power_w") is not None:
                self._power_samples.setdefault(u, []).append(float(cur["power_w"]))
            if u not in self.peak_gpu:
                self.peak_gpu[u] = dict(cur)
            else:
                self.peak_gpu[u]["vram_used_mib"] = max(
                    int(self.peak_gpu[u].get("vram_used_mib") or 0),
                    int(cur.get("vram_used_mib") or 0),
                )
                if cur.get("temp_c") is not None:
                    prev_t = self.peak_gpu[u].get("temp_c")
                    self.peak_gpu[u]["temp_c"] = (
                        cur["temp_c"] if prev_t is None else max(prev_t, cur["temp_c"])
                    )
                if cur.get("power_w") is not None:
                    prev_p = self.peak_gpu[u].get("power_w")
                    self.peak_gpu[u]["power_w"] = (
                        cur["power_w"] if prev_p is None else max(prev_p, cur["power_w"])
                    )
                self.peak_gpu[u]["throttle_mask"] = int(
                    self.peak_gpu[u].get("throttle_mask") or 0
                ) | int(cur.get("throttle_mask") or 0)

    def _poll_blocking(self) -> tuple[dict[str, dict[str, Any]], int]:
        pids = _collect_pid_tree(self.worker_pid)
        snap = _snapshot_gpu_metrics(self.nvml, self.hw, self.target_uuids, worker_pids=pids)
        rss = _measure_process_rss_mib(self.worker_pid)
        return snap, rss

    async def sample_once(self) -> None:
        snap, rss = await asyncio.to_thread(self._poll_blocking)
        self._merge_sample(snap, rss)

    async def _run(self) -> None:
        while not self._stop.is_set():
            with contextlib.suppress(Exception):
                await self.sample_once()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._stop.wait(), timeout=self.interval_s)

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(self._task, timeout=2.0)
            self._task = None

    def avg_power_w(self, gpu_uuid: str) -> float | None:
        samples = self._power_samples.get(gpu_uuid)
        if samples:
            return round(statistics.fmean(samples), 2)
        val = self.peak_gpu.get(gpu_uuid, {}).get("power_w")
        return float(val) if val is not None else None

    def total_active_power_w(self) -> float:
        total = 0.0
        for u in self.peak_gpu:
            avg_p = self.avg_power_w(u)
            if avg_p is not None:
                total += avg_p
        return total

    def gpu_metric_rows(self) -> list[dict[str, Any]]:
        return [
            {
                "gpu_uuid": u,
                "pci_bus_id": m["pci_bus_id"],
                "gpu_name": m["gpu_name"],
                "vram_total_mib": m["vram_total_mib"],
                "peak_vram_mib": m["vram_used_mib"],
                "start_temp_c": self.start_temp_c.get(u),
                "peak_temp_c": m["temp_c"],
                "avg_power_w": self.avg_power_w(u),
                "power_limit_w": m["power_limit_w"],
                "throttle_mask": m["throttle_mask"],
            }
            for u, m in self.peak_gpu.items()
        ]


def _apply_trial_flags(trial_config: RunConfig, raw_flags: Any) -> None:
    """Apply CLI args, engine_config_overrides, and env overrides from a trial's flags dict."""
    flags: dict[str, Any]
    if isinstance(raw_flags, str):
        try:
            parsed = json.loads(raw_flags)
            flags = parsed if isinstance(parsed, dict) else {}
        except Exception:
            flags = {}
    elif isinstance(raw_flags, dict):
        flags = raw_flags
    else:
        return

    if not flags:
        return

    for key, value in flags.items():
        if key in ("extra_args", "cli_args") and isinstance(value, list):
            trial_config.runtime.extra_args.extend(str(v) for v in value)
        elif key in ("overrides", "engine_config_overrides") and isinstance(value, dict):
            trial_config.runtime.engine_config_overrides.update(value)
        elif key in ("env", "extra_env") and isinstance(value, dict):
            for ek, ev in value.items():
                trial_config.runtime.extra_env[str(ek)] = str(ev)
        elif key == "quality_shortcuts" and isinstance(value, list):
            for sc in value:
                if str(sc) not in trial_config.runtime.quality_shortcuts:
                    trial_config.runtime.quality_shortcuts.append(str(sc))
        elif key.startswith("-"):
            if value is True:
                trial_config.runtime.extra_args.append(key)
            elif value is False or value is None:
                continue
            elif isinstance(value, list):
                for item in value:
                    trial_config.runtime.extra_args.extend([key, str(item)])
            else:
                trial_config.runtime.extra_args.extend([key, str(value)])
        else:
            trial_config.runtime.engine_config_overrides[key] = value


def _map_gpu_peaks_to_pools(
    peak_gpu: dict[str, dict[str, Any]],
    config: RunConfig,
    hw: HardwareProfile,
    *,
    peak_rss_mib: int = 0,
) -> dict[str, int]:
    """Map NVML GPU-UUID peak VRAM measurements (and host RSS for offloaded configs) to pool names."""
    uuid_to_pool: dict[str, str] = {g.gpu_uuid: g.pool for g in hw.gpus}
    for binding in config.placement.gpus:
        uuid_to_pool.setdefault(binding.gpu_uuid, binding.pool)

    peaks_by_pool: dict[str, int] = {}
    for gpu_uuid, metrics in peak_gpu.items():
        pool = uuid_to_pool.get(gpu_uuid)
        if pool:
            used = int(metrics.get("vram_used_mib") or 0)
            peaks_by_pool[pool] = max(peaks_by_pool.get(pool, 0), used)

    if peak_rss_mib > 0 and config.placement.offload_strategy != "vram_only":
        peaks_by_pool["ram"] = max(peaks_by_pool.get("ram", 0), int(peak_rss_mib))
    return peaks_by_pool


_KNOB_TIER_ORDER: dict[str, int] = {
    "quick": 0,
    "reasonable": 1,
    "exhaustive": 2,
}


def _knob_value_to_flags(knob: Any, value: Any) -> dict[str, Any]:
    """Convert a single manifest TuningKnobSpec + value into a trial flags dict."""
    flags: dict[str, Any] = {}
    applies_to = getattr(knob, "applies_to", None)
    override_key = getattr(knob, "override_key", None)
    env_key = getattr(knob, "env_key", None)
    flag_list = list(getattr(knob, "flag", None) or [])
    flag_true = list(getattr(knob, "flag_true", None) or [])
    flag_false = list(getattr(knob, "flag_false", None) or [])
    shortcut_when_not = list(getattr(knob, "quality_shortcut_when_not", None) or [])

    if applies_to == "runtime.kv_quant":
        flags["kv_quant"] = str(value)
    elif override_key:
        flags["overrides"] = {str(override_key): value}
    elif env_key:
        flags["env"] = {str(env_key): str(value)}
    elif value is True and flag_true:
        flags["extra_args"] = [str(eval_native_template(str(a), {"value": value})) for a in flag_true]
    elif value is False and flag_false:
        flags["extra_args"] = [str(eval_native_template(str(a), {"value": value})) for a in flag_false]
    elif flag_list:
        if isinstance(value, bool):
            if value:
                flags["extra_args"] = [
                    str(eval_native_template(str(a), {"value": value})) for a in flag_list
                ]
        else:
            has_placeholder = any("{{" in str(a) or "{%" in str(a) for a in flag_list)
            args = [str(eval_native_template(str(a), {"value": value})) for a in flag_list]
            if len(args) == 1 and not has_placeholder:
                args.append(str(value))
            flags["extra_args"] = args

    if shortcut_when_not and value not in shortcut_when_not:
        knob_name = str(getattr(knob, "name", "knob"))
        tag = f"kv_quant:{value}" if applies_to == "runtime.kv_quant" else f"{knob_name}:{value}"
        flags["quality_shortcuts"] = [tag]
    return flags


def _merge_flag_dicts(base: dict[str, Any], delta: dict[str, Any]) -> dict[str, Any]:
    """Merge two trial flags dicts cleanly without mutating either input."""
    merged: dict[str, Any] = {}
    for key, val in base.items():
        if isinstance(val, dict):
            merged[key] = dict(val)
        elif isinstance(val, list):
            merged[key] = list(val)
        else:
            merged[key] = val
    for key, val in delta.items():
        if key in ("extra_args", "cli_args", "quality_shortcuts") and isinstance(val, list):
            existing = list(merged.get(key) or [])
            if key == "quality_shortcuts":
                for item in val:
                    if item not in existing:
                        existing.append(item)
            else:
                existing.extend(val)
            merged[key] = existing
        elif key in ("overrides", "engine_config_overrides", "env", "extra_env") and isinstance(val, dict):
            existing = dict(merged.get(key) or {})
            existing.update(val)
            merged[key] = existing
        else:
            merged[key] = val
    return merged


def _knob_value_allowed_for_hw(
    knob: Any,
    value: Any,
    hw: HardwareProfile | None,
    config: RunConfig | None,
) -> bool:
    min_sm_map = getattr(knob, "min_sm", None) or {}
    req_sm = min_sm_map.get(str(value))
    if req_sm is None or hw is None or not hw.gpus:
        return True
    target_uuids = {g.gpu_uuid for g in config.placement.gpus} if config and config.placement.gpus else set()
    target_gpus = [g for g in hw.gpus if not target_uuids or g.gpu_uuid in target_uuids]
    if not target_gpus:
        return True
    return all((g.sm_major, g.sm_minor) >= tuple(req_sm) for g in target_gpus)


def _expand_tuning_knob_kv_quants(
    adapter: EngineAdapter | None,
    profile_name: str,
    *,
    hw: HardwareProfile | None = None,
    config: RunConfig | None = None,
) -> list[KvQuant] | None:
    """Return KV quant candidates from any eligible `applies_to: runtime.kv_quant` knob."""
    manifest = getattr(adapter, "manifest", None) if adapter is not None else None
    knobs = list(getattr(manifest, "tuning_knobs", None) or [])
    if not knobs:
        return None
    max_tier = _KNOB_TIER_ORDER.get(profile_name.strip().lower(), 1)
    for knob in knobs:
        if getattr(knob, "applies_to", None) != "runtime.kv_quant":
            continue
        knob_tier = _KNOB_TIER_ORDER.get(str(getattr(knob, "tier", "reasonable")), 1)
        if knob_tier > max_tier:
            continue
        raw_values = list(getattr(knob, "values", None) or [])
        eligible = [v for v in raw_values if _knob_value_allowed_for_hw(knob, v, hw, config)]
        if eligible:
            return [KvQuant(k=str(v), v=str(v)) for v in eligible]
    return None


def _expand_tuning_knob_variants(
    adapter: EngineAdapter | None,
    profile_name: str,
    *,
    hw: HardwareProfile | None = None,
    config: RunConfig | None = None,
) -> list[dict[str, Any]]:
    """Expand manifest.tuning_knobs into default + one-factor-at-a-time flag variants (no duplicate flags)."""
    manifest = getattr(adapter, "manifest", None) if adapter is not None else None
    knobs = list(getattr(manifest, "tuning_knobs", None) or [])
    if not knobs:
        return [{}]

    max_tier = _KNOB_TIER_ORDER.get(profile_name.strip().lower(), 1)
    flag_knobs: list[Any] = []
    default_assignments: dict[str, Any] = {}
    sweepable: list[tuple[Any, list[Any], Any]] = []

    for knob in knobs:
        applies_to = getattr(knob, "applies_to", None)
        if applies_to == "runtime.kv_quant":
            continue
        knob_tier = _KNOB_TIER_ORDER.get(str(getattr(knob, "tier", "reasonable")), 1)
        raw_values = list(getattr(knob, "values", None) or [])
        eligible_values = [v for v in raw_values if _knob_value_allowed_for_hw(knob, v, hw, config)]

        flag_knobs.append(knob)
        default_val = getattr(knob, "default", None)
        if default_val is not None and _knob_value_allowed_for_hw(knob, default_val, hw, config):
            default_assignments[knob.name] = default_val
        if knob_tier <= max_tier and len(eligible_values) > 1:
            sweepable.append((knob, eligible_values, default_val))

    def _materialize(assignments: dict[str, Any]) -> dict[str, Any]:
        combined: dict[str, Any] = {}
        for knob in flag_knobs:
            if knob.name in assignments:
                combined = _merge_flag_dicts(combined, _knob_value_to_flags(knob, assignments[knob.name]))
        return combined

    variants: list[dict[str, Any]] = [_materialize(default_assignments)]
    seen_keys: set[str] = {json.dumps(variants[0], sort_keys=True)}
    for knob, values, default_val in sweepable:
        for val in values:
            if val == default_val:
                continue
            cand = dict(default_assignments)
            cand[knob.name] = val
            mat = _materialize(cand)
            sig = json.dumps(mat, sort_keys=True)
            if sig not in seen_keys:
                seen_keys.add(sig)
                variants.append(mat)
    return variants


_UNQUANTIZED_KV_TYPES = frozenset({"f16", "bf16", "f32", "fp16", "fp32"})


def _is_incompatible_flash_attn_kv(spec: dict[str, Any], engine_component: str) -> str | None:
    """Return a skip reason when a llama.cpp trial disables flash_attn with quantized V cache."""
    if not engine_component.startswith("llama.cpp"):
        return None
    kv_v = str(spec.get("kv_quant_v", "f16")).strip().lower()
    if kv_v in _UNQUANTIZED_KV_TYPES:
        return None
    flags = spec.get("flags") or {}
    extra_args = [str(a) for a in (flags.get("extra_args") or [])]
    fa_off = False
    for idx, arg in enumerate(extra_args):
        low = arg.lower()
        if low in {"--flash-attn=off", "--flash-attn=0", "--flash-attn=false", "-fa=off", "-fa=0"}:
            fa_off = True
            break
        if (
            low in {"--flash-attn", "-fa"}
            and idx + 1 < len(extra_args)
            and extra_args[idx + 1].strip().lower() in {"off", "0", "false"}
        ):
            fa_off = True
            break
    if fa_off:
        return f"Skipped expected_unsupported_variant: quantized V cache ({kv_v}) requires --flash-attn on"
    return None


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
        lease_manager: Any | None = None,
        registry: Any | None = None,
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
        self.lease_manager = lease_manager
        self.registry = registry
        self._cancel_events: dict[str, asyncio.Event] = {}
        self._exclusive_lock = asyncio.Lock()

    def _record_ephemeral(self, worker_id: str, port: int, gpu_uuids: list[str], *, pid: int = 0) -> None:
        with contextlib.suppress(Exception):
            self.recovery.record_ephemeral_worker(worker_id, pid=int(pid), port=int(port), gpu_uuids=list(gpu_uuids))

    def _clear_ephemeral(self, worker_id: str) -> None:
        with contextlib.suppress(Exception):
            self.recovery.clear_ephemeral_worker(worker_id)

    def cancel_run(self, run_id: str) -> bool:
        ev = self._cancel_events.get(run_id)
        if ev is not None:
            ev.set()
            return True
        return False

    async def _record_quality_shortcuts(self, trial_id: str, shortcuts: list[str]) -> None:
        async with self.db.transaction() as conn:
            await conn.execute(
                "UPDATE benchmark_trials SET quality_shortcuts_json = ? WHERE trial_id = ?",
                (json.dumps(list(shortcuts)), trial_id),
            )

    async def create_sweep_run(
        self,
        *,
        config: RunConfig,
        artifact: ModelArtifact,
        engine_version: str,
        mode: str = "target_ctx",
        profile_name: str = "quick",
        kv_quants: list[KvQuant] | None = None,
        power_limits_w: list[int] | None = None,
        adapter: EngineAdapter | None = None,
        hw: HardwareProfile | None = None,
        speed_floor_tps: float | None = None,
        expand_knobs: bool = True,
    ) -> str:
        """Freeze a benchmark sweep plan and create pending trial rows in SQLite for checkpoint/resume."""
        profile = load_bench_profile(profile_name, self.workspace)
        powers = power_limits_w if power_limits_w is not None else profile.power_limits_w
        eff_hw = hw or self.config_store.load_hardware()
        if expand_knobs:
            flag_variants = _expand_tuning_knob_variants(
                adapter, profile.name, hw=eff_hw, config=config
            )
            knob_kv_quants = _expand_tuning_knob_kv_quants(
                adapter, profile.name, hw=eff_hw, config=config
            )
        else:
            flag_variants, knob_kv_quants = [{}], None

        eff_kv_quants = kv_quants
        if eff_kv_quants is None:
            if knob_kv_quants and profile.name.strip().lower() != "quick":
                eff_kv_quants = knob_kv_quants
            else:
                eff_kv_quants = [config.runtime.kv_quant]

        if mode == "probe":
            trial_specs: list[dict[str, Any]] = []
        elif mode == "speed_floor":
            trial_specs = plan_mode_b_trials(
                context_tiers=profile.context_ladder,
                parallel=config.runtime.parallel,
                kv_quant=config.runtime.kv_quant,
            )
        else:
            trial_specs = plan_mode_a_trials(
                locked_n_ctx=config.runtime.n_ctx,
                parallel=config.runtime.parallel,
                kv_quants=eff_kv_quants,
                fill_ratios=profile.fill_ratios,
                flag_variants=flag_variants,
                power_limits_w=powers,
            )

        preflight_warnings: list[str] = []
        filtered_specs: list[dict[str, Any]] = []
        for spec in trial_specs:
            reason = _is_incompatible_flash_attn_kv(spec, config.engine_component)
            if reason is not None:
                if reason not in preflight_warnings:
                    preflight_warnings.append(reason)
                continue
            filtered_specs.append(spec)
        if filtered_specs:
            trial_specs = filtered_specs

        concurrencies = [max(1, int(c)) for c in (profile.concurrencies or [1])]
        expanded_specs: list[tuple[dict[str, Any], int]] = []
        for spec in trial_specs:
            for conc in concurrencies:
                expanded_specs.append((spec, conc))

        run_id = f"run-{uuid.uuid4().hex[:12]}"
        profile_cfg = dict(profile.__dict__)
        if speed_floor_tps is not None:
            profile_cfg["speed_floor_tps"] = float(speed_floor_tps)

        await self.bench_repo.create_run(
            run_id=run_id,
            mode=mode,
            profile_name=profile.name,
            config_id=config.config_id,
            artifact_sha256=artifact.content_sha256 or artifact.sha256 or artifact.artifact_id,
            config={
                "profile": profile_cfg,
                "config_id": config.config_id,
                "engine_component": config.engine_component,
                "engine_version": engine_version,
                "trial_count": len(expanded_specs),
                **({"preflight_warnings": preflight_warnings} if preflight_warnings else {}),
                **({"speed_floor_tps": float(speed_floor_tps)} if speed_floor_tps is not None else {}),
            },
            status="queued",
            os_platform=getattr(eff_hw, "os_name", None),
            nvidia_driver_version=getattr(eff_hw, "driver_version", None),
            cuda_version=getattr(eff_hw, "cuda_version", None),
            wddm_mode=(1 if any(getattr(g, "driver_model", None) == "wddm" for g in getattr(eff_hw, "gpus", [])) else (0 if getattr(eff_hw, "gpus", None) else None)),
            hardware_snapshot=eff_hw.model_dump(mode="json") if hasattr(eff_hw, "model_dump") else None,
        )

        for seq, (spec, conc) in enumerate(expanded_specs, start=1):
            trial_id = f"{run_id}-t{seq:03d}"
            await self.bench_repo.create_trial(
                trial_id=trial_id,
                run_id=run_id,
                seq=seq,
                engine_component=config.engine_component,
                engine_version=engine_version,
                offload_strategy=config.placement.offload_strategy,
                quality_shortcuts=list(config.runtime.quality_shortcuts),
                n_ctx=int(spec["n_ctx"]),
                parallel=int(spec["parallel"]),
                prompt_fill_tokens=int(spec["prompt_fill_tokens"]),
                kv_quant_k=str(spec["kv_quant_k"]),
                kv_quant_v=str(spec["kv_quant_v"]),
                concurrency=conc,
                power_cap_w=spec.get("power_cap_w"),
                flags=spec.get("flags", {}),
                status="pending",
                power_caps=spec.get("power_caps") or ({config.placement.gpus[0].pci_bus_id: int(spec["power_cap_w"])} if spec.get("power_cap_w") and config.placement.gpus else None),
                engine_variant=getattr(getattr(adapter, "manifest", None), "variant", None) if adapter else None,
                load_mode=spec.get("load_mode"),
                speculative=spec.get("speculative"),
                template_sha256=spec.get("template_sha256"),
                loras=spec.get("loras"),
            )
        return run_id

    async def execute_run(
        self,
        *,
        run_id: str,
        config: RunConfig,
        artifact: ModelArtifact,
        adapter: EngineAdapter,
        binary_path: Path,
        hw: HardwareProfile,
        template_path: Path | None = None,
        lora_paths: dict[int, Path] | None = None,
        prefer_systemd: bool = False,
        pause_router: bool = True,
        log_path: Path | None = None,
    ) -> dict[str, Any]:
        """Run (or resume) all pending trials of `run_id` inside pause-isolated ephemeral workers."""
        run = await self.bench_repo.get_run(run_id)
        if run is None:
            raise KeyError(f"Benchmark run {run_id!r} not found")

        run_cfg = json.loads(run["config_json"])
        profile_data = run_cfg.get("profile", {})
        passes = max(1, int(profile_data.get("passes", 1)))
        warmup_tokens = max(0, int(profile_data.get("warmup_tokens", 0)))
        gen_tokens = max(8, int(profile_data.get("gen_tokens", 64)))
        measure_prefix = bool(profile_data.get("measure_prefix_restore", False))
        do_sanity = bool(profile_data.get("run_sanity_gate", True))
        raw_speed_floor = run_cfg.get("speed_floor_tps", profile_data.get("speed_floor_tps"))
        speed_floor_tps: float | None = float(raw_speed_floor) if raw_speed_floor is not None else None

        cancel_ev = asyncio.Event()
        self._cancel_events[run_id] = cancel_ev
        baseline_power_w: dict[str, int] = {}
        paused_globally = False
        paused_target_config = False
        internal_lease_id: str | None = None

        async with self._exclusive_lock:
            await self.bench_repo.update_run_status(run_id, "running")
            try:
                # 1. Acquire internal LeaseManager lease when wired; otherwise fall back to router pause
                if self.lease_manager is not None:
                    lease = await self.lease_manager.acquire(
                        mode="router_exclusive",
                        owner="chassis:bench",
                        target_config_id=config.config_id,
                        ttl_seconds=3600,
                        restrict_router_auth=False,
                    )
                    if isinstance(lease, dict) and lease.get("lease_id"):
                        internal_lease_id = str(lease["lease_id"])
                    if pause_router and self.router_client is not None:
                        self.recovery.record_paused_configs([config.config_id])
                        with contextlib.suppress(Exception):
                            await self.router_client.pause_config(config.config_id)
                            paused_target_config = True
                        with contextlib.suppress(Exception):
                            await self.router_client.unload_config(config.config_id)
                elif pause_router and self.router_client is not None:
                    self.recovery.record_paused_configs(["*"])
                    with contextlib.suppress(Exception):
                        await self.router_client.pause_all()
                        paused_globally = True
                    with contextlib.suppress(Exception):
                        await self.router_client.unload_all()

                if run.get("mode") == "probe":
                    target_uuids = {g.gpu_uuid for g in config.placement.gpus}
                    engine_ver = str(run_cfg.get("engine_version", "local"))
                    step_seq = 0

                    async def _evaluate_probe_step(n_ctx: int) -> ProbeStepMeasurement:
                        nonlocal step_seq
                        step_seq += 1
                        trial_id = f"{run_id}-p{step_seq:03d}"
                        fill_tokens = max(256, int(n_ctx * 0.85))
                        await self.bench_repo.create_trial(
                            trial_id=trial_id,
                            run_id=run_id,
                            seq=step_seq,
                            engine_component=config.engine_component,
                            engine_version=engine_ver,
                            offload_strategy=config.placement.offload_strategy,
                            quality_shortcuts=list(config.runtime.quality_shortcuts),
                            n_ctx=n_ctx,
                            parallel=config.runtime.parallel,
                            prompt_fill_tokens=fill_tokens,
                            kv_quant_k=config.runtime.kv_quant.k,
                            kv_quant_v=config.runtime.kv_quant.v,
                            concurrency=1,
                            status="running",
                        )
                        trial_config = config.model_copy(deep=True)
                        trial_config.runtime.n_ctx = n_ctx
                        active_shortcuts = list(adapter.active_quality_shortcuts(trial_config))
                        await self._record_quality_shortcuts(trial_id, active_shortcuts)
                        port = _free_loopback_port()
                        worker_stop = asyncio.Event()
                        pid_box: list[int] = []

                        ephemeral_id = f"{run_id}-{trial_id}"
                        gpu_uuids = [g.gpu_uuid for g in config.placement.gpus]

                        def _capture_probe_pid(
                            handle: Any,
                            box: list[int] = pid_box,
                            wid: str = ephemeral_id,
                            p: int = port,
                            uuids: list[str] = gpu_uuids,
                        ) -> None:
                            box.append(handle.pid)
                            self._record_ephemeral(wid, p, uuids, pid=handle.pid)

                        self._record_ephemeral(ephemeral_id, port, gpu_uuids)
                        if self.nvml_backend is None:
                            probe_spec = WorkerSpecFile(
                                config=trial_config,
                                artifact=artifact,
                                binary_path=str(binary_path),
                                template_path=str(template_path) if template_path else None,
                                lora_paths={str(k): str(v) for k, v in (lora_paths or {}).items()},
                                prefer_systemd=prefer_systemd,
                            )

                            async def _run_subproc_probe(
                                spec_obj: WorkerSpecFile = probe_spec,
                                p: int = port,
                                stop_ev: asyncio.Event = worker_stop,
                                box: list[int] = pid_box,
                                wid: str = ephemeral_id,
                                uuids: list[str] = gpu_uuids,
                            ) -> None:
                                async with spawn_ephemeral_worker(
                                    spec_obj,
                                    port=p,
                                    chassis_home=self.workspace.root,
                                    log_path=log_path,
                                ) as proc:
                                    if proc.pid:
                                        box.append(proc.pid)
                                        self._record_ephemeral(wid, p, uuids, pid=proc.pid)
                                    stop_wait = asyncio.create_task(stop_ev.wait())
                                    proc_wait = asyncio.create_task(proc.wait())
                                    try:
                                        await asyncio.wait(
                                            {stop_wait, proc_wait},
                                            return_when=asyncio.FIRST_COMPLETED,
                                        )
                                    finally:
                                        stop_wait.cancel()
                                        proc_wait.cancel()

                            worker_task = asyncio.create_task(_run_subproc_probe())
                        else:
                            worker_task = asyncio.create_task(
                                run_supervised_worker(
                                    workspace=self.workspace,
                                    config=trial_config,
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
                                    on_started=_capture_probe_pid,
                                )
                            )
                        sampler: _ActiveTrialSampler | None = None
                        try:
                            startup_timeout = float(getattr(adapter, "startup_timeout_s", 30.0))
                            await _wait_for_worker_ready(port, adapter.check_endpoint, timeout_s=startup_timeout)
                            worker_pid = pid_box[0] if pid_box else None
                            startup_rss = await asyncio.to_thread(_measure_process_rss_mib, worker_pid)
                            gpu_start = await asyncio.to_thread(
                                lambda: _snapshot_gpu_metrics(
                                    self.nvml_backend,
                                    hw,
                                    target_uuids,
                                    worker_pids=_collect_pid_tree(worker_pid),
                                )
                            )
                            sampler = _ActiveTrialSampler(
                                nvml=self.nvml_backend,
                                hw=hw,
                                target_uuids=target_uuids,
                                worker_pid=worker_pid,
                                interval_s=0.15,
                                initial_gpu=gpu_start,
                                initial_rss_mib=startup_rss,
                            )
                            sampler.start()
                            request_model = adapter.upstream_model_name(trial_config, artifact) or trial_config.config_id
                            probe_concurrency = (
                                max(1, int(trial_config.runtime.parallel))
                                if bool(getattr(adapter, "dynamic_kv_allocation", False))
                                else 1
                            )
                            if probe_concurrency > 1:
                                async def _one_probe_req(req_idx: int) -> Any:
                                    p_text, _ = make_cold_prompt(
                                        fill_tokens,
                                        seed=42 + step_seq * 100 + req_idx,
                                        max_n_ctx=n_ctx,
                                        gen_tokens=min(gen_tokens, 64),
                                    )
                                    return await measure_sse_completion(
                                        base_url=f"http://127.0.0.1:{port}",
                                        model=request_model,
                                        prompt=p_text,
                                        max_tokens=min(gen_tokens, 64),
                                        estimated_prompt_tokens=fill_tokens,
                                        adapter=adapter,
                                    )

                                results = await asyncio.gather(*(_one_probe_req(i) for i in range(probe_concurrency)))
                                res = results[0]
                            else:
                                prompt_text, _ = make_cold_prompt(
                                    fill_tokens,
                                    seed=42 + step_seq,
                                    max_n_ctx=n_ctx,
                                    gen_tokens=min(gen_tokens, 64),
                                )
                                res = await measure_sse_completion(
                                    base_url=f"http://127.0.0.1:{port}",
                                    model=request_model,
                                    prompt=prompt_text,
                                    max_tokens=min(gen_tokens, 64),
                                    estimated_prompt_tokens=fill_tokens,
                                    adapter=adapter,
                                )
                            await sampler.sample_once()
                            await sampler.stop()
                            post_rss = max(startup_rss, sampler.peak_rss_mib)
                            peak_gpu = sampler.peak_gpu
                            pool_peaks = _map_gpu_peaks_to_pools(peak_gpu, trial_config, hw)
                            total_power_w = sampler.total_active_power_w()
                            toks_per_watt = (
                                round(res.client_decode_tps / total_power_w, 4)
                                if total_power_w > 0
                                else None
                            )
                            await self.bench_repo.update_trial(
                                trial_id,
                                status="passed",
                                client_ttft_ms=round(res.client_ttft_ms, 3),
                                client_effective_prefill_tps=round(res.client_effective_prefill_tps, 3),
                                client_decode_tps=round(res.client_decode_tps, 3),
                                client_wall_tps=round(res.client_wall_tps, 3),
                                host_startup_rss_mib=startup_rss,
                                host_peak_rss_mib=post_rss,
                                host_peak_rss_delta_mib=max(0, post_rss - startup_rss),
                                toks_per_watt=toks_per_watt,
                                finished_at=utc_now_iso(),
                            )
                            await self.bench_repo.upsert_trial_gpu_metrics(
                                trial_id, sampler.gpu_metric_rows()
                            )
                            return ProbeStepMeasurement(
                                n_ctx=n_ctx,
                                succeeded=True,
                                decode_tps=res.client_decode_tps,
                                prefill_tps=res.client_effective_prefill_tps,
                                peak_vram_by_pool=pool_peaks,
                                startup_host_rss_mib=startup_rss,
                                post_prefill_host_rss_mib=post_rss,
                            )
                        except asyncio.CancelledError:
                            await self.bench_repo.update_trial(
                                trial_id,
                                status="cancelled",
                                error_reason="Probe cancelled",
                                finished_at=utc_now_iso(),
                            )
                            raise
                        except Exception as exc:
                            await self.bench_repo.update_trial(
                                trial_id,
                                status="failed",
                                error_reason=str(exc),
                                finished_at=utc_now_iso(),
                            )
                            return ProbeStepMeasurement(
                                n_ctx=n_ctx,
                                succeeded=False,
                                error_reason=str(exc),
                            )
                        finally:
                            if sampler is not None:
                                await sampler.stop()
                            worker_stop.set()
                            with contextlib.suppress(Exception):
                                await asyncio.wait_for(worker_task, timeout=20.0)
                            self._clear_ephemeral(f"{run_id}-{trial_id}")

                    exclusive_gpu_pool = bool(
                        getattr(getattr(getattr(adapter, "manifest", None), "serving", None), "exclusive_gpu_pool_default", False)
                    )
                    probe_res = await run_max_context_probe(
                        config=config,
                        artifact=artifact,
                        hw=hw,
                        evaluator=_evaluate_probe_step,
                        config_store=self.config_store,
                        registry=self.registry,
                        exclusive_gpu_pool=exclusive_gpu_pool,
                        dynamic_kv_allocation=getattr(adapter, 'dynamic_kv_allocation', False),
                    )
                    summary = {
                        "mode": "probe",
                        "analytical_seed_n_ctx": probe_res.analytical_seed_n_ctx,
                        "best_n_ctx": probe_res.best_n_ctx,
                        "stop_reason": probe_res.stop_reason,
                        "observed_peak_mib": probe_res.observed_peak_mib,
                        "calibrated_capacities_mib": probe_res.calibrated_capacities_mib,
                        "tight_headroom_warning": probe_res.tight_headroom_warning,
                        "completed_trials": sum(1 for s in probe_res.steps if s.succeeded),
                        "failed_trials": sum(1 for s in probe_res.steps if not s.succeeded),
                        "total_trials": len(probe_res.steps),
                    }
                    final_status = "completed" if summary["completed_trials"] > 0 else "failed"
                    await self.bench_repo.update_run_status(run_id, final_status, summary=summary)
                    return {"run_id": run_id, "status": final_status, **summary}

                trials = await self.bench_repo.list_trials(run_id)
                target_uuids = {g.gpu_uuid for g in config.placement.gpus}
                completed_count = 0
                failed_count = 0
                sanity_passed_count = 0
                sanity_failed_count = 0
                run_peak_by_pool: dict[str, int] = {}
                prev_power_cap_w: int | None = None
                is_mode_b = run.get("mode") == "speed_floor"
                best_mode_b_n_ctx: int | None = None
                best_mode_b_decode_tps: float = 0.0
                mode_b_stopped_early = False

                for trial_idx, trial in enumerate(trials):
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

                    # Apply optional power cap for this trial, or reset to baseline when transitioning
                    # from a capped trial back to an uncapped trial.
                    power_cap_w = trial["power_cap_w"]
                    if (
                        power_cap_w is not None
                        and self.power_controller is not None
                        and self.power_controller.enabled
                    ):
                        live_snap = await asyncio.to_thread(
                            _snapshot_gpu_metrics,
                            self.nvml_backend,
                            hw,
                            target_uuids,
                        )
                        for binding in config.placement.gpus:
                            gpu_info = hw.gpu_by_uuid(binding.gpu_uuid)
                            if gpu_info and gpu_info.pci_bus_id not in baseline_power_w:
                                live_lim = (live_snap.get(binding.gpu_uuid) or {}).get("power_limit_w")
                                base_w = (
                                    int(round(float(live_lim)))
                                    if live_lim is not None
                                    else (int(gpu_info.power_default_w) if gpu_info.power_default_w else None)
                                )
                                if base_w is not None:
                                    baseline_power_w[gpu_info.pci_bus_id] = base_w
                                    self.recovery.record_power_baseline(gpu_info.pci_bus_id, base_w)
                            await self.power_controller.set_power_limit(
                                hw, binding.pci_bus_id, int(power_cap_w), record_recovery=True
                            )
                    elif (
                        power_cap_w is None
                        and prev_power_cap_w is not None
                        and baseline_power_w
                        and self.power_controller is not None
                        and self.power_controller.enabled
                    ):
                        for pci, watts in baseline_power_w.items():
                            with contextlib.suppress(Exception):
                                await self.power_controller.set_power_limit(hw, pci, watts)
                    prev_power_cap_w = int(power_cap_w) if power_cap_w is not None else None

                    # Build ephemeral trial config config
                    trial_config = config.model_copy(deep=True)
                    trial_config.runtime.n_ctx = int(trial["n_ctx"])
                    trial_config.runtime.parallel = int(trial["parallel"])
                    trial_config.runtime.kv_quant = KvQuant(
                        k=str(trial["kv_quant_k"]), v=str(trial["kv_quant_v"])
                    )
                    _apply_trial_flags(trial_config, trial.get("flags") or trial.get("flags_json"))
                    active_shortcuts = list(adapter.active_quality_shortcuts(trial_config))
                    await self._record_quality_shortcuts(trial_id, active_shortcuts)
                    port = _free_loopback_port()
                    worker_stop = asyncio.Event()
                    pid_box: list[int] = []

                    ephemeral_id = f"{run_id}-{trial_id}"
                    gpu_uuids = [g.gpu_uuid for g in config.placement.gpus]

                    def _capture_pid(
                        handle: Any,
                        box: list[int] = pid_box,
                        wid: str = ephemeral_id,
                        p: int = port,
                        uuids: list[str] = gpu_uuids,
                    ) -> None:
                        box.append(handle.pid)
                        self._record_ephemeral(wid, p, uuids, pid=handle.pid)

                    self._record_ephemeral(ephemeral_id, port, gpu_uuids)
                    if self.nvml_backend is None:
                        trial_spec = WorkerSpecFile(
                            config=trial_config,
                            artifact=artifact,
                            binary_path=str(binary_path),
                            template_path=str(template_path) if template_path else None,
                            lora_paths={str(k): str(v) for k, v in (lora_paths or {}).items()},
                            prefer_systemd=prefer_systemd,
                        )

                        async def _run_subproc_trial(
                            spec_obj: WorkerSpecFile = trial_spec,
                            p: int = port,
                            stop_ev: asyncio.Event = worker_stop,
                            box: list[int] = pid_box,
                            wid: str = ephemeral_id,
                            uuids: list[str] = gpu_uuids,
                        ) -> None:
                            async with spawn_ephemeral_worker(
                                spec_obj,
                                port=p,
                                chassis_home=self.workspace.root,
                                log_path=log_path,
                            ) as proc:
                                if proc.pid:
                                    box.append(proc.pid)
                                    self._record_ephemeral(wid, p, uuids, pid=proc.pid)
                                stop_wait = asyncio.create_task(stop_ev.wait())
                                proc_wait = asyncio.create_task(proc.wait())
                                try:
                                    await asyncio.wait(
                                        {stop_wait, proc_wait},
                                        return_when=asyncio.FIRST_COMPLETED,
                                    )
                                finally:
                                    stop_wait.cancel()
                                    proc_wait.cancel()

                        worker_task = asyncio.create_task(_run_subproc_trial())
                    else:
                        worker_task = asyncio.create_task(
                            run_supervised_worker(
                                workspace=self.workspace,
                                config=trial_config,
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

                    sampler: _ActiveTrialSampler | None = None
                    try:
                        startup_timeout = float(getattr(adapter, "startup_timeout_s", 30.0))
                        await _wait_for_worker_ready(port, adapter.check_endpoint, timeout_s=startup_timeout)
                        worker_pid = pid_box[0] if pid_box else None
                        startup_rss = await asyncio.to_thread(_measure_process_rss_mib, worker_pid)
                        gpu_start = await asyncio.to_thread(
                            lambda wp=worker_pid: _snapshot_gpu_metrics(
                                self.nvml_backend,
                                hw,
                                target_uuids,
                                worker_pids=_collect_pid_tree(wp),
                            )
                        )
                        sampler = _ActiveTrialSampler(
                            nvml=self.nvml_backend,
                            hw=hw,
                            target_uuids=target_uuids,
                            worker_pid=worker_pid,
                            interval_s=0.15,
                            initial_gpu=gpu_start,
                            initial_rss_mib=startup_rss,
                        )
                        sampler.start()

                        ttfts: list[float] = []
                        prefills: list[float] = []
                        decodes: list[float] = []
                        walls: list[float] = []
                        eng_prefill: float | None = None
                        eng_decode: float | None = None
                        eng_prompt_ms: float | None = None
                        last_output = ""

                        base_url = f"http://127.0.0.1:{port}"
                        fill_tokens = int(trial["prompt_fill_tokens"])
                        trial_concurrency = max(1, int(trial.get("concurrency") or 1))
                        request_model = adapter.upstream_model_name(trial_config, artifact) or trial_config.config_id

                        # Optional warmup pass before timed passes
                        if warmup_tokens > 0:
                            warmup_prompt, _ = make_cold_prompt(
                                min(max(32, fill_tokens), 256),
                                seed=0,
                                max_n_ctx=trial_config.runtime.n_ctx,
                                gen_tokens=warmup_tokens,
                            )
                            await measure_sse_completion(
                                base_url=base_url,
                                model=request_model,
                                prompt=warmup_prompt,
                                max_tokens=warmup_tokens,
                                estimated_prompt_tokens=min(max(32, fill_tokens), 256),
                                adapter=adapter,
                            )

                        # Cold Prefill passes (cache-busted with unique random nonce each pass)
                        for p_idx in range(passes):
                            if trial_concurrency > 1:
                                async def _one_req(
                                    r_idx: int,
                                    _p_idx: int = p_idx,
                                    _fill_tokens: int = fill_tokens,
                                    _n_ctx: int = trial_config.runtime.n_ctx,
                                    _base_url: str = base_url,
                                    _model: str = request_model,
                                ) -> Any:
                                    p_text, _n = make_cold_prompt(
                                        _fill_tokens,
                                        seed=42 + (_p_idx * 100) + r_idx,
                                        max_n_ctx=_n_ctx,
                                        gen_tokens=gen_tokens,
                                    )
                                    return await measure_sse_completion(
                                        base_url=_base_url,
                                        model=_model,
                                        prompt=p_text,
                                        max_tokens=gen_tokens,
                                        estimated_prompt_tokens=_fill_tokens,
                                        adapter=adapter,
                                    )

                                results = await asyncio.gather(
                                    *(_one_req(r_idx) for r_idx in range(trial_concurrency))
                                )
                                for res in results:
                                    ttfts.append(res.client_ttft_ms)
                                    prefills.append(res.client_effective_prefill_tps)
                                    decodes.append(res.client_decode_tps)
                                    walls.append(res.client_wall_tps)
                                    last_output = res.output_text
                                    if res.engine_timings:
                                        eng_prefill = res.engine_timings.prefill_tps
                                        eng_decode = res.engine_timings.decode_tps
                                        eng_prompt_ms = res.engine_timings.prompt_eval_ms
                            else:
                                prompt_text, _nonce = make_cold_prompt(
                                    fill_tokens,
                                    seed=42 + p_idx,
                                    max_n_ctx=trial_config.runtime.n_ctx,
                                    gen_tokens=gen_tokens,
                                )
                                res = await measure_sse_completion(
                                    base_url=base_url,
                                    model=request_model,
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

                        # Optional separate Prefix-Cache Restore phase
                        prefix_restore_ttft: float | None = None
                        if measure_prefix:
                            shared_prompt = build_corpus_prompt(
                                fill_tokens,
                                seed=777,
                                nonce="fixed-prefix",
                                max_n_ctx=trial_config.runtime.n_ctx,
                                gen_tokens=16,
                            )
                            await measure_sse_completion(
                                base_url=base_url,
                                model=request_model,
                                prompt=shared_prompt,
                                max_tokens=16,
                                estimated_prompt_tokens=fill_tokens,
                                adapter=adapter,
                            )
                            restore_res = await measure_sse_completion(
                                base_url=base_url,
                                model=request_model,
                                prompt=shared_prompt,
                                max_tokens=16,
                                estimated_prompt_tokens=fill_tokens,
                                adapter=adapter,
                            )
                            prefix_restore_ttft = restore_res.client_ttft_ms

                        # Stop active sampler before sanity gate so active power averages aren't diluted
                        await sampler.sample_once()
                        await sampler.stop()
                        peak_rss = max(startup_rss, sampler.peak_rss_mib)
                        peak_gpu = sampler.peak_gpu

                        # 1-second output-sanity gate
                        sanity_passed: int | None = None
                        sanity_details: str | None = None
                        if do_sanity:
                            sanity = await run_sanity_gate(
                                base_url=base_url,
                                model=request_model,
                                sample_output=last_output,
                                config=trial_config,
                            )
                            sanity_passed = 1 if sanity.passed else 0
                            sanity_details = json.dumps(sanity.details)
                            if sanity.passed:
                                sanity_passed_count += 1
                            else:
                                sanity_failed_count += 1

                        speculative_meta: dict[str, Any] | None = None
                        if trial_config.runtime.enable_drafter:
                            ov = trial_config.runtime.engine_config_overrides
                            speculative_meta = {
                                "drafter": Path(trial_config.runtime.drafter_path).name
                                if trial_config.runtime.drafter_path
                                else (Path(artifact.drafter_path).name if artifact.drafter_path else None),
                                "spec_type": ov.get("spec_type"),
                                "spec_tree": ov.get("spec_tree"),
                                "spec_draft_n_max": ov.get("spec_draft_n_max"),
                            }

                        med_decode = round(statistics.median(decodes), 3)
                        total_power_w = sampler.total_active_power_w()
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
                            speculative_json=json.dumps(speculative_meta) if speculative_meta else None,
                            finished_at=utc_now_iso(),
                        )
                        await self.bench_repo.upsert_trial_gpu_metrics(
                            trial_id, sampler.gpu_metric_rows()
                        )
                        trial_pool_peaks = _map_gpu_peaks_to_pools(
                            peak_gpu, trial_config, hw, peak_rss_mib=peak_rss
                        )
                        for pool_name, peak_val in trial_pool_peaks.items():
                            run_peak_by_pool[pool_name] = max(run_peak_by_pool.get(pool_name, 0), peak_val)
                        completed_count += 1

                        # Mode B (speed_floor): track sweet spot & stop expanding once decode drops below floor
                        if is_mode_b and speed_floor_tps is not None:
                            if med_decode >= speed_floor_tps:
                                best_mode_b_n_ctx = int(trial["n_ctx"])
                                best_mode_b_decode_tps = med_decode
                            else:
                                mode_b_stopped_early = True
                                for rem_trial in trials[trial_idx + 1 :]:
                                    if rem_trial["status"] not in ("passed", "failed", "oom", "skipped"):
                                        await self.bench_repo.update_trial(
                                            rem_trial["trial_id"],
                                            status="skipped",
                                            error_reason=(
                                                f"Below speed floor ({med_decode:.2f} < "
                                                f"{speed_floor_tps:.2f} tok/s)"
                                            ),
                                            finished_at=utc_now_iso(),
                                        )
                                break
                    except Exception as exc:
                        failed_count += 1
                        await self.bench_repo.update_trial(
                            trial_id,
                            status="failed",
                            error_reason=str(exc),
                            finished_at=utc_now_iso(),
                        )
                    finally:
                        if sampler is not None:
                            await sampler.stop()
                        worker_stop.set()
                        with contextlib.suppress(Exception):
                            await asyncio.wait_for(worker_task, timeout=20.0)
                        self._clear_ephemeral(f"{run_id}-{trial_id}")

                final_status = "completed" if completed_count > 0 or failed_count == 0 else "failed"
                calibrated_caps: dict[str, int] = {}
                if (
                    completed_count > 0
                    and run_peak_by_pool
                    and (
                        run.get("mode") in {"calibrate", "recalibrate", "calibration"}
                        or config.status in {"uncalibrated", "needs_recalibration"}
                        or not config.placement.observed_peak_mib
                    )
                ):
                    exclusive_gpu_pool = bool(
                        getattr(getattr(getattr(adapter, "manifest", None), "serving", None), "exclusive_gpu_pool_default", False)
                    )
                    calibrated_caps, _tight = write_calibrated_capacities_to_config(
                        config=config,
                        observed_peak_mib=run_peak_by_pool,
                        hw=hw,
                        config_store=self.config_store,
                        exclusive_gpu_pool=exclusive_gpu_pool,
                    )
                preflight_warnings = list(run_cfg.get("preflight_warnings") or [])
                if sanity_failed_count > 0:
                    preflight_warnings.append(
                        f"Output sanity gate failed on {sanity_failed_count}/{sanity_passed_count + sanity_failed_count} trial(s); inspect with `chassis bench show {run_id}`"
                    )
                summary = {
                    "completed_trials": completed_count,
                    "failed_trials": failed_count,
                    "total_trials": len(trials),
                    "sanity_passed_trials": sanity_passed_count,
                    "sanity_failed_trials": sanity_failed_count,
                    **({"warnings": preflight_warnings} if preflight_warnings else {}),
                    **({"log_path": str(log_path)} if log_path is not None else {}),
                    **({"calibrated_capacities_mib": calibrated_caps} if calibrated_caps else {}),
                    **(
                        {
                            "sweet_spot_n_ctx": best_mode_b_n_ctx,
                            "sweet_spot_decode_tps": best_mode_b_decode_tps,
                            "speed_floor_tps": speed_floor_tps,
                            "stopped_early": mode_b_stopped_early,
                        }
                        if is_mode_b
                        else {}
                    ),
                }
                await self.bench_repo.update_run_status(run_id, final_status, summary=summary)
                return {"run_id": run_id, "status": final_status, **summary}
            finally:
                # Always restore baseline GPU power limits (scoped to PCI IDs this run mutated)
                if baseline_power_w and self.power_controller is not None and self.power_controller.enabled:
                    for pci, watts in baseline_power_w.items():
                        with contextlib.suppress(Exception):
                            await self.power_controller.set_power_limit(hw, pci, watts)
                            self.recovery.clear_power_baseline(pci)
                # Always release internal lease or resume paused router configs and clear journal (scoped)
                if internal_lease_id is not None and self.lease_manager is not None:
                    with contextlib.suppress(Exception):
                        await self.lease_manager.release(internal_lease_id, reason="bench_complete")
                if paused_target_config and self.router_client is not None:
                    with contextlib.suppress(Exception):
                        await self.router_client.resume_config(config.config_id)
                    self.recovery.clear_paused_configs([config.config_id])
                if paused_globally and self.router_client is not None:
                    with contextlib.suppress(Exception):
                        await self.router_client.resume_all()
                    self.recovery.clear_paused_configs(["*"])
                self._cancel_events.pop(run_id, None)
