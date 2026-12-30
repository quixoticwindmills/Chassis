"""Per-GPU & host engine x artifact x hardware compatibility matcher."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from chassis.core.models import GpuInfo, HardwareProfile, ModelArtifact
from chassis.engines.manifest import EngineManifest, FormatAcceptSpec, parse_version_tuple


@dataclass
class PoolCompatibility:
    pool: str
    gpu_name: str
    sm_arch: str
    status: Literal["optimal", "compatible", "missing_prereqs", "incompatible"]
    reasons: list[str] = field(default_factory=list)


@dataclass
class CompatibilityResult:
    engine_id: str
    status: Literal["optimal", "compatible", "missing_prereqs", "incompatible"]
    rank_score: int
    reasons: list[str] = field(default_factory=list)
    prereq_warnings: list[str] = field(default_factory=list)
    per_pool: dict[str, PoolCompatibility] = field(default_factory=dict)
    recommended_flags: list[str] = field(default_factory=list)


def check_runtime_prereqs(manifest: EngineManifest, hw: HardwareProfile) -> list[str]:
    """Return actionable warning strings for unmet runtime prerequisites (CUDA/cuBLAS/SIMD)."""
    warnings: list[str] = []
    prereqs = manifest.runtime_prereqs
    if prereqs.cuda_min is not None:
        detected_cuda = parse_version_tuple(hw.cuda_version) if hw.cuda_version else None
        if detected_cuda is None or detected_cuda < prereqs.cuda_min:
            req_str = f"{prereqs.cuda_min[0]}.{prereqs.cuda_min[1]}"
            warnings.append(f"Requires CUDA {req_str}+ (detected CUDA {hw.cuda_version or 'none'})")

    readiness = hw.runtime_readiness
    for lib in prereqs.required_libs:
        if lib == "cublas_13" and readiness is not None and readiness.cublas_13_available is False:
            warnings.append("Requires CUDA 13 cuBLAS runtime (libcublas.so.13 / cublas64_13.dll not found)")
        elif lib == "cublas_12" and readiness is not None and readiness.cublas_12_available is False:
            warnings.append("Requires CUDA 12 cuBLAS runtime (libcublas.so.12 not found)")

    if prereqs.required_cpu_simd and hw.cpu is not None and hw.cpu.arch in {"x86_64", "amd64"} and hw.cpu.simd_flags:
        for simd in prereqs.required_cpu_simd:
            if simd.lower() not in {f.lower() for f in hw.cpu.simd_flags}:
                warnings.append(f"Requires x86_64 CPU with {simd.upper()} support")

    return warnings


def _extract_artifact_quants(artifact: ModelArtifact) -> set[str]:
    """Collect canonical quant identifiers from artifact.quant_scheme, quant, and GGUF ggml_types."""
    found: set[str] = set()
    for val in (getattr(artifact, "quant_scheme", None), artifact.quant):
        if val:
            found.add(str(val).strip().upper())
    quant_meta = getattr(artifact, "quant_meta", None) or {}
    for t in quant_meta.get("ggml_types", []):
        if t:
            found.add(str(t).strip().upper())
    return found


def _evaluate_gpu_for_manifest(
    manifest: EngineManifest,
    accept_spec: FormatAcceptSpec | None,
    artifact_quants: set[str],
    gpu: GpuInfo,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    sm = (gpu.sm_major, gpu.sm_minor)
    hw_pred = manifest.hardware

    if hw_pred.sm_in is not None and sm not in hw_pred.sm_in:
        allowed = ", ".join(f"sm_{m}{n}" for m, n in hw_pred.sm_in)
        reasons.append(f"{manifest.id} requires {allowed} ({gpu.pool} is {gpu.sm_arch})")

    if hw_pred.sm_min is not None and sm < hw_pred.sm_min:
        req = f"{hw_pred.sm_min[0]}.{hw_pred.sm_min[1]}"
        reasons.append(f"{manifest.id} requires sm >= {req} ({gpu.pool} is {gpu.sm_arch})")

    if accept_spec is not None and accept_spec.min_sm_by_quant and artifact_quants:
        for q_name, req_sm in accept_spec.min_sm_by_quant.items():
            if q_name.upper() in artifact_quants and sm < req_sm:
                req = f"{req_sm[0]}.{req_sm[1]}"
                reasons.append(f"{q_name} on {manifest.id} requires sm >= {req} ({gpu.pool} is {gpu.sm_arch})")

    return (len(reasons) == 0), reasons


def evaluate_compatibility(
    engine: EngineManifest,
    artifact: ModelArtifact,
    hw: HardwareProfile,
    target_gpus: list[GpuInfo] | None = None,
) -> CompatibilityResult:
    """Evaluate per-GPU and host compatibility for (engine, artifact, hardware)."""
    host_reasons: list[str] = []
    prereq_warnings = check_runtime_prereqs(engine, hw)
    per_pool: dict[str, PoolCompatibility] = {}

    # 1. OS check
    host_os = hw.os_name.strip().lower()
    allowed_os = {o.strip().lower() for o in engine.hardware.os}
    if allowed_os and host_os not in allowed_os:
        host_reasons.append(f"{engine.id} only supports OS {sorted(allowed_os)} (host is {hw.os_name})")

    # 2. Format check
    accept_spec = next((a for a in engine.accepts if a.format.lower() == artifact.format.lower()), None)
    if accept_spec is None:
        supported = [a.format for a in engine.accepts]
        host_reasons.append(f"{engine.id} does not accept format {artifact.format!r} (supports {supported})")

    # 3. Quant scheme allow / deny check
    artifact_quants = _extract_artifact_quants(artifact)
    if accept_spec is not None and artifact_quants:
        denied = {q.upper() for q in accept_spec.quants_deny}
        blocked = sorted(artifact_quants & denied)
        if blocked:
            host_reasons.append(f"{engine.id} does not support quant tensor type(s): {', '.join(blocked)}")
        if accept_spec.quants_allow is not None:
            allowed = {q.upper() for q in accept_spec.quants_allow}
            primary = (getattr(artifact, "quant_scheme", None) or artifact.quant or "").strip().upper()
            if primary and primary not in allowed and not (artifact_quants & allowed):
                host_reasons.append(f"{engine.id} does not allow quant {primary!r} for {artifact.format}")

    # 4. Per-GPU evaluation (each GPU evaluated independently against host_reasons + its own gpu_reasons)
    gpus = hw.gpus if target_gpus is None else target_gpus
    compatible_pools = 0
    if not gpus:
        if not engine.hardware.allow_cpu_only:
            host_reasons.append(f"{engine.id} requires a compatible GPU (CPU-only not supported)")
    else:
        for gpu in gpus:
            ok, gpu_reasons = _evaluate_gpu_for_manifest(engine, accept_spec, artifact_quants, gpu)
            if ok and not host_reasons:
                pool_status: Literal["optimal", "compatible", "missing_prereqs", "incompatible"] = (
                    "missing_prereqs"
                    if prereq_warnings
                    else ("optimal" if engine.hardware.sm_in else "compatible")
                )
                compatible_pools += 1
            else:
                pool_status = "incompatible"
            per_pool[gpu.pool] = PoolCompatibility(
                pool=gpu.pool,
                gpu_name=gpu.name,
                sm_arch=gpu.sm_arch,
                status=pool_status,
                reasons=[*host_reasons, *gpu_reasons],
            )

    # 5. Aggregate overall status & rank_score
    reasons = list(host_reasons)
    if gpus and compatible_pools == 0 and not reasons:
        for p in per_pool.values():
            reasons.extend(p.reasons)
    if reasons or (gpus and compatible_pools == 0):
        overall: Literal["optimal", "compatible", "missing_prereqs", "incompatible"] = "incompatible"
    elif prereq_warnings:
        overall = "missing_prereqs"
    elif engine.hardware.sm_in:
        overall = "optimal"
    else:
        overall = "compatible"

    rank_score = engine.priority
    if overall == "optimal":
        rank_score += 30
    elif overall == "compatible":
        rank_score += 10
    elif overall == "missing_prereqs":
        rank_score -= 10
    else:
        rank_score -= 100
    if accept_spec is not None and len(engine.accepts) == 1:
        rank_score += 5

    return CompatibilityResult(
        engine_id=engine.id,
        status=overall,
        rank_score=rank_score,
        reasons=list(dict.fromkeys(reasons)),
        prereq_warnings=prereq_warnings,
        per_pool=per_pool,
        recommended_flags=[],
    )
