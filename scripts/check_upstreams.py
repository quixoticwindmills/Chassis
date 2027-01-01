#!/usr/bin/env python3
"""Maintainer audit tool for checking built-in Chassis manifests against live GitHub releases.

Usage:
    .venv/bin/python scripts/check_upstreams.py
    .venv/bin/python scripts/check_upstreams.py --component llama-swap --component llama.cpp:baseline
    .venv/bin/python scripts/check_upstreams.py --probe-binaries --component llama-swap
    .venv/bin/python scripts/check_upstreams.py --json --strict
    .venv/bin/python scripts/check_upstreams.py --update-compat
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chassis.core.models import (  # noqa: E402
    ApiRole,
    ConfigGpuBinding,
    ConfigPlacement,
    ConfigRuntime,
    GpuInfo,
    HardwareProfile,
    HostMemoryInfo,
    RolesConfig,
    RunConfig,
    SettingsConfig,
)
from chassis.core.workspace import Workspace  # noqa: E402
from chassis.engines.manifest import ComponentManifest, EngineManifest  # noqa: E402
from chassis.engines.provisioner import (  # noqa: E402
    _match_release_asset,
    _resolve_release_asset_sha256,
)
from chassis.engines.registry import EngineRegistry, build_registry  # noqa: E402
from chassis.router.compiler import compile_llama_swap_config, make_llama_swap_validator  # noqa: E402
from chassis.updates.diff import _derive_required_flags, _extract_flag_token  # noqa: E402
from chassis.updates.fetcher import fetch_github_release, stage_candidate_binary  # noqa: E402

DEFAULT_COMPAT_PATH = REPO_ROOT / "docs" / "upstream_compat.json"

_SUSPICIOUS_ASSET_TOKENS = ("cudart-", ".sha256", ".txt", ".dsc", ".orig.tar")
_HIGHLIGHT_RE = re.compile(
    r"(breaking|removed|deprecated|rename|config|auth|capacity|cmdstop|--[a-z0-9][a-z0-9-]+)",
    re.IGNORECASE,
)


@dataclass
class TargetMatchResult:
    target: str
    matched_asset: str | None
    has_checksum: bool
    suspicious: bool = False
    warning: str | None = None


@dataclass
class BinaryProbeResult:
    staged_asset: str | None = None
    binary_relpath: str | None = None
    sha256_verified: bool = False
    router_validate_passed: bool | None = None
    router_validate_output: str | None = None
    candidate_flag_count: int | None = None
    missing_required_flags: list[str] = field(default_factory=list)
    missing_override_flags: list[str] = field(default_factory=list)
    new_upstream_flags_count: int = 0
    new_upstream_flags_sample: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass
class ComponentAuditResult:
    component_id: str
    repo: str
    status: str  # "up_to_date" | "update_available" | "untracked" | "error"
    last_verified_tag: str | None = None
    latest_tag: str | None = None
    asset_count: int = 0
    target_matches: list[TargetMatchResult] = field(default_factory=list)
    prebuilt_opportunity: list[str] = field(default_factory=list)
    release_highlights: list[str] = field(default_factory=list)
    binary_probe: BinaryProbeResult | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _sim_hw(*, cuda_version: str | None, with_gpu: bool, os_name: str) -> HardwareProfile:
    gpus = (
        [
            GpuInfo(
                index=0,
                pool="gpu0",
                name="Simulated GPU",
                gpu_uuid="GPU-0",
                pci_bus_id="0000:01:00.0",
                sm_major=8,
                sm_minor=6,
                sm_arch="sm_86",
                vram_total_mib=24576,
                vram_usable_mib=23552,
            )
        ]
        if with_gpu
        else []
    )
    return HardwareProfile(
        os_name=os_name,
        cuda_version=cuda_version,
        gpus=gpus,
        host_memory=HostMemoryInfo(ram_total_mib=65536, ram_usable_mib=58000, ram_available_mib=48000),
    )


def _asset_has_checksum_metadata(asset: dict[str, Any], assets: list[dict[str, Any]]) -> bool:
    digest = asset.get("digest")
    if isinstance(digest, str) and digest.lower().startswith("sha256:"):
        return True
    name = str(asset.get("name") or "").lower()
    for other in assets:
        oname = str(other.get("name") or "").lower()
        if not oname or not other.get("url"):
            continue
        if (
            oname == f"{name}.sha256"
            or oname in {"checksums.txt", "sha256sums", "sha256sums.txt"}
            or oname.endswith("checksums.txt")
            or ("sha256" in oname and oname.endswith((".txt", ".sha256")))
        ):
            return True
    return False


def _extract_release_highlights(release_notes: str, *, limit: int = 8) -> list[str]:
    highlights: list[str] = []
    for raw in release_notes.splitlines():
        line = raw.strip()
        if not line or len(line) < 10:
            continue
        if line.startswith(("-", "*")) and _HIGHLIGHT_RE.search(line):
            clean = line.lstrip("-* ").strip()
            if len(clean) > 160:
                clean = clean[:157] + "..."
            highlights.append(clean)
            if len(highlights) >= limit:
                break
    return highlights


def _collect_all_manifest_flags(manifest: ComponentManifest) -> tuple[set[str], set[str]]:
    """Return (core_flags, override_flags) declared in an EngineManifest."""
    if not isinstance(manifest, EngineManifest):
        return set(), set()

    core: set[str] = set()
    overrides: set[str] = set()

    for flag in manifest.diagnostics.required_help_flags:
        tok = _extract_flag_token(flag)
        if tok:
            core.add(tok)

    for arg in manifest.launch.base_args:
        tok = _extract_flag_token(arg)
        if tok:
            core.add(tok)

    for rule in manifest.launch.flag_map.values():
        if isinstance(rule, list):
            for arg in rule:
                tok = _extract_flag_token(arg)
                if tok:
                    core.add(tok)

    for flag in manifest.launch.sampler_flags.values():
        tok = _extract_flag_token(flag)
        if tok:
            core.add(tok)

    for rule in manifest.launch.override_map.values():
        if rule.flag:
            tok = _extract_flag_token(rule.flag)
            if tok:
                overrides.add(tok)
        for seq in (rule.flag_true, rule.flag_false):
            for arg in seq:
                tok = _extract_flag_token(arg)
                if tok:
                    overrides.add(tok)

    rmap = manifest.launch.reasoning_map
    if rmap is not None:
        for seq in (rmap.off, rmap.low, rmap.medium, rmap.high):
            for arg in seq:
                tok = _extract_flag_token(arg)
                if tok:
                    overrides.add(tok)

    return core, overrides


def _simulate_target_matches(
    manifest: ComponentManifest,
    asset_patterns: dict[str, str],
    assets: list[dict[str, Any]],
) -> list[TargetMatchResult]:
    targets: list[tuple[str, str, str, str | None, bool]] = []
    if "linux" in manifest.hardware.os:
        if manifest.hardware.gpu_vendor != "any":
            targets.append(("linux-cuda13-amd64", "posix", "x86_64", "13.5", True))
            targets.append(("linux-cuda12-amd64", "posix", "x86_64", "12.8", True))
        if manifest.hardware.allow_cpu_only:
            targets.append(("linux-amd64", "posix", "x86_64", None, False))
            targets.append(("linux-arm64", "posix", "aarch64", None, False))
    if "windows" in manifest.hardware.os:
        if manifest.hardware.gpu_vendor != "any":
            targets.append(("windows-cuda12-amd64", "nt", "AMD64", "12.8", True))
        if manifest.hardware.allow_cpu_only:
            targets.append(("windows-amd64", "nt", "AMD64", None, False))

    results: list[TargetMatchResult] = []
    for label, sim_os, sim_machine, cuda_ver, with_gpu in targets:
        hw = _sim_hw(cuda_version=cuda_ver, with_gpu=with_gpu, os_name="Windows" if sim_os == "nt" else "Linux")
        with (
            patch("chassis.engines.provisioner.os.name", sim_os),
            patch("chassis.engines.provisioner._platform.machine", lambda m=sim_machine: m),
        ):
            matched = _match_release_asset(assets, asset_patterns, hw)
        name = str(matched["name"]) if matched and matched.get("name") else None
        has_sha = _asset_has_checksum_metadata(matched, assets) if matched else False
        suspicious = bool(name and any(tok in name.lower() for tok in _SUSPICIOUS_ASSET_TOKENS))
        warn = None
        if name is None:
            warn = f"No release asset matched target {label}"
        elif suspicious:
            warn = f"Target {label} matched suspicious asset {name!r}"
        results.append(
            TargetMatchResult(
                target=label,
                matched_asset=name,
                has_checksum=has_sha,
                suspicious=suspicious,
                warning=warn,
            )
        )
    return results


async def _probe_live_binary(
    component_id: str,
    manifest: ComponentManifest,
    registry: EngineRegistry,
    release_version: str,
    assets: list[dict[str, Any]],
    asset_patterns: dict[str, str],
) -> BinaryProbeResult:
    probe = BinaryProbeResult()
    hw = _sim_hw(
        cuda_version="12.8",
        with_gpu=(manifest.hardware.gpu_vendor != "any"),
        os_name="Windows" if os.name == "nt" else "Linux",
    )
    matched = _match_release_asset(assets, asset_patterns, hw)
    if matched is None or not matched.get("url"):
        probe.error = "No release asset matched current host platform for live binary probe"
        return probe

    probe.staged_asset = str(matched.get("name") or "")
    os_key = "windows" if os.name == "nt" else "linux"
    relpath = manifest.provisioning.binary_relpath.get(os_key) or (
        manifest.provisioning.binary_names[0] if manifest.provisioning.binary_names else component_id
    )

    try:
        expected_sha = await _resolve_release_asset_sha256(matched, assets)
        probe.sha256_verified = bool(expected_sha)
        with tempfile.TemporaryDirectory(prefix="chassis-upstream-probe-") as tmp:
            ws = Workspace(Path(tmp) / "ws")
            ws.ensure_layout()
            staged = await stage_candidate_binary(
                workspace=ws,
                component=component_id,
                version=release_version,
                source=str(matched["url"]),
                binary_relpath=relpath,
                expected_sha256=expected_sha,
            )
            probe.binary_relpath = staged.binary_relpath

            if component_id == "llama-swap":
                # Validate a representative compiled config (authFile + capacity pools + profiles + aliases)
                from chassis.core.secrets import SecretsStore

                sec = SecretsStore(ws)
                sec.ensure_router_admin_token()
                sec.write_auth_keys([])
                cfg = RunConfig(
                    config_id="probe-slot",
                    status="ready",
                    artifact_id="sha256:probe",
                    engine_component="llama.cpp:baseline",
                    placement=ConfigPlacement(
                        gpus=[ConfigGpuBinding(pool="gpu0", pci_bus_id="0000:01:00.0", gpu_uuid="GPU-0")],
                        calibrated_capacities_mib={"gpu0": 8192},
                    ),
                    runtime=ConfigRuntime(n_ctx=8192, parallel=1),
                )
                compiled = compile_llama_swap_config(
                    workspace=ws,
                    hw=hw,
                    configs=[cfg],
                    roles=RolesConfig(roles=[ApiRole(id="probe-creative", label="Probe Creative", config_id="probe-slot")]),
                    settings=SettingsConfig(),
                    auth_enabled=True,
                )
                cfg_path = ws.config_dir / "llama-swap.probe.yaml"
                cfg_path.write_text(compiled.yaml_text, encoding="utf-8")
                ok, out = make_llama_swap_validator(staged.binary_path)(cfg_path)
                probe.router_validate_passed = ok
                probe.router_validate_output = out[:400]
            elif isinstance(manifest, EngineManifest):
                adapter = registry.get(component_id)
                cand_flags = adapter.list_supported_flags(staged.binary_path)
                probe.candidate_flag_count = len(cand_flags)
                req_flags = _derive_required_flags(adapter)
                core_flags, override_flags = _collect_all_manifest_flags(manifest)
                all_declared = req_flags | core_flags | override_flags
                if cand_flags:
                    probe.missing_required_flags = sorted(f for f in (req_flags | core_flags) if f not in cand_flags)
                    probe.missing_override_flags = sorted(f for f in override_flags if f not in cand_flags)
                    new_flags = sorted(cand_flags - all_declared)
                    probe.new_upstream_flags_count = len(new_flags)
                    probe.new_upstream_flags_sample = new_flags[:20]
    except Exception as exc:
        probe.error = str(exc)

    return probe


async def audit_component(
    component_id: str,
    *,
    registry: EngineRegistry,
    compat_entry: dict[str, Any] | None,
    probe_binaries: bool = False,
    api_base_url: str = "https://api.github.com",
) -> ComponentAuditResult:
    manifest = registry.get_component(component_id)
    repo = manifest.provisioning.repo
    if not repo:
        return ComponentAuditResult(
            component_id=component_id,
            repo="",
            status="error",
            errors=["Component manifest does not declare provisioning.repo"],
        )

    last_verified = str(compat_entry.get("last_verified_tag")) if compat_entry and compat_entry.get("last_verified_tag") else None
    try:
        release = await fetch_github_release(
            component_id,
            repo=repo,
            api_base_url=api_base_url,
            registry=registry,
        )
    except Exception as exc:
        return ComponentAuditResult(
            component_id=component_id,
            repo=repo,
            status="error",
            last_verified_tag=last_verified,
            errors=[f"Failed to fetch latest release: {exc}"],
        )

    if last_verified is None:
        status = "untracked"
    elif release.version == last_verified:
        status = "up_to_date"
    else:
        status = "update_available"

    result = ComponentAuditResult(
        component_id=component_id,
        repo=repo,
        status=status,
        last_verified_tag=last_verified,
        latest_tag=release.version,
        asset_count=len(release.assets),
        release_highlights=_extract_release_highlights(release.release_notes),
    )

    gh_strat = next((s for s in manifest.provisioning.strategies if s.method == "github_release"), None)
    if gh_strat is not None:
        result.target_matches = _simulate_target_matches(manifest, gh_strat.asset_patterns, release.assets)
        for tm in result.target_matches:
            if tm.suspicious and tm.warning:
                result.errors.append(tm.warning)
            elif tm.warning:
                result.warnings.append(tm.warning)
            elif tm.matched_asset and not tm.has_checksum:
                result.warnings.append(f"No checksum asset/digest found for {tm.matched_asset}")
        if probe_binaries:
            result.binary_probe = await _probe_live_binary(
                component_id,
                manifest,
                registry,
                release.version,
                release.assets,
                gh_strat.asset_patterns,
            )
            if result.binary_probe.error:
                result.errors.append(f"Binary probe failed: {result.binary_probe.error}")
            if result.binary_probe.router_validate_passed is False:
                result.errors.append(f"llama-swap -validate failed: {result.binary_probe.router_validate_output}")
            if result.binary_probe.missing_required_flags:
                result.errors.append(f"Missing required CLI flags: {result.binary_probe.missing_required_flags}")
            if result.binary_probe.missing_override_flags:
                result.warnings.append(f"Missing override CLI flags: {result.binary_probe.missing_override_flags}")
    else:
        # Check if a source-only / uv_venv component now publishes binary archives
        prebuilt_like = [
            str(a["name"])
            for a in release.assets
            if isinstance(a.get("name"), str)
            and a["name"].lower().endswith((".tar", ".tar.gz", ".tgz", ".zip"))
            and any(k in a["name"].lower() for k in ("linux", "win", "cuda", "amd64", "x86_64"))
        ]
        if prebuilt_like:
            result.prebuilt_opportunity = prebuilt_like[:6]

    return result


def load_compat_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema_version": 1, "components": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def save_compat_file(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _print_human_report(results: list[ComponentAuditResult]) -> None:
    for r in results:
        tag_info = f"verified={r.last_verified_tag or 'none'} -> latest={r.latest_tag or 'n/a'}"
        print(f"[{r.status.upper():16s}] {r.component_id} ({r.repo}) | {tag_info} | assets={r.asset_count}")
        for tm in r.target_matches:
            sha_tag = "sha256:yes" if tm.has_checksum else "sha256:no"
            mark = "!" if tm.suspicious or tm.matched_asset is None else "ok"
            print(f"    {mark:2s} {tm.target:22s} -> {tm.matched_asset or '(none)'} ({sha_tag})")
        if r.prebuilt_opportunity:
            print(f"    tip: prebuilt archives detected: {', '.join(r.prebuilt_opportunity)}")
        if r.binary_probe is not None:
            bp = r.binary_probe
            if bp.error:
                print(f"    probe ERROR: {bp.error}")
            elif bp.router_validate_passed is not None:
                print(f"    probe llama-swap -validate: {'PASS' if bp.router_validate_passed else 'FAIL'} ({bp.binary_relpath})")
            else:
                print(
                    f"    probe flags: {bp.candidate_flag_count} total, "
                    f"{len(bp.missing_required_flags)} missing required, "
                    f"{len(bp.missing_override_flags)} missing overrides, "
                    f"{bp.new_upstream_flags_count} new upstream"
                )
        for err in r.errors:
            print(f"    ERROR: {err}")
        for warn in r.warnings:
            print(f"    WARN:  {warn}")
        if r.status == "update_available" and r.release_highlights:
            print("    highlights:")
            for h in r.release_highlights[:4]:
                print(f"      - {h}")


async def _main_async(args: argparse.Namespace) -> int:
    registry = build_registry()
    compat_path = Path(args.compat_file)
    compat = load_compat_file(compat_path)
    compat_components: dict[str, Any] = compat.setdefault("components", {})

    if args.component:
        component_ids = list(args.component)
    else:
        component_ids = [
            m.id
            for m in sorted(registry.list_components(), key=lambda x: x.id)
            if m.provisioning.repo
        ]

    results = await asyncio.gather(
        *(
            audit_component(
                cid,
                registry=registry,
                compat_entry=compat_components.get(cid),
                probe_binaries=args.probe_binaries,
            )
            for cid in component_ids
        )
    )

    if args.update_compat:
        today = datetime.now(UTC).strftime("%Y-%m-%d")
        for r in results:
            if r.latest_tag and not r.errors:
                existing = compat_components.get(r.component_id, {})
                compat_components[r.component_id] = {
                    "repo": r.repo,
                    "last_verified_tag": r.latest_tag,
                    "verified_at": today,
                    "notes": existing.get("notes", ""),
                }
        save_compat_file(compat_path, compat)

    if args.json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    else:
        _print_human_report(results)

    if args.strict and any(r.errors for r in results):
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit built-in Chassis manifests against live GitHub releases.")
    parser.add_argument("--component", action="append", help="Component ID to check (repeatable; defaults to all repo-backed components)")
    parser.add_argument("--compat-file", default=str(DEFAULT_COMPAT_PATH), help="Path to upstream_compat.json")
    parser.add_argument("--probe-binaries", action="store_true", help="Download/stage matched host binaries and validate flags / llama-swap -validate")
    parser.add_argument("--update-compat", action="store_true", help="Update upstream_compat.json for components that pass with zero errors")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any component reports errors")
    args = parser.parse_args(argv)
    return asyncio.run(_main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
