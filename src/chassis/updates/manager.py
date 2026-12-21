"""Update assessment, structured JSON/MD reporting, atomic promotion, and 1-command rollback."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from chassis.core.config_store import ConfigStore, atomic_write_json, atomic_write_text
from chassis.core.models import (
    ComponentLock,
    ComponentVersion,
    HardwareProfile,
    ModelArtifact,
    SlotConfig,
    utc_now_iso,
)
from chassis.core.recovery import RecoveryJournalManager
from chassis.core.workspace import Workspace
from chassis.db.engine import Database
from chassis.db.repos.audit_repo import AuditRepository
from chassis.engines.registry import EngineRegistry
from chassis.router.client import RouterClient
from chassis.router.compiler import (
    ConfigValidator,
    compile_llama_swap_config,
    make_llama_swap_validator,
    stage_and_promote_router_config,
)
from chassis.router.lifecycle import RouterLifecycleManager
from chassis.updates.canary import CanaryReport, run_engine_canary, run_router_canary
from chassis.updates.diff import FlagDiffReport, diff_engine_flags
from chassis.updates.fetcher import (
    DEFAULT_COMPONENT_REPOS,
    StagedCandidate,
    sanitize_pkg_segment,
    stage_candidate_binary,
)


@dataclass
class AssessmentReport:
    component: str
    candidate_version: str
    active_version: str | None
    verdict: str  # "pass" | "warn" | "fail"
    assessed_at: str
    staged: dict[str, Any]
    doctor: dict[str, Any] | None = None
    flag_diff: dict[str, Any] | None = None
    canary: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    report_json_path: str | None = None
    report_md_path: str | None = None


def render_assessment_markdown(report: AssessmentReport) -> str:
    """Render a human- and coding-agent-friendly Markdown summary of an update assessment."""
    lines = [
        f"# Update Assessment: `{report.component}` → `{report.candidate_version}`",
        "",
        f"- **Verdict:** `{report.verdict.upper()}`",
        f"- **Active Version:** `{report.active_version or 'none'}`",
        f"- **Assessed At:** `{report.assessed_at}`",
        f"- **Staged Binary:** `{report.staged.get('binary_path')}` (`sha256:{str(report.staged.get('sha256', ''))[:16]}`)",
        "",
    ]
    if report.warnings:
        lines.append("## Warnings")
        lines.extend(f"- {w}" for w in report.warnings)
        lines.append("")
    if report.errors:
        lines.append("## Errors")
        lines.extend(f"- {e}" for e in report.errors)
        lines.append("")
    if report.flag_diff:
        lines.append("## CLI Flag Diff")
        lines.append(f"- Added flags ({len(report.flag_diff.get('added_flags', []))}): `{', '.join(report.flag_diff.get('added_flags', [])[:15])}`")
        lines.append(f"- Removed flags ({len(report.flag_diff.get('removed_flags', []))}): `{', '.join(report.flag_diff.get('removed_flags', [])[:15])}`")
        lines.append(f"- Breaking removed flags: `{', '.join(report.flag_diff.get('breaking_removed_flags', [])) or 'none'}`")
        lines.append("")
    if report.canary:
        lines.append("## Canary Checks")
        for chk in report.canary.get("checks", []):
            status = "PASS" if chk.get("passed") else "FAIL"
            lines.append(f"- [{status}] `{chk.get('name')}`: {chk.get('detail')}")
        lines.append("")
    return "\n".join(lines)


class UpdateManager:
    """Orchestrates `assess`, atomic `promote`, and 1-command `rollback` across engines & llama-swap."""

    def __init__(
        self,
        *,
        workspace: Workspace,
        config_store: ConfigStore,
        db: Database,
        recovery: RecoveryJournalManager,
        registry: EngineRegistry,
        router_client: RouterClient | None = None,
        router_lifecycle: RouterLifecycleManager | None = None,
        nvml_backend: Any | None = None,
        proxy_url: str | None = None,
    ) -> None:
        self.workspace = workspace
        self.config_store = config_store
        self.db = db
        self.audit_repo = AuditRepository(db)
        self.recovery = recovery
        self.registry = registry
        self.router_client = router_client
        self.router_lifecycle = router_lifecycle
        self.nvml_backend = nvml_backend
        self.proxy_url = proxy_url
        self._staged_cache: dict[tuple[str, str], StagedCandidate] = {}

    async def assess(
        self,
        *,
        component: str,
        candidate_version: str,
        source: str | Path,
        binary_relpath: str,
        hw: HardwareProfile,
        expected_sha256: str | None = None,
        platform_label: str = "linux-amd64",
        canary_slot: SlotConfig | None = None,
        canary_artifact: ModelArtifact | None = None,
        baseline_decode_tps: float | None = None,
        required_flags: set[str] | None = None,
    ) -> AssessmentReport:
        """Stage candidate binary, run doctor + diff + ephemeral canary, and emit JSON + MD reports."""
        lock = self.config_store.load_upstream_lock()
        comp_lock = lock.components.get(component)
        active_version = comp_lock.active_version if comp_lock else None
        active_binary: Path | None = None
        if active_version:
            try:
                active_binary = self.workspace.resolve_component_binary(lock, component)
            except Exception:
                active_binary = None

        staged = await stage_candidate_binary(
            workspace=self.workspace,
            component=component,
            version=candidate_version,
            source=source,
            binary_relpath=binary_relpath,
            expected_sha256=expected_sha256,
            platform_label=platform_label,
            proxy_url=self.proxy_url,
        )
        self._staged_cache[(component, candidate_version)] = staged

        warnings: list[str] = []
        errors: list[str] = []
        doctor_dict: dict[str, Any] | None = None
        flag_diff_dict: dict[str, Any] | None = None
        canary_report: CanaryReport | None = None

        if component == "llama-swap":
            canary_report = await run_router_canary(
                workspace=self.workspace,
                candidate_router_bin=staged.binary_path,
                hw=hw,
            )
            if not canary_report.passed:
                errors.append("Staged llama-swap contract canary failed.")
        else:
            adapter = self.registry.get(component)
            doc_res = await adapter.doctor(staged.binary_path, hw)
            doctor_dict = doc_res.model_dump(mode="json")
            if not doc_res.healthy:
                errors.append(f"Engine doctor failed: {doc_res.summary}")

            diff_res: FlagDiffReport = diff_engine_flags(
                adapter=adapter,
                active_binary=active_binary,
                candidate_binary=staged.binary_path,
                required_flags=required_flags,
            )
            flag_diff_dict = asdict(diff_res)
            if not diff_res.passed:
                errors.append(
                    f"Breaking CLI flags removed in candidate: {', '.join(diff_res.breaking_removed_flags)}"
                )
            elif diff_res.removed_flags:
                warnings.append(
                    f"Non-required CLI flags removed: {', '.join(diff_res.removed_flags[:10])}"
                )

            if canary_slot is not None and canary_artifact is not None:
                canary_report = await run_engine_canary(
                    workspace=self.workspace,
                    slot=canary_slot,
                    artifact=canary_artifact,
                    adapter=adapter,
                    candidate_binary=staged.binary_path,
                    hw=hw,
                    recovery=self.recovery,
                    router_client=self.router_client,
                    baseline_decode_tps=baseline_decode_tps,
                    nvml_backend=self.nvml_backend,
                )
                if not canary_report.passed:
                    errors.append("Ephemeral engine canary failed.")
                delta = canary_report.metrics.get("decode_tps_delta_pct")
                if isinstance(delta, (int, float)) and delta < -10.0:
                    warnings.append(f"Decode throughput regressed by {delta}% vs active baseline.")

        verdict = "fail" if errors else ("warn" if warnings else "pass")
        report = AssessmentReport(
            component=component,
            candidate_version=candidate_version,
            active_version=active_version,
            verdict=verdict,
            assessed_at=utc_now_iso(),
            staged={
                "component": staged.component,
                "version": staged.version,
                "platform": staged.platform,
                "asset": staged.asset,
                "url": staged.url,
                "sha256": staged.sha256,
                "install_dir": staged.install_dir,
                "binary_relpath": staged.binary_relpath,
                "binary_path": str(staged.binary_path),
            },
            doctor=doctor_dict,
            flag_diff=flag_diff_dict,
            canary=asdict(canary_report) if canary_report else None,
            warnings=warnings,
            errors=errors,
        )

        # Persist JSON + Markdown reports under data/logs/updates/
        reports_dir = self.workspace.logs_dir / "updates"
        reports_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{sanitize_pkg_segment(component)}_{sanitize_pkg_segment(candidate_version)}"
        json_path = reports_dir / f"{stem}.assessment.json"
        md_path = reports_dir / f"{stem}.assessment.md"
        report.report_json_path = str(json_path)
        report.report_md_path = str(md_path)
        atomic_write_json(json_path, asdict(report))
        atomic_write_text(md_path, render_assessment_markdown(report))

        await self.audit_repo.record(
            category="update",
            actor="daemon",
            action="update_assessed",
            target=f"{component}@{candidate_version}",
            details={"verdict": verdict, "errors": errors, "warnings": warnings},
        )
        return report

    async def promote(
        self,
        *,
        component: str,
        version: str,
        hw: HardwareProfile,
        staged: StagedCandidate | None = None,
        config_validator: ConfigValidator | None = None,
        restart_router_if_needed: bool = True,
    ) -> dict[str, Any]:
        """Atomically promote a staged version in `upstream.lock.json`, recompile router, and restart llama-swap only if promoting llama-swap."""
        lock = self.config_store.load_upstream_lock()
        comp_lock = lock.components.get(component)
        if comp_lock is None:
            comp_lock = ComponentLock(repo=DEFAULT_COMPONENT_REPOS.get(component))
            lock.components[component] = comp_lock

        cand = staged or self._staged_cache.get((component, version))
        if cand is not None:
            comp_lock.versions[version] = ComponentVersion(
                platform=cand.platform,
                asset=cand.asset,
                url=cand.url,
                sha256=cand.sha256,
                install_dir=cand.install_dir,
                binary_relpath=cand.binary_relpath,
            )
        elif version not in comp_lock.versions:
            raise KeyError(f"Version {version!r} is not staged or registered for {component!r}")

        if comp_lock.active_version != version:
            comp_lock.previous_version = comp_lock.active_version
            comp_lock.active_version = version
        self.config_store.save_upstream_lock(lock)

        # Recompile llama-swap.yaml if slots exist
        recompiled = False
        slots = self.config_store.list_slots()
        if slots:
            roles = self.config_store.load_roles()
            compiled = compile_llama_swap_config(
                workspace=self.workspace,
                hw=hw,
                slots=slots,
                roles=roles,
                registry=self.registry,
            )
            validator = config_validator
            if validator is None and "llama-swap" in lock.components and lock.components["llama-swap"].active_version:
                router_bin = self.workspace.resolve_component_binary(lock, "llama-swap")
                validator = make_llama_swap_validator(router_bin)
            if validator is not None:
                stage_and_promote_router_config(
                    workspace=self.workspace,
                    compiled=compiled,
                    validator=validator,
                    in_flight_requests=(
                        self.router_client.state.in_flight_requests if self.router_client else 0
                    ),
                )
                recompiled = True

        # Restart decoupled sibling llama-swap ONLY when promoting llama-swap itself!
        router_restarted = False
        if (
            component == "llama-swap"
            and restart_router_if_needed
            and self.router_lifecycle is not None
            and self.router_lifecycle.status().running
            and self.workspace.llama_swap_yaml.exists()
        ):
                new_bin = self.workspace.resolve_component_binary(lock, "llama-swap")
                self.router_lifecycle.restart(new_bin, self.workspace.llama_swap_yaml)
                router_restarted = True

        await self.audit_repo.record(
            category="update",
            actor="user",
            action="update_promoted",
            target=f"{component}@{version}",
            details={
                "previous_version": comp_lock.previous_version,
                "recompiled": recompiled,
                "router_restarted": router_restarted,
            },
        )
        return {
            "component": component,
            "active_version": comp_lock.active_version,
            "previous_version": comp_lock.previous_version,
            "recompiled": recompiled,
            "router_restarted": router_restarted,
        }

    async def rollback(
        self,
        *,
        component: str,
        hw: HardwareProfile,
        config_validator: ConfigValidator | None = None,
        restart_router_if_needed: bool = True,
    ) -> dict[str, Any]:
        """Atomically roll back `component` to `previous_version` in one command."""
        lock = self.config_store.load_upstream_lock()
        comp_lock = lock.components.get(component)
        if comp_lock is None or not comp_lock.previous_version:
            raise ValueError(f"Component {component!r} has no previous_version to roll back to")

        target_version = comp_lock.previous_version
        old_active = comp_lock.active_version
        result = await self.promote(
            component=component,
            version=target_version,
            hw=hw,
            config_validator=config_validator,
            restart_router_if_needed=restart_router_if_needed,
        )
        await self.audit_repo.record(
            category="update",
            actor="user",
            action="update_rolled_back",
            target=f"{component}@{target_version}",
            details={"rolled_back_from": old_active},
        )
        result["rolled_back_from"] = old_active
        return result
