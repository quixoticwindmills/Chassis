"""OS-agnostic PowerController with clamped opt-in Linux sudoers helper backend."""

from __future__ import annotations

import asyncio
import hashlib
import math
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from chassis.core.models import (
    HardwareProfile,
    PowerProfile,
    SettingsConfig,
    normalize_pci_bus_id,
)
from chassis.core.recovery import RecoveryJournalManager

_PCI_RE = re.compile(r"^(?:[0-9a-f]{4,8}:)?[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")
DEFAULT_LINUX_HELPER_PATH = Path("/usr/local/libexec/chassis/priv-helper-v1")
LEGACY_LINUX_HELPER_PATH = Path("/usr/local/libexec/chassis-priv-helper")


def build_default_power_profiles(hw: HardwareProfile) -> list[PowerProfile]:
    """Seed Silent (~65%), Balanced (~80%), and Max Perf (100%) profiles clamped to NVML bounds."""
    silent: dict[str, int] = {}
    balanced: dict[str, int] = {}
    max_perf: dict[str, int] = {}

    for gpu in hw.gpus:
        default_w = gpu.power_default_w or gpu.power_max_w or 300.0
        min_w = gpu.power_min_w or max(100.0, default_w * 0.5)
        max_w = gpu.power_max_w or default_w

        def _clamp(val: float, lo: float = min_w, hi: float = max_w) -> int:
            return int(round(max(lo, min(hi, val))))

        silent[gpu.pci_bus_id] = _clamp(default_w * 0.65)
        balanced[gpu.pci_bus_id] = _clamp(default_w * 0.80)
        max_perf[gpu.pci_bus_id] = _clamp(default_w)

    return [
        PowerProfile(id="silent", label="Silent", limits_w=silent),
        PowerProfile(id="balanced", label="Balanced", limits_w=balanced),
        PowerProfile(id="max_perf", label="Max Perf", limits_w=max_perf),
    ]


def resolve_default_helper_path() -> Path:
    """Prefer versioned priv-helper-v1, fall back to legacy path, default to versioned."""
    if DEFAULT_LINUX_HELPER_PATH.is_file():
        return DEFAULT_LINUX_HELPER_PATH
    if LEGACY_LINUX_HELPER_PATH.is_file():
        return LEGACY_LINUX_HELPER_PATH
    return DEFAULT_LINUX_HELPER_PATH


def verify_priv_helper(
    helper_path: Path | None = None,
    *,
    expected_sha256: str | None = None,
    check_ownership: bool = False,
) -> dict[str, Any]:
    """Verify installed helper SHA-256 against bundled helper; return report + remediation."""
    path = Path(helper_path) if helper_path else resolve_default_helper_path()
    expected = expected_sha256 or bundled_priv_helper_sha256()
    actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() and not path.is_symlink() else None
    ownership_ok = True
    if check_ownership and os.name == "posix" and path.is_file():
        st = path.stat()
        ownership_ok = (st.st_uid == 0) and ((st.st_mode & 0o022) == 0)
    ok = bool(actual and expected and actual.lower() == expected.lower() and ownership_ok)
    remediation = []
    if not ok:
        bundled = _bundled_helper_path()
        remediation = [
            f"sudo mkdir -p {path.parent} && sudo install -m 0755 {bundled} {path} && sudo chown root:root {path}",
            f'tmp=$(mktemp) && chassis power sudoers --helper-path {path} > "$tmp" && sudo visudo -cf "$tmp" && sudo install -m 0440 "$tmp" /etc/sudoers.d/chassis; rm -f "$tmp"',
            "chassis power verify",
        ]
    return {
        "installed": path.is_file(),
        "path": str(path),
        "sha256": actual,
        "expected_sha256": expected,
        "ownership_ok": ownership_ok,
        "ok": ok,
        "remediation": remediation,
    }



class PowerControlError(RuntimeError):
    """Raised when a power limit request violates hardware/PSU clamps or helper verification."""


@dataclass
class PowerApplyResult:
    pci_bus_id: str
    requested_w: int
    applied_w: int
    previous_w: int | None = None


def _bundled_helper_path() -> Path:
    return Path(__file__).resolve().parent / "scripts" / "chassis-priv-helper"


def bundled_priv_helper_sha256() -> str | None:
    """Compute SHA-256 of the packaged or repository bundled `chassis-priv-helper` if found."""
    candidate = _bundled_helper_path()
    if candidate.is_file() and not candidate.is_symlink():
        return hashlib.sha256(candidate.read_bytes()).hexdigest()
    return None


def _current_gpu_limit_w(
    gpu: object,
    current_limits_w: dict[str, int] | None,
    pci: str,
) -> int | None:
    if current_limits_w and pci in current_limits_w:
        return int(current_limits_w[pci])
    live = getattr(gpu, "power_limit_w", None)
    if live is not None:
        return int(live)
    default_w = getattr(gpu, "power_default_w", None)
    if default_w is not None:
        return int(default_w)
    return None


class PowerController(Protocol):
    enabled: bool

    def validate_and_clamp(
        self,
        hw: HardwareProfile,
        targets_w: dict[str, int],
        *,
        current_limits_w: dict[str, int] | None = None,
        psu_cap_w: int | None = None,
    ) -> dict[str, int]: ...

    async def apply_power_limits(
        self,
        hw: HardwareProfile,
        targets_w: dict[str, int],
        *,
        current_limits_w: dict[str, int] | None = None,
        psu_cap_w: int | None = None,
        record_recovery: bool = False,
    ) -> dict[str, PowerApplyResult]: ...

    async def set_power_limit(
        self,
        hw: HardwareProfile,
        pci_bus_id: str,
        watts: int,
        *,
        current_limits_w: dict[str, int] | None = None,
        psu_cap_w: int | None = None,
        record_recovery: bool = False,
    ) -> PowerApplyResult: ...


def validate_power_targets(
    hw: HardwareProfile,
    targets_w: dict[str, int],
    *,
    current_limits_w: dict[str, int] | None = None,
    psu_cap_w: int | None = None,
) -> dict[str, int]:
    """Validate PCI IDs, NVML hardware min/max bounds, and combined-rig PSU cap."""
    normalized: dict[str, int] = {}
    for raw_pci, raw_w in targets_w.items():
        if not _PCI_RE.match(str(raw_pci).strip().lower()):
            raise PowerControlError(f"Invalid PCI Bus ID: {raw_pci!r}")
        pci = normalize_pci_bus_id(raw_pci)
        if not _PCI_RE.match(pci):
            raise PowerControlError(f"Invalid PCI Bus ID: {raw_pci!r}")
        gpu = hw.gpu_by_pci(pci)
        if gpu is None:
            raise PowerControlError(f"Unknown GPU PCI Bus ID: {pci}")
        watts = int(raw_w)
        if gpu.power_min_w is not None:
            min_w = math.ceil(gpu.power_min_w)
            if watts < min_w:
                raise PowerControlError(
                    f"Requested {watts}W for {pci} below hardware min {min_w}W"
                )
        if gpu.power_max_w is not None:
            max_w = math.floor(gpu.power_max_w)
            if watts > max_w:
                raise PowerControlError(
                    f"Requested {watts}W for {pci} exceeds hardware max {max_w}W"
                )
        normalized[pci] = watts

    if psu_cap_w is not None and psu_cap_w > 0:
        # Compute combined rig GPU power limit across all GPUs using live limits when available
        total_w = 0
        for gpu in hw.gpus:
            if gpu.pci_bus_id in normalized:
                total_w += normalized[gpu.pci_bus_id]
            else:
                cur_w = _current_gpu_limit_w(gpu, current_limits_w, gpu.pci_bus_id)
                if cur_w is not None:
                    total_w += cur_w
        if total_w > psu_cap_w:
            raise PowerControlError(
                f"Combined GPU power limits ({total_w}W) exceed configured rig PSU cap ({psu_cap_w}W)"
            )
    return normalized


class NoopPowerController:
    """Zero-elevation read-only default controller (telemetry works, mutations disabled)."""

    enabled: bool = False

    def validate_and_clamp(
        self,
        hw: HardwareProfile,
        targets_w: dict[str, int],
        *,
        current_limits_w: dict[str, int] | None = None,
        psu_cap_w: int | None = None,
    ) -> dict[str, int]:
        return validate_power_targets(
            hw, targets_w, current_limits_w=current_limits_w, psu_cap_w=psu_cap_w
        )

    async def apply_power_limits(
        self,
        hw: HardwareProfile,
        targets_w: dict[str, int],
        *,
        current_limits_w: dict[str, int] | None = None,
        psu_cap_w: int | None = None,
        record_recovery: bool = False,
    ) -> dict[str, PowerApplyResult]:
        raise PowerControlError(
            "Power limiting is disabled (zero-sudo default). Enable opt-in Linux helper to mutate wattage."
        )

    async def set_power_limit(
        self,
        hw: HardwareProfile,
        pci_bus_id: str,
        watts: int,
        *,
        current_limits_w: dict[str, int] | None = None,
        psu_cap_w: int | None = None,
        record_recovery: bool = False,
    ) -> PowerApplyResult:
        raise PowerControlError(
            "Power limiting is disabled (zero-sudo default). Enable opt-in Linux helper to mutate wattage."
        )


class LinuxSudoersPowerController:
    """Opt-in Linux controller invoking SHA-256-pinned root helper via `sudo -n`."""

    enabled: bool = True

    def __init__(
        self,
        *,
        helper_path: Path | None = None,
        expected_sha256: str | None = None,
        recovery_journal: RecoveryJournalManager | None = None,
        settings: SettingsConfig | None = None,
        require_sha256: bool = False,
        check_ownership: bool = True,
    ) -> None:
        self.helper_path = Path(helper_path) if helper_path else resolve_default_helper_path()
        self.expected_sha256 = expected_sha256
        self.recovery_journal = recovery_journal
        self.settings = settings or SettingsConfig()
        self.require_sha256 = require_sha256
        self.check_ownership = check_ownership

    def verify_helper(self) -> None:
        try:
            st = os.lstat(self.helper_path)
        except OSError as exc:
            raise PowerControlError(
                f"Privileged power helper not installed at {self.helper_path}"
            ) from exc

        if stat.S_ISLNK(st.st_mode):
            raise PowerControlError(
                f"Privileged power helper at {self.helper_path} must not be a symlink"
            )
        if not stat.S_ISREG(st.st_mode):
            raise PowerControlError(
                f"Privileged power helper at {self.helper_path} must be a regular file"
            )
        if self.check_ownership:
            if st.st_uid != 0:
                raise PowerControlError(
                    f"Privileged power helper at {self.helper_path} must be root-owned (uid 0, got {st.st_uid})"
                )
            if (st.st_mode & 0o022) != 0:
                raise PowerControlError(
                    f"Privileged power helper at {self.helper_path} must not be group/world-writable"
                )

        if self.expected_sha256:
            actual = hashlib.sha256(self.helper_path.read_bytes()).hexdigest()
            if actual.lower() != self.expected_sha256.lower():
                raise PowerControlError(
                    f"Power helper SHA-256 mismatch at {self.helper_path}: "
                    f"expected {self.expected_sha256}, got {actual}"
                )
        elif self.require_sha256:
            raise PowerControlError(
                f"Power helper SHA-256 pin is required for {self.helper_path} but not configured"
            )

    def validate_and_clamp(
        self,
        hw: HardwareProfile,
        targets_w: dict[str, int],
        *,
        current_limits_w: dict[str, int] | None = None,
        psu_cap_w: int | None = None,
    ) -> dict[str, int]:
        cap = psu_cap_w if psu_cap_w is not None else self.settings.power_psu_cap_w
        return validate_power_targets(
            hw, targets_w, current_limits_w=current_limits_w, psu_cap_w=cap
        )

    async def apply_power_limits(
        self,
        hw: HardwareProfile,
        targets_w: dict[str, int],
        *,
        current_limits_w: dict[str, int] | None = None,
        psu_cap_w: int | None = None,
        record_recovery: bool = False,
    ) -> dict[str, PowerApplyResult]:
        if not targets_w:
            return {}
        self.verify_helper()
        validated = self.validate_and_clamp(
            hw, targets_w, current_limits_w=current_limits_w, psu_cap_w=psu_cap_w
        )

        previous_w: dict[str, int | None] = {}
        for pci in validated:
            gpu = hw.gpu_by_pci(pci)
            prev_w = _current_gpu_limit_w(gpu, current_limits_w, pci) if gpu is not None else None
            previous_w[pci] = prev_w
            if record_recovery and self.recovery_journal is not None and prev_w is not None:
                self.recovery_journal.record_power_baseline(pci, prev_w)

        if len(validated) == 1:
            pci, applied_w = next(iter(validated.items()))
            cmd = ["sudo", "-n", str(self.helper_path), "set-power", pci, str(applied_w)]
        else:
            # Order lowerings before raises
            ordered = sorted(
                validated.items(),
                key=lambda kv: 0
                if (previous_w.get(kv[0]) is not None and kv[1] < int(previous_w[kv[0]]))
                else 1,
            )
            cmd = [
                "sudo",
                "-n",
                str(self.helper_path),
                "set-power",
                "--batch",
                *[f"{pci}={watts}" for pci, watts in ordered],
            ]

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=10.0)
        except TimeoutError as exc:
            proc.kill()
            await proc.communicate()
            raise PowerControlError(
                f"chassis-priv-helper timed out for targets {validated}"
            ) from exc

        if proc.returncode != 0:
            err_text = (stderr_b or stdout_b).decode("utf-8", errors="replace").strip()
            raise PowerControlError(
                f"chassis-priv-helper failed for {validated}: {err_text}"
            )

        return {
            pci: PowerApplyResult(
                pci_bus_id=pci,
                requested_w=int(targets_w.get(pci, applied_w)),
                applied_w=applied_w,
                previous_w=previous_w[pci],
            )
            for pci, applied_w in validated.items()
        }

    async def set_power_limit(
        self,
        hw: HardwareProfile,
        pci_bus_id: str,
        watts: int,
        *,
        current_limits_w: dict[str, int] | None = None,
        psu_cap_w: int | None = None,
        record_recovery: bool = False,
    ) -> PowerApplyResult:
        results = await self.apply_power_limits(
            hw,
            {pci_bus_id: watts},
            current_limits_w=current_limits_w,
            psu_cap_w=psu_cap_w,
            record_recovery=record_recovery,
        )
        norm_pci = normalize_pci_bus_id(pci_bus_id)
        return results[norm_pci]


def render_sudoers_snippet(
    user: str | None = None,
    helper_path: Path | None = None,
    expected_sha256: str | None = None,
) -> str:
    """Render the minimal `/etc/sudoers.d/chassis` rule permitting only clamped `set-power`."""
    helper_path = Path(helper_path) if helper_path else resolve_default_helper_path()
    username = user or os.environ.get("USER", "chassis")
    digest = expected_sha256 if expected_sha256 is not None else bundled_priv_helper_sha256()
    if digest:
        return f"{username} ALL=(root) NOPASSWD: sha256:{digest} {helper_path} set-power *\n"
    return f"{username} ALL=(root) NOPASSWD: {helper_path} set-power *\n"
