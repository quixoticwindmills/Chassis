"""OS-agnostic PowerController with clamped opt-in Linux sudoers helper backend."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from chassis.core.models import HardwareProfile, SettingsConfig, normalize_pci_bus_id
from chassis.core.recovery import RecoveryJournalManager

_PCI_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]$")
DEFAULT_LINUX_HELPER_PATH = Path("/usr/local/libexec/chassis-priv-helper")


class PowerControlError(RuntimeError):
    """Raised when a power limit request violates hardware/PSU clamps or helper verification."""


@dataclass
class PowerApplyResult:
    pci_bus_id: str
    requested_w: int
    applied_w: int
    previous_w: int | None = None


class PowerController(Protocol):
    enabled: bool

    def validate_and_clamp(
        self,
        hw: HardwareProfile,
        targets_w: dict[str, int],
        *,
        psu_cap_w: int | None = None,
    ) -> dict[str, int]: ...

    async def set_power_limit(
        self,
        hw: HardwareProfile,
        pci_bus_id: str,
        watts: int,
        *,
        current_limits_w: dict[str, int] | None = None,
        psu_cap_w: int | None = None,
    ) -> PowerApplyResult: ...


def validate_power_targets(
    hw: HardwareProfile,
    targets_w: dict[str, int],
    *,
    psu_cap_w: int | None = None,
) -> dict[str, int]:
    """Validate PCI IDs, NVML hardware min/max bounds, and combined-rig PSU cap."""
    normalized: dict[str, int] = {}
    for raw_pci, raw_w in targets_w.items():
        pci = normalize_pci_bus_id(raw_pci)
        if not _PCI_RE.match(pci):
            raise PowerControlError(f"Invalid PCI Bus ID: {raw_pci!r}")
        gpu = hw.gpu_by_pci(pci)
        if gpu is None:
            raise PowerControlError(f"Unknown GPU PCI Bus ID: {pci}")
        watts = int(raw_w)
        if gpu.power_min_w is not None and watts < int(gpu.power_min_w):
            raise PowerControlError(
                f"Requested {watts}W for {pci} below hardware min {int(gpu.power_min_w)}W"
            )
        if gpu.power_max_w is not None and watts > int(gpu.power_max_w):
            raise PowerControlError(
                f"Requested {watts}W for {pci} exceeds hardware max {int(gpu.power_max_w)}W"
            )
        normalized[pci] = watts

    if psu_cap_w is not None and psu_cap_w > 0:
        # Compute combined rig GPU power limit across all GPUs
        total_w = 0
        for gpu in hw.gpus:
            if gpu.pci_bus_id in normalized:
                total_w += normalized[gpu.pci_bus_id]
            elif gpu.power_default_w is not None:
                total_w += int(gpu.power_default_w)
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
        psu_cap_w: int | None = None,
    ) -> dict[str, int]:
        return validate_power_targets(hw, targets_w, psu_cap_w=psu_cap_w)

    async def set_power_limit(
        self,
        hw: HardwareProfile,
        pci_bus_id: str,
        watts: int,
        *,
        current_limits_w: dict[str, int] | None = None,
        psu_cap_w: int | None = None,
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
        helper_path: Path = DEFAULT_LINUX_HELPER_PATH,
        expected_sha256: str | None = None,
        recovery_journal: RecoveryJournalManager | None = None,
        settings: SettingsConfig | None = None,
    ) -> None:
        self.helper_path = Path(helper_path)
        self.expected_sha256 = expected_sha256
        self.recovery_journal = recovery_journal
        self.settings = settings or SettingsConfig()

    def verify_helper(self) -> None:
        if not self.helper_path.is_file():
            raise PowerControlError(f"Privileged power helper not installed at {self.helper_path}")
        if self.expected_sha256:
            actual = hashlib.sha256(self.helper_path.read_bytes()).hexdigest()
            if actual.lower() != self.expected_sha256.lower():
                raise PowerControlError(
                    f"Power helper SHA-256 mismatch at {self.helper_path}: "
                    f"expected {self.expected_sha256}, got {actual}"
                )

    def validate_and_clamp(
        self,
        hw: HardwareProfile,
        targets_w: dict[str, int],
        *,
        psu_cap_w: int | None = None,
    ) -> dict[str, int]:
        cap = psu_cap_w if psu_cap_w is not None else self.settings.power_psu_cap_w
        return validate_power_targets(hw, targets_w, psu_cap_w=cap)

    async def set_power_limit(
        self,
        hw: HardwareProfile,
        pci_bus_id: str,
        watts: int,
        *,
        current_limits_w: dict[str, int] | None = None,
        psu_cap_w: int | None = None,
    ) -> PowerApplyResult:
        self.verify_helper()
        norm_pci = normalize_pci_bus_id(pci_bus_id)
        validated = self.validate_and_clamp(hw, {norm_pci: watts}, psu_cap_w=psu_cap_w)
        applied_w = validated[norm_pci]

        gpu = hw.gpu_by_pci(norm_pci)
        prev_w = (
            current_limits_w.get(norm_pci)
            if current_limits_w and norm_pci in current_limits_w
            else (int(gpu.power_default_w) if gpu and gpu.power_default_w else None)
        )
        if self.recovery_journal is not None and prev_w is not None:
            self.recovery_journal.record_power_baseline(norm_pci, prev_w)

        proc = subprocess.run(
            ["sudo", "-n", str(self.helper_path), "set-power", norm_pci, str(applied_w)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            raise PowerControlError(
                f"chassis-priv-helper failed for {norm_pci} ({applied_w}W): "
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )
        return PowerApplyResult(
            pci_bus_id=norm_pci,
            requested_w=watts,
            applied_w=applied_w,
            previous_w=prev_w,
        )


def render_sudoers_snippet(user: str | None = None, helper_path: Path = DEFAULT_LINUX_HELPER_PATH) -> str:
    """Render the minimal `/etc/sudoers.d/chassis` rule permitting only clamped `set-power`."""
    username = user or os.environ.get("USER", "chassis")
    return f"{username} ALL=(root) NOPASSWD: {helper_path} set-power *\n"
