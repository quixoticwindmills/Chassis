"""Atomic recovery journal (`config/recovery_journal.json`) and boot replay."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

from chassis.core.config_store import atomic_write_json, read_json
from chassis.core.models import (
    LeaseRecord,
    RecoveryJournal,
    normalize_pci_bus_id,
    utc_now_iso,
)
from chassis.core.workspace import Workspace

PowerRestorer = Callable[[str, int], Awaitable[None]]
RouterResumer = Callable[[list[str]], Awaitable[None]]
AuthRestorer = Callable[[Path], Awaitable[None]]
LeaseCleaner = Callable[[LeaseRecord], Awaitable[None]]


@dataclass
class RecoveryReport:
    was_dirty: bool = False
    restored_power_limits: dict[str, int] = field(default_factory=dict)
    resumed_slots: list[str] = field(default_factory=list)
    auth_restored: bool = False
    cleaned_leases: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class RecoveryJournalManager:
    """Persists pre-mutation recovery state and replays it idempotently on daemon boot."""

    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace

    def load(self) -> RecoveryJournal:
        path = self.workspace.recovery_journal_json
        if not path.exists():
            return RecoveryJournal()
        return RecoveryJournal.model_validate(read_json(path))

    def save(self, journal: RecoveryJournal) -> None:
        journal.updated_at = utc_now_iso()
        atomic_write_json(
            self.workspace.recovery_journal_json,
            journal.model_dump(mode="json"),
        )

    def record_power_baseline(self, pci_bus_id: str, watts: int) -> RecoveryJournal:
        """Record pre-mutation GPU wattage baseline (preserving first recorded baseline)."""
        norm_pci = normalize_pci_bus_id(pci_bus_id)
        journal = self.load()
        if norm_pci not in journal.baseline_power_limits_w:
            journal.baseline_power_limits_w[norm_pci] = int(watts)
            self.save(journal)
        return journal

    def clear_power_baseline(self, pci_bus_id: str | None = None) -> RecoveryJournal:
        journal = self.load()
        if pci_bus_id is None:
            journal.baseline_power_limits_w.clear()
        else:
            journal.baseline_power_limits_w.pop(normalize_pci_bus_id(pci_bus_id), None)
        self.save(journal)
        return journal

    def record_paused_slots(self, slots: list[str]) -> RecoveryJournal:
        journal = self.load()
        if "*" in slots:
            journal.paused_slots = ["*"]
        elif "*" not in journal.paused_slots:
            merged = list(dict.fromkeys([*journal.paused_slots, *slots]))
            journal.paused_slots = merged
        self.save(journal)
        return journal

    def clear_paused_slots(self, slots: list[str] | None = None) -> RecoveryJournal:
        journal = self.load()
        if slots is None or "*" in slots:
            journal.paused_slots = []
        else:
            to_remove = set(slots)
            journal.paused_slots = [s for s in journal.paused_slots if s not in to_remove]
        self.save(journal)
        return journal

    def record_auth_backup(self, backup_path: str | Path) -> RecoveryJournal:
        journal = self.load()
        if journal.auth_yaml_backup_path is None:
            journal.auth_yaml_backup_path = str(backup_path)
            self.save(journal)
        return journal

    def clear_auth_backup(self) -> RecoveryJournal:
        journal = self.load()
        journal.auth_yaml_backup_path = None
        self.save(journal)
        return journal

    def record_lease(self, lease: LeaseRecord) -> RecoveryJournal:
        journal = self.load()
        journal.active_leases[lease.lease_id] = lease
        self.save(journal)
        return journal

    def clear_lease(self, lease_id: str) -> RecoveryJournal:
        journal = self.load()
        journal.active_leases.pop(lease_id, None)
        self.save(journal)
        return journal

    async def replay(
        self,
        *,
        power_restorer: PowerRestorer | None = None,
        router_resumer: RouterResumer | None = None,
        auth_restorer: AuthRestorer | None = None,
        lease_cleaner: LeaseCleaner | None = None,
    ) -> RecoveryReport:
        """Idempotently replay all dirty journal entries on daemon startup."""
        journal = self.load()
        report = RecoveryReport(was_dirty=journal.is_dirty())
        if not report.was_dirty:
            return report

        # 1. Clean orphaned leases
        for lease_id, lease in list(journal.active_leases.items()):
            try:
                if lease_cleaner is not None:
                    await lease_cleaner(lease)
                journal.active_leases.pop(lease_id, None)
                report.cleaned_leases.append(lease_id)
            except Exception as exc:
                report.errors.append(f"lease:{lease_id}: {exc}")

        # 2. Restore auth.yaml backup
        if journal.auth_yaml_backup_path is not None:
            backup_path = Path(journal.auth_yaml_backup_path)
            try:
                if auth_restorer is not None:
                    await auth_restorer(backup_path)
                journal.auth_yaml_backup_path = None
                report.auth_restored = True
            except Exception as exc:
                report.errors.append(f"auth_restore: {exc}")

        # 3. Resume paused llama-swap slots
        if journal.paused_slots:
            slots_to_resume = list(journal.paused_slots)
            try:
                if router_resumer is not None:
                    await router_resumer(slots_to_resume)
                journal.paused_slots = []
                report.resumed_slots = slots_to_resume
            except Exception as exc:
                report.errors.append(f"router_resume: {exc}")

        # 4. Restore baseline GPU power limits
        for pci_bus_id, watts in list(journal.baseline_power_limits_w.items()):
            try:
                if power_restorer is not None:
                    await power_restorer(pci_bus_id, watts)
                journal.baseline_power_limits_w.pop(pci_bus_id, None)
                report.restored_power_limits[pci_bus_id] = watts
            except Exception as exc:
                report.errors.append(f"power:{pci_bus_id}: {exc}")

        self.save(journal)
        return report
