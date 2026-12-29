"""Atomic recovery journal (`config/recovery_journal.json`) and boot replay."""

from __future__ import annotations

import asyncio
import contextlib
import os
import threading
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from chassis.core.config_store import atomic_write_json, read_json
from chassis.core.models import (
    EphemeralWorkerRecord,
    LeaseRecord,
    RecoveryJournal,
    normalize_pci_bus_id,
    utc_now_iso,
)
from chassis.core.workspace import Workspace

if os.name == "posix":
    import fcntl
else:  # pragma: no cover - Windows-only import
    import msvcrt

PowerRestorer = Callable[[str, int], Awaitable[None]]
RouterResumer = Callable[[list[str]], Awaitable[None]]
AuthRestorer = Callable[[Path], Awaitable[None]]
LeaseCleaner = Callable[[LeaseRecord], Awaitable[None]]
EphemeralWorkerCleaner = Callable[[EphemeralWorkerRecord], Awaitable[None]]

AUTH_NOT_EXISTED_SENTINEL = "__NO_PRIOR_AUTH_YAML__"


@dataclass
class RecoveryReport:
    was_dirty: bool = False
    restored_power_limits: dict[str, int] = field(default_factory=dict)
    resumed_configs: list[str] = field(default_factory=list)
    auth_restored: bool = False
    cleaned_leases: list[str] = field(default_factory=list)
    reaped_workers: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class RecoveryJournalManager:
    """Persists pre-mutation recovery state and replays it idempotently on daemon boot."""

    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace
        self._thread_lock = threading.Lock()
        self._replay_lock = asyncio.Lock()

    @property
    def _lock_path(self) -> Path:
        path = self.workspace.recovery_journal_json
        return path.parent / f".{path.name}.lock"

    @contextlib.contextmanager
    def _file_lock(self) -> Iterator[None]:
        lock_path = self._lock_path
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_RDWR
        fd = os.open(lock_path, flags, 0o600)
        try:
            if os.name == "posix":
                fcntl.flock(fd, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(fd, fcntl.LOCK_UN)
            else:  # pragma: no cover - Windows-only locking
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        finally:
            os.close(fd)

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        with self._thread_lock, self._file_lock():
            yield

    def _load_unlocked(self) -> RecoveryJournal:
        path = self.workspace.recovery_journal_json
        if not path.exists():
            return RecoveryJournal()
        return RecoveryJournal.model_validate(read_json(path))

    def _save_unlocked(self, journal: RecoveryJournal) -> None:
        journal.updated_at = utc_now_iso()
        atomic_write_json(
            self.workspace.recovery_journal_json,
            journal.model_dump(mode="json"),
        )

    def load(self) -> RecoveryJournal:
        with self._locked():
            return self._load_unlocked()

    def save(self, journal: RecoveryJournal) -> None:
        with self._locked():
            self._save_unlocked(journal)

    def record_power_baseline(self, pci_bus_id: str, watts: int) -> RecoveryJournal:
        """Record pre-mutation GPU wattage baseline (preserving first recorded baseline)."""
        norm_pci = normalize_pci_bus_id(pci_bus_id)
        with self._locked():
            journal = self._load_unlocked()
            if norm_pci not in journal.baseline_power_limits_w:
                journal.baseline_power_limits_w[norm_pci] = int(watts)
                self._save_unlocked(journal)
            return journal

    def clear_power_baseline(self, pci_bus_id: str | None = None) -> RecoveryJournal:
        with self._locked():
            journal = self._load_unlocked()
            if pci_bus_id is None:
                journal.baseline_power_limits_w.clear()
            else:
                journal.baseline_power_limits_w.pop(normalize_pci_bus_id(pci_bus_id), None)
            self._save_unlocked(journal)
            return journal

    def record_paused_configs(self, configs: list[str]) -> RecoveryJournal:
        with self._locked():
            journal = self._load_unlocked()
            if "*" in configs:
                journal.paused_configs = ["*"]
            elif "*" not in journal.paused_configs:
                merged = list(dict.fromkeys([*journal.paused_configs, *configs]))
                journal.paused_configs = merged
            self._save_unlocked(journal)
            return journal

    def clear_paused_configs(self, configs: list[str] | None = None) -> RecoveryJournal:
        with self._locked():
            journal = self._load_unlocked()
            if configs is None or "*" in configs:
                journal.paused_configs = []
            else:
                to_remove = set(configs)
                journal.paused_configs = [s for s in journal.paused_configs if s not in to_remove]
            self._save_unlocked(journal)
            return journal

    def record_auth_backup(
        self,
        backup_path: str | Path | None = None,
        *,
        prior_existed: bool = True,
    ) -> RecoveryJournal:
        with self._locked():
            journal = self._load_unlocked()
            if journal.auth_yaml_backup_path is None:
                if not prior_existed or backup_path is None:
                    journal.auth_yaml_backup_path = AUTH_NOT_EXISTED_SENTINEL
                else:
                    journal.auth_yaml_backup_path = str(backup_path)
                self._save_unlocked(journal)
            return journal

    def clear_auth_backup(self) -> RecoveryJournal:
        with self._locked():
            journal = self._load_unlocked()
            journal.auth_yaml_backup_path = None
            self._save_unlocked(journal)
            return journal

    def record_lease(self, lease: LeaseRecord) -> RecoveryJournal:
        with self._locked():
            journal = self._load_unlocked()
            journal.active_leases[lease.lease_id] = lease
            self._save_unlocked(journal)
            return journal

    def clear_lease(self, lease_id: str) -> RecoveryJournal:
        with self._locked():
            journal = self._load_unlocked()
            journal.active_leases.pop(lease_id, None)
            self._save_unlocked(journal)
            return journal

    def record_ephemeral_worker(self, record: EphemeralWorkerRecord | str, **kwargs: Any) -> RecoveryJournal:
        rec = record if isinstance(record, EphemeralWorkerRecord) else EphemeralWorkerRecord(worker_id=str(record), **kwargs)
        with self._locked():
            journal = self._load_unlocked()
            journal.ephemeral_workers[rec.worker_id] = rec
            self._save_unlocked(journal)
            return journal

    def clear_ephemeral_worker(self, worker_id: str) -> RecoveryJournal:
        with self._locked():
            journal = self._load_unlocked()
            journal.ephemeral_workers.pop(worker_id, None)
            self._save_unlocked(journal)
            return journal

    async def _default_ephemeral_cleaner(self, rec: EphemeralWorkerRecord) -> None:
        if rec.pid and rec.pid != os.getpid():
            if os.name == "posix":
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(rec.pid, 15)
            else:
                with contextlib.suppress(Exception):
                    import psutil

                    psutil.Process(rec.pid).terminate()

    async def replay(
        self,
        *,
        power_restorer: PowerRestorer | None = None,
        router_resumer: RouterResumer | None = None,
        auth_restorer: AuthRestorer | None = None,
        lease_cleaner: LeaseCleaner | None = None,
        ephemeral_worker_cleaner: EphemeralWorkerCleaner | None = None,
    ) -> RecoveryReport:
        """Idempotently replay all dirty journal entries on daemon startup.

        Entries are removed from the journal only after their corresponding
        rollback callback succeeds; failed entries remain for the next replay.
        """
        async with self._replay_lock:
            journal = self.load()
            report = RecoveryReport(was_dirty=journal.is_dirty())
            if not report.was_dirty:
                return report

            cleaned_lease_ids: list[str] = []
            reaped_worker_ids: list[str] = []
            auth_succeeded = False
            resumed_config_set: set[str] | None = None
            restored_power_keys: list[str] = []
            if journal.ephemeral_workers:
                cleaner = ephemeral_worker_cleaner or self._default_ephemeral_cleaner
                for wid, rec in list(journal.ephemeral_workers.items()):
                    try:
                        await cleaner(rec)
                        reaped_worker_ids.append(wid)
                        report.reaped_workers.append(wid)
                    except Exception as exc:
                        report.errors.append(f"ephemeral_worker:{wid}: {exc}")
            if power_restorer is not None:
                for pci_bus_id, watts in list(journal.baseline_power_limits_w.items()):
                    try:
                        await power_restorer(pci_bus_id, watts)
                        restored_power_keys.append(pci_bus_id)
                        report.restored_power_limits[pci_bus_id] = watts
                    except Exception as exc:
                        report.errors.append(f"power:{pci_bus_id}: {exc}")
            # Resume paused configs BEFORE restoring auth.yaml: resumer callers
            # (e.g. RouterClient) may authenticate with CHASSIS_ROUTER_ADMIN_TOKEN,
            # which is only valid in the lease-restricted auth.yaml.
            if journal.paused_configs and router_resumer is not None:
                try:
                    await router_resumer(list(journal.paused_configs))
                    resumed_config_set = set(journal.paused_configs)
                    report.resumed_configs = list(journal.paused_configs)
                except Exception as exc:
                    report.errors.append(f"router_resume: {exc}")
            if journal.auth_yaml_backup_path is not None and auth_restorer is not None:
                try:
                    await auth_restorer(Path(journal.auth_yaml_backup_path))
                    auth_succeeded = True
                    report.auth_restored = True
                except Exception as exc:
                    report.errors.append(f"auth_restore: {exc}")
            if lease_cleaner is not None:
                for lease_id, lease in list(journal.active_leases.items()):
                    try:
                        await lease_cleaner(lease)
                        cleaned_lease_ids.append(lease_id)
                        report.cleaned_leases.append(lease_id)
                    except Exception as exc:
                        report.errors.append(f"lease:{lease_id}: {exc}")

            with self._locked():
                current = self._load_unlocked()
                for wid in reaped_worker_ids:
                    current.ephemeral_workers.pop(wid, None)
                for lease_id in cleaned_lease_ids:
                    current.active_leases.pop(lease_id, None)
                if auth_succeeded:
                    current.auth_yaml_backup_path = None
                if resumed_config_set is not None:
                    if "*" in resumed_config_set:
                        current.paused_configs = []
                    else:
                        current.paused_configs = [
                            s for s in current.paused_configs if s not in resumed_config_set
                        ]
                for pci_bus_id in restored_power_keys:
                    current.baseline_power_limits_w.pop(pci_bus_id, None)
                self._save_unlocked(current)

            return report
