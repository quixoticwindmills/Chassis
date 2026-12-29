"""Unit tests for chmod-0600 secrets storage and crash-recovery journal replay."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from chassis.core.models import LeaseRecord
from chassis.core.recovery import RecoveryJournalManager
from chassis.core.secrets import SecretsStore, hash_api_key
from chassis.core.workspace import Workspace


def test_secrets_env_and_auth_yaml_permissions_and_hashing(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    secrets = SecretsStore(ws)

    secrets.set_secret("HF_TOKEN", "hf_test_secret_123")
    assert secrets.get_secret("HF_TOKEN") == "hf_test_secret_123"
    if os.name == "posix":
        assert (ws.secrets_env.stat().st_mode & 0o777) == 0o600

    plaintext, hashed = secrets.add_router_api_key()
    assert hashed.startswith("sha256:")
    assert hashed == hash_api_key(plaintext)
    assert secrets.verify_router_api_key(plaintext) is True
    assert secrets.verify_router_api_key("wrong-key") is False
    # Plaintext key must never appear on disk in auth.yaml
    assert plaintext not in ws.auth_yaml.read_text(encoding="utf-8")
    if os.name == "posix":
        assert (ws.auth_yaml.stat().st_mode & 0o777) == 0o600

    # Backup and restore roundtrip (used by router_exclusive leases)
    backup = secrets.backup_auth_yaml()
    assert backup is not None
    temp_plain, _ = secrets.add_router_api_key("chs_lease_only_key")
    secrets.write_auth_keys([hash_api_key(temp_plain)])
    assert secrets.verify_router_api_key(plaintext) is False

    assert secrets.restore_auth_yaml(backup) is True
    assert secrets.verify_router_api_key(plaintext) is True
    assert not backup.exists()


@pytest.mark.asyncio
async def test_recovery_journal_boot_replay_is_idempotent(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    secrets = SecretsStore(ws)
    original_key, _ = secrets.add_router_api_key("chs_original")
    backup_path = secrets.backup_auth_yaml()
    assert backup_path is not None
    # Simulate lease overwriting auth.yaml with scoped key
    secrets.write_auth_keys([hash_api_key("chs_scoped")])

    mgr = RecoveryJournalManager(ws)
    # First baseline recorded wins (preserves true pre-mutation wattage)
    mgr.record_power_baseline("00000000:0A:00.0", 350)
    mgr.record_power_baseline("0000:0a:00.0", 250)
    mgr.record_paused_configs(["slot-a", "slot-b"])
    mgr.record_auth_backup(backup_path)
    mgr.record_lease(
        LeaseRecord(
            lease_id="lease-1",
            mode="router_exclusive",
            owner="plugin:chariot",
            target_config_id="slot-a",
            target_pools=["gpu0"],
            expires_at="2026-12-21T12:00:00Z",
            scoped_auth_active=True,
        )
    )

    restored_power: dict[str, int] = {}
    resumed_configs: list[str] = []
    cleaned_leases: list[str] = []

    async def _restore_power(pci: str, watts: int) -> None:
        restored_power[pci] = watts

    async def _resume_router(configs: list[str]) -> None:
        resumed_configs.extend(configs)

    async def _restore_auth(path: Path) -> None:
        assert secrets.restore_auth_yaml(path) is True

    async def _clean_lease(lease: LeaseRecord) -> None:
        cleaned_leases.append(lease.lease_id)

    report = await mgr.replay(
        power_restorer=_restore_power,
        router_resumer=_resume_router,
        auth_restorer=_restore_auth,
        lease_cleaner=_clean_lease,
    )
    assert report.was_dirty is True
    assert report.errors == []
    assert restored_power == {"0000:0a:00.0": 350}
    assert resumed_configs == ["slot-a", "slot-b"]
    assert report.auth_restored is True
    assert cleaned_leases == ["lease-1"]
    assert secrets.verify_router_api_key(original_key) is True

    # Second replay must be a clean no-op
    report2 = await mgr.replay()
    assert report2.was_dirty is False
    assert mgr.load().is_dirty() is False
