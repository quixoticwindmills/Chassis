"""Unit tests for SQLite concurrency, corrupt slot isolation, and recovery journal safety."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import aiosqlite
import pytest

from chassis.core.config_store import ConfigStore
from chassis.core.models import LeaseRecord, RunConfig
from chassis.core.recovery import AUTH_NOT_EXISTED_SENTINEL, RecoveryJournalManager
from chassis.core.workspace import Workspace
from chassis.db.engine import Database, _split_sql_statements


@pytest.mark.asyncio
async def test_concurrent_db_open_is_idempotent_and_close_cleans_both(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "db" / "chassis.sqlite"
    db = Database(db_path)

    await asyncio.gather(*(db.open() for _ in range(12)))
    assert db._write_conn is not None
    assert db._read_conn is not None
    assert db._write_conn is not db._read_conn
    assert db.conn is db.read_conn
    assert await db.journal_mode() == "wal"

    # Calling open again returns the exact same connections
    write_conn = db.write_conn
    read_conn = db.read_conn
    await db.open()
    assert db.write_conn is write_conn
    assert db.read_conn is read_conn

    await db.close()
    assert db._write_conn is None
    assert db._read_conn is None
    with pytest.raises(RuntimeError):
        _ = db.conn
    with pytest.raises(RuntimeError):
        _ = db.write_conn


@pytest.mark.asyncio
async def test_concurrent_writes_and_reads_do_not_interleave(tmp_path: Path) -> None:
    db_path = tmp_path / "chassis.sqlite"
    async with Database(db_path) as db:
        await db.migrate()

        # Verify read connection cannot see uncommitted rows from an active write transaction
        entered_tx = asyncio.Event()
        release_tx = asyncio.Event()

        async def _writer_holding_tx() -> None:
            async with db.transaction() as conn:
                await conn.execute(
                    "INSERT INTO audit_events (ts, category, actor, action, details_json) "
                    "VALUES (?, ?, ?, ?, ?)",
                    ("2026-12-26T00:00:00Z", "test", "daemon", "uncommitted_probe", "{}"),
                )
                entered_tx.set()
                await release_tx.wait()

        writer_task = asyncio.create_task(_writer_holding_tx())
        await entered_tx.wait()

        # Concurrent SELECT on db.conn must NOT see the uncommitted row
        cur = await db.conn.execute(
            "SELECT COUNT(*) AS cnt FROM audit_events WHERE action = 'uncommitted_probe'"
        )
        row = await cur.fetchone()
        await cur.close()
        assert row is not None and int(row["cnt"]) == 0

        release_tx.set()
        await writer_task

        # After commit, read connection sees the row
        cur = await db.conn.execute(
            "SELECT COUNT(*) AS cnt FROM audit_events WHERE action = 'uncommitted_probe'"
        )
        row = await cur.fetchone()
        await cur.close()
        assert row is not None and int(row["cnt"]) == 1

        # High-concurrency stress: simultaneous writers and readers without OperationalError
        async def _write_batch(idx: int) -> None:
            async with db.transaction() as conn:
                await conn.execute(
                    "INSERT INTO audit_events (ts, category, actor, action, details_json) "
                    "VALUES (?, ?, ?, ?, ?)",
                    ("2026-12-26T00:00:01Z", "stress", "daemon", f"write_{idx}", "{}"),
                )

        async def _read_count() -> int:
            c = await db.conn.execute(
                "SELECT COUNT(*) AS cnt FROM audit_events WHERE category = 'stress'"
            )
            r = await c.fetchone()
            await c.close()
            return int(r["cnt"]) if r is not None else 0

        tasks = []
        for i in range(40):
            tasks.append(asyncio.create_task(_write_batch(i)))
            tasks.append(asyncio.create_task(_read_count()))
        await asyncio.gather(*tasks)

        assert await _read_count() == 40


@pytest.mark.asyncio
async def test_migration_rolls_back_atomically_on_error(tmp_path: Path) -> None:
    mig_dir = tmp_path / "migrations"
    mig_dir.mkdir()
    (mig_dir / "0001_init.sql").write_text(
        "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);\n"
        "CREATE TABLE ok_table (id INTEGER PRIMARY KEY);\n",
        encoding="utf-8",
    )
    (mig_dir / "0002_bad.sql").write_text(
        "CREATE TABLE should_rollback (id INTEGER PRIMARY KEY);\n"
        "THIS IS NOT VALID SQL;\n",
        encoding="utf-8",
    )

    async with Database(tmp_path / "mig.sqlite") as db:
        with pytest.raises(aiosqlite.OperationalError):
            await db.migrate(migrations_dir=mig_dir)

        # Verify migration 2 rolled back completely and was not recorded
        cur = await db.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='should_rollback'"
        )
        assert await cur.fetchone() is None
        await cur.close()

        cur = await db.conn.execute("SELECT version FROM schema_migrations")
        versions = [int(r["version"]) for r in await cur.fetchall()]
        await cur.close()
        assert versions == [1]


def test_split_sql_statements_handles_quotes_and_comments() -> None:
    sql = """
    -- Leading comment; not a separator
    CREATE TABLE t (
        id INTEGER PRIMARY KEY,
        note TEXT DEFAULT 'semi;colon'
    );
    /* Block comment
       with ; semicolon */
    INSERT INTO t (id, note) VALUES (1, 'a''b;c');
    """
    stmts = _split_sql_statements(sql)
    assert len(stmts) == 2
    assert stmts[0].startswith("CREATE TABLE t")
    assert "'semi;colon'" in stmts[0]
    assert stmts[1].startswith("INSERT INTO t")
    assert "'a''b;c'" in stmts[1]


def test_list_slots_isolates_corrupt_yaml_and_resets_map(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)

    good = RunConfig(
        config_id="good-slot",
        artifact_id="sha256:abc",
        engine_component="llama.cpp:baseline",
    )
    store.save_config(good)

    bad_yaml = ws.configs_dir / "bad_syntax.yaml"
    bad_yaml.write_text("config_id: [unclosed\n", encoding="utf-8")

    bad_schema = ws.configs_dir / "bad_schema.yaml"
    bad_schema.write_text("config_id: invalid..id\nartifact_id: sha256:def\n", encoding="utf-8")

    configs = store.list_configs()
    assert [s.config_id for s in configs] == ["good-slot"]
    assert set(store.corrupt_configs.keys()) == {"bad_syntax.yaml", "bad_schema.yaml"}
    assert store.corrupt_configs["bad_syntax.yaml"]
    assert store.corrupt_configs["bad_schema.yaml"]

    # Fixing/removing corrupt files clears corrupt_configs on next list_configs()
    bad_yaml.unlink()
    bad_schema.unlink()
    slots_after = store.list_configs()
    assert [s.config_id for s in slots_after] == ["good-slot"]
    assert store.corrupt_configs == {}


@pytest.mark.asyncio
async def test_recovery_replay_retains_failed_entries_until_success(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    mgr = RecoveryJournalManager(ws)

    mgr.record_power_baseline("0000:01:00.0", 300)
    mgr.record_paused_configs(["slot-1"])
    mgr.record_auth_backup(prior_existed=False)
    mgr.record_lease(
        LeaseRecord(
            lease_id="lease-fail",
            mode="router_exclusive",
            owner="plugin:test",
            expires_at="2026-12-26T12:00:00Z",
        )
    )

    seen_auth_paths: list[str] = []

    async def _fail_power(_pci: str, _watts: int) -> None:
        raise RuntimeError("nvml busy")

    async def _fail_resume(_slots: list[str]) -> None:
        raise RuntimeError("router unreachable")

    async def _fail_auth(path: Path) -> None:
        seen_auth_paths.append(str(path))
        raise RuntimeError("disk readonly")

    async def _fail_lease(_lease: LeaseRecord) -> None:
        raise RuntimeError("cleanup failed")

    report1 = await mgr.replay(
        power_restorer=_fail_power,
        router_resumer=_fail_resume,
        auth_restorer=_fail_auth,
        lease_cleaner=_fail_lease,
    )
    assert report1.was_dirty is True
    assert len(report1.errors) == 4
    assert seen_auth_paths == [AUTH_NOT_EXISTED_SENTINEL]

    # Every failed entry must still be present in the journal for retry
    after_fail = mgr.load()
    assert after_fail.baseline_power_limits_w == {"0000:01:00.0": 300}
    assert after_fail.paused_configs == ["slot-1"]
    assert after_fail.auth_yaml_backup_path == AUTH_NOT_EXISTED_SENTINEL
    assert "lease-fail" in after_fail.active_leases

    # Succeeding replay clears all entries
    async def _ok_power(_pci: str, _watts: int) -> None:
        return None

    async def _ok_resume(_slots: list[str]) -> None:
        return None

    async def _ok_auth(path: Path) -> None:
        seen_auth_paths.append(str(path))

    async def _ok_lease(_lease: LeaseRecord) -> None:
        return None

    report2 = await mgr.replay(
        power_restorer=_ok_power,
        router_resumer=_ok_resume,
        auth_restorer=_ok_auth,
        lease_cleaner=_ok_lease,
    )
    assert report2.was_dirty is True
    assert report2.errors == []
    assert report2.restored_power_limits == {"0000:01:00.0": 300}
    assert report2.resumed_configs == ["slot-1"]
    assert report2.auth_restored is True
    assert report2.cleaned_leases == ["lease-fail"]
    assert mgr.load().is_dirty() is False


def test_recovery_journal_thread_safe_concurrent_updates(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    mgr = RecoveryJournalManager(ws)

    def _record(idx: int) -> None:
        mgr.record_power_baseline(f"0000:{idx:02x}:00.0", 200 + idx)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_record, range(16)))

    journal = mgr.load()
    assert len(journal.baseline_power_limits_w) == 16
    for idx in range(16):
        assert journal.baseline_power_limits_w[f"0000:{idx:02x}:00.0"] == 200 + idx
