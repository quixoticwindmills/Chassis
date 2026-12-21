"""aiosqlite WAL connection manager and forward SQL migration runner."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import aiosqlite

from chassis.core.models import utc_now_iso

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


class Database:
    """Manages the SQLite WAL store (`data/db/chassis.sqlite`) and schema migrations."""

    def __init__(self, db_path: Path, busy_timeout_ms: int = 5000) -> None:
        self.db_path = Path(db_path)
        self.busy_timeout_ms = busy_timeout_ms
        self._conn: aiosqlite.Connection | None = None
        self._write_lock = asyncio.Lock()

    async def open(self) -> None:
        if self._conn is not None:
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(self.db_path)
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode = WAL;")
        await conn.execute("PRAGMA foreign_keys = ON;")
        await conn.execute(f"PRAGMA busy_timeout = {int(self.busy_timeout_ms)};")
        await conn.execute("PRAGMA synchronous = NORMAL;")
        await conn.commit()
        self._conn = conn

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def __aenter__(self) -> Database:
        await self.open()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database is not open; call `await db.open()` first.")
        return self._conn

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[aiosqlite.Connection]:
        """Serialize write transactions to avoid interleaving on the shared connection."""
        async with self._write_lock:
            conn = self.conn
            try:
                yield conn
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise

    async def _applied_versions(self) -> set[int]:
        cur = await self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
        )
        row = await cur.fetchone()
        await cur.close()
        if row is None:
            return set()
        cur = await self.conn.execute("SELECT version FROM schema_migrations")
        rows = await cur.fetchall()
        await cur.close()
        return {int(r["version"]) for r in rows}

    async def migrate(self, migrations_dir: Path = MIGRATIONS_DIR) -> list[int]:
        """Apply all unapplied forward SQL migrations in ascending numeric order."""
        await self.open()
        applied = await self._applied_versions()
        newly_applied: list[int] = []

        migration_files = sorted(migrations_dir.glob("*.sql"))
        for sql_file in migration_files:
            prefix = sql_file.stem.split("_", 1)[0]
            version = int(prefix)
            if version in applied:
                continue
            sql_text = sql_file.read_text(encoding="utf-8")
            async with self._write_lock:
                await self.conn.executescript(sql_text)
                await self.conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (version, utc_now_iso()),
                )
                await self.conn.commit()
            newly_applied.append(version)

        return newly_applied

    async def journal_mode(self) -> str:
        cur = await self.conn.execute("PRAGMA journal_mode;")
        row = await cur.fetchone()
        await cur.close()
        return str(row[0]).lower() if row else ""
