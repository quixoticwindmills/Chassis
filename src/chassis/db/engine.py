"""aiosqlite WAL connection manager and forward SQL migration runner."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import aiosqlite

from chassis.core.models import utc_now_iso

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


def _split_sql_statements(sql_text: str) -> list[str]:
    """Split a SQL script into individual statements, respecting quotes and comments."""
    statements: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(sql_text)
    in_single = False
    in_double = False
    in_line_comment = False
    in_block_comment = False

    while i < n:
        ch = sql_text[i]
        nxt = sql_text[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                buf.append(ch)
            i += 1
            continue

        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue

        if in_single:
            buf.append(ch)
            if ch == "'":
                if nxt == "'":
                    buf.append(nxt)
                    i += 2
                    continue
                in_single = False
            i += 1
            continue

        if in_double:
            buf.append(ch)
            if ch == '"':
                if nxt == '"':
                    buf.append(nxt)
                    i += 2
                    continue
                in_double = False
            i += 1
            continue

        if ch == "-" and nxt == "-":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch == "'":
            in_single = True
            buf.append(ch)
            i += 1
            continue
        if ch == '"':
            in_double = True
            buf.append(ch)
            i += 1
            continue
        if ch == ";":
            stmt = "".join(buf).strip()
            if stmt:
                statements.append(stmt)
            buf = []
            i += 1
            continue

        buf.append(ch)
        i += 1

    tail = "".join(buf).strip()
    if tail:
        statements.append(tail)
    return statements


class Database:
    """Manages the SQLite WAL store (`data/db/chassis.sqlite`) and schema migrations.

    Uses a serialized write connection (guarded by `_write_lock`) and a separate
    read-only connection so concurrent `SELECT` queries never interleave inside
    an uncommitted write transaction.
    """

    def __init__(self, db_path: Path, busy_timeout_ms: int = 5000) -> None:
        self.db_path = Path(db_path)
        self.busy_timeout_ms = busy_timeout_ms
        self._write_conn: aiosqlite.Connection | None = None
        self._read_conn: aiosqlite.Connection | None = None
        self._write_lock = asyncio.Lock()
        self._init_lock = asyncio.Lock()

    async def open(self) -> None:
        if self._write_conn is not None and self._read_conn is not None:
            return
        async with self._init_lock:
            if self._write_conn is not None and self._read_conn is not None:
                return
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            write_conn: aiosqlite.Connection | None = None
            read_conn: aiosqlite.Connection | None = None
            try:
                if self._write_conn is None:
                    write_conn = await aiosqlite.connect(self.db_path)
                    write_conn.row_factory = aiosqlite.Row
                    await write_conn.execute("PRAGMA journal_mode = WAL;")
                    await write_conn.execute("PRAGMA foreign_keys = ON;")
                    await write_conn.execute(f"PRAGMA busy_timeout = {int(self.busy_timeout_ms)};")
                    await write_conn.execute("PRAGMA synchronous = NORMAL;")
                    await write_conn.commit()
                    self._write_conn = write_conn
                if self._read_conn is None:
                    read_conn = await aiosqlite.connect(self.db_path)
                    read_conn.row_factory = aiosqlite.Row
                    await read_conn.execute("PRAGMA foreign_keys = ON;")
                    await read_conn.execute(f"PRAGMA busy_timeout = {int(self.busy_timeout_ms)};")
                    await read_conn.execute("PRAGMA query_only = ON;")
                    self._read_conn = read_conn
            except Exception:
                if read_conn is not None:
                    await read_conn.close()
                    self._read_conn = None
                if write_conn is not None:
                    await write_conn.close()
                    self._write_conn = None
                raise

    async def close(self) -> None:
        async with self._init_lock:
            if self._read_conn is not None:
                await self._read_conn.close()
                self._read_conn = None
            if self._write_conn is not None:
                await self._write_conn.close()
                self._write_conn = None

    async def __aenter__(self) -> Database:
        await self.open()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    @property
    def conn(self) -> aiosqlite.Connection:
        """Read-only connection for concurrent SELECT queries."""
        return self.read_conn

    @property
    def read_conn(self) -> aiosqlite.Connection:
        if self._read_conn is None:
            raise RuntimeError("Database is not open; call `await db.open()` first.")
        return self._read_conn

    @property
    def write_conn(self) -> aiosqlite.Connection:
        if self._write_conn is None:
            raise RuntimeError("Database is not open; call `await db.open()` first.")
        return self._write_conn

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[aiosqlite.Connection]:
        """Serialize write transactions on the dedicated write connection."""
        async with self._write_lock:
            conn = self.write_conn
            try:
                yield conn
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise

    async def _applied_versions(self) -> set[int]:
        cur = await self.read_conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
        )
        row = await cur.fetchone()
        await cur.close()
        if row is None:
            return set()
        cur = await self.read_conn.execute("SELECT version FROM schema_migrations")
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
            statements = _split_sql_statements(sql_text)
            pragmas = [s for s in statements if s.lstrip().upper().startswith("PRAGMA")]
            transactional = [s for s in statements if not s.lstrip().upper().startswith("PRAGMA")]

            async with self._write_lock:
                conn = self.write_conn
                if conn.in_transaction:
                    await conn.commit()
                for pragma in pragmas:
                    await conn.execute(pragma)
                if conn.in_transaction:
                    await conn.commit()
                await conn.execute("BEGIN IMMEDIATE")
                try:
                    for stmt in transactional:
                        await conn.execute(stmt)
                    await conn.execute(
                        "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                        (version, utc_now_iso()),
                    )
                    await conn.execute("COMMIT")
                except Exception:
                    if conn.in_transaction:
                        await conn.execute("ROLLBACK")
                    raise
            newly_applied.append(version)

        return newly_applied

    async def journal_mode(self) -> str:
        cur = await self.read_conn.execute("PRAGMA journal_mode;")
        row = await cur.fetchone()
        await cur.close()
        return str(row[0]).lower() if row else ""
