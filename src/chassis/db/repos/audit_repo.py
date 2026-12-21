"""Repository for audit_events logging and querying."""

from __future__ import annotations

import json
from typing import Any

from chassis.core.models import utc_now_iso
from chassis.db.engine import Database


class AuditRepository:
    """Records and queries operational, security, drift, and egress audit events."""

    def __init__(self, db: Database) -> None:
        self.db = db

    async def record(
        self,
        *,
        category: str,
        actor: str,
        action: str,
        target: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> int:
        ts = utc_now_iso()
        details_json = json.dumps(details or {})
        async with self.db.transaction() as conn:
            cur = await conn.execute(
                """
                INSERT INTO audit_events (ts, category, actor, action, target, details_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (ts, category, actor, action, target, details_json),
            )
            event_id = int(cur.lastrowid or 0)
            await cur.close()
        return event_id

    async def list_events(
        self,
        *,
        category: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        if category is not None:
            cur = await self.db.conn.execute(
                "SELECT * FROM audit_events WHERE category = ? ORDER BY id DESC LIMIT ?",
                (category, int(limit)),
            )
        else:
            cur = await self.db.conn.execute(
                "SELECT * FROM audit_events ORDER BY id DESC LIMIT ?",
                (int(limit),),
            )
        rows = await cur.fetchall()
        await cur.close()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["details"] = json.loads(item["details_json"])
            except Exception:
                item["details"] = {}
            result.append(item)
        return result
