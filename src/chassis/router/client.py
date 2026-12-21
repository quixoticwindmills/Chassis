"""Async HTTP admin client and persistent `/api/events` SSE subscriber for llama-swap."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

import httpx

logger = logging.getLogger(__name__)


@dataclass
class RouterEvent:
    event_type: str
    data: dict[str, Any]


@dataclass
class RouterLiveState:
    connected: bool = False
    model_states: dict[str, str] = field(default_factory=dict)
    in_flight_requests: int = 0
    in_flight_by_model: dict[str, int] = field(default_factory=dict)
    paused_all: bool = False
    paused_models: set[str] = field(default_factory=set)
    active_profile: str | None = None
    recent_stats: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=50))

    def to_dict(self) -> dict[str, Any]:
        return {
            "connected": self.connected,
            "model_states": dict(self.model_states),
            "in_flight_requests": self.in_flight_requests,
            "in_flight_by_model": dict(self.in_flight_by_model),
            "paused_all": self.paused_all,
            "paused_models": sorted(self.paused_models),
            "active_profile": self.active_profile,
            "recent_stats": list(self.recent_stats),
        }


EventCallback = Callable[[RouterEvent], Awaitable[None]]
IdleCallback = Callable[[], Awaitable[None]]


class RouterClient:
    """Communicates with the decoupled llama-swap HTTP admin API and `/api/events` SSE stream."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        *,
        api_key: str | None = None,
        timeout_s: float = 10.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.state = RouterLiveState()
        self._stop_event = asyncio.Event()
        self._sse_task: asyncio.Task[None] | None = None
        self._on_event: EventCallback | None = None
        self._on_idle: IdleCallback | None = None

    def _headers(self) -> dict[str, str]:
        if self.api_key:
            return {"Authorization": f"Bearer {self.api_key}"}
        return {}

    def _make_client(self, timeout: float | None = None) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            headers=self._headers(),
            timeout=timeout if timeout is not None else self.timeout_s,
        )

    # ------------------------------------------------------------------
    # Admin & Control API
    # ------------------------------------------------------------------
    async def health(self) -> bool:
        """Return True only when router is reachable AND authenticated (HTTP 200)."""
        try:
            async with self._make_client(timeout=2.0) as client:
                resp = await client.get("/v1/models")
                return resp.status_code == 200
        except Exception:
            return False

    async def list_models(self) -> dict[str, Any]:
        async with self._make_client() as client:
            resp = await client.get("/v1/models")
            resp.raise_for_status()
            return resp.json()

    async def running_models(self) -> dict[str, Any]:
        async with self._make_client() as client:
            resp = await client.get("/running")
            resp.raise_for_status()
            return resp.json()

    async def pause_all(self) -> None:
        async with self._make_client() as client:
            resp = await client.post("/api/models/pause")
            resp.raise_for_status()
        self.state.paused_all = True

    async def pause_slot(self, slot_id: str) -> None:
        encoded = quote(slot_id, safe="")
        async with self._make_client() as client:
            resp = await client.post(f"/api/models/pause/{encoded}")
            resp.raise_for_status()
        self.state.paused_models.add(slot_id)

    async def resume_all(self) -> None:
        async with self._make_client() as client:
            resp = await client.post("/api/models/resume")
            resp.raise_for_status()
        self.state.paused_all = False
        self.state.paused_models.clear()

    async def resume_slot(self, slot_id: str) -> None:
        encoded = quote(slot_id, safe="")
        async with self._make_client() as client:
            resp = await client.post(f"/api/models/resume/{encoded}")
            resp.raise_for_status()
        self.state.paused_models.discard(slot_id)

    async def unload_all(self) -> None:
        async with self._make_client() as client:
            resp = await client.post("/api/models/unload")
            resp.raise_for_status()

    async def unload_slot(self, slot_id: str) -> None:
        encoded = quote(slot_id, safe="")
        async with self._make_client() as client:
            resp = await client.post(f"/api/models/unload/{encoded}")
            resp.raise_for_status()

    async def set_active_profile(self, profile_name: str) -> dict[str, Any]:
        async with self._make_client() as client:
            resp = await client.put("/api/profiles/active", json={"name": profile_name})
            resp.raise_for_status()
            self.state.active_profile = profile_name
            return resp.json() if resp.content else {"active": profile_name}

    # ------------------------------------------------------------------
    # Persistent `/api/events` SSE Subscriber
    # ------------------------------------------------------------------
    async def process_sse_payload(self, event_name: str | None, data_str: str) -> RouterEvent | None:
        """Parse one SSE event frame, mutate `self.state`, and invoke callbacks."""
        data_str = data_str.strip()
        if not data_str:
            return None
        try:
            payload = json.loads(data_str)
            if not isinstance(payload, dict):
                payload = {"value": payload}
        except json.JSONDecodeError:
            payload = {"raw": data_str}

        ev_type = str(payload.get("type") or event_name or "message")
        event_data = payload.get("data") if isinstance(payload.get("data"), dict) else payload

        if ev_type in ("ProcessStateChange", "modelStatus"):
            # Handle single model update or list of model status items
            if isinstance(payload.get("data"), list):
                for item in payload["data"]:
                    if isinstance(item, dict) and "id" in item and "state" in item:
                        self.state.model_states[str(item["id"])] = str(item["state"])
            else:
                model_id = event_data.get("model") or event_data.get("id")
                state = event_data.get("state") or event_data.get("status")
                if model_id is not None and state is not None:
                    self.state.model_states[str(model_id)] = str(state)

        elif ev_type == "InFlightRequests":
            if "total" in event_data:
                self.state.in_flight_requests = max(0, int(event_data["total"]))
            elif "count" in event_data:
                self.state.in_flight_requests = max(0, int(event_data["count"]))
            if isinstance(event_data.get("by_model"), dict):
                self.state.in_flight_by_model = {
                    str(k): int(v) for k, v in event_data["by_model"].items()
                }
                if "total" not in event_data and "count" not in event_data:
                    self.state.in_flight_requests = sum(self.state.in_flight_by_model.values())

        elif ev_type in ("ChatCompletionStats", "metrics"):
            self.state.recent_stats.append(event_data)

        elif ev_type == "ProfileChange" and (name := event_data.get("name")):
            self.state.active_profile = str(name)

        event = RouterEvent(event_type=ev_type, data=event_data)

        if self._on_event is not None:
            try:
                await self._on_event(event)
            except Exception:
                logger.exception("RouterClient on_event callback failed for %s", ev_type)

        # Fire on_idle whenever InFlightRequests reports 0 (handles both >0->0 transitions AND
        # initial-connect idle snapshots when a pending config survived daemon restart).
        if ev_type == "InFlightRequests" and self.state.in_flight_requests == 0 and self._on_idle is not None:
            try:
                await self._on_idle()
            except Exception:
                logger.exception("RouterClient on_idle callback failed")

        return event

    async def _sse_loop(self) -> None:
        backoff_s = 0.25
        while not self._stop_event.is_set():
            try:
                timeout = httpx.Timeout(connect=3.0, read=None, write=5.0, pool=5.0)
                async with self._make_client(timeout=timeout) as client, client.stream(
                    "GET", "/api/events"
                ) as resp:
                    if resp.status_code != 200:
                        self.state.connected = False
                        raise RuntimeError(f"/api/events returned HTTP {resp.status_code}")
                    self.state.connected = True
                    backoff_s = 0.25

                    current_event: str | None = None
                    data_lines: list[str] = []

                    async for line in resp.aiter_lines():
                        if self._stop_event.is_set():
                            break
                        if line == "":
                            if data_lines:
                                await self.process_sse_payload(current_event, "\n".join(data_lines))
                            current_event = None
                            data_lines = []
                            continue
                        if line.startswith(":"):
                            continue
                        if line.startswith("event:"):
                            current_event = line[6:].strip()
                        elif line.startswith("data:"):
                            data_lines.append(line[5:].lstrip())
            except asyncio.CancelledError:
                self.state.connected = False
                raise
            except Exception:
                self.state.connected = False
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._stop_event.wait(), timeout=backoff_s)
                backoff_s = min(5.0, backoff_s * 2.0)

    def start_event_stream(
        self,
        *,
        on_event: EventCallback | None = None,
        on_idle: IdleCallback | None = None,
    ) -> None:
        self._on_event = on_event
        self._on_idle = on_idle
        self._stop_event.clear()
        if self._sse_task is None or self._sse_task.done():
            self._sse_task = asyncio.create_task(self._sse_loop(), name="chassis-router-sse")

    async def stop_event_stream(self) -> None:
        self._stop_event.set()
        if self._sse_task is not None:
            self._sse_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._sse_task
            self._sse_task = None
        self.state.connected = False
