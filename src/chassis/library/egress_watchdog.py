"""EgressWatchdog: local logging HTTP/HTTPS CONNECT proxy with domain allowlist & audit logging.

Mediates outbound access for model/template downloads and networked plugins (e.g. ComfyUI).
Never used inside offline `bwrap --unshare-net` inference workers.
"""

from __future__ import annotations

import asyncio
import contextlib
import fnmatch
from collections import deque
from dataclasses import dataclass
from urllib.parse import urlparse

from chassis.core.models import utc_now_iso
from chassis.db.repos.audit_repo import AuditRepository


@dataclass
class EgressDecision:
    ts: str
    method: str
    host: str
    port: int
    allowed: bool
    reason: str


def is_host_allowed(host: str, allowlist: list[str]) -> bool:
    """Match a hostname case-insensitively against exact or wildcard glob patterns (`*.hf.co`)."""
    norm = host.strip().lower().rstrip(".")
    if not norm:
        return False
    for pattern in allowlist:
        pat = pattern.strip().lower().rstrip(".")
        if not pat:
            continue
        if norm == pat or fnmatch.fnmatch(norm, pat):
            return True
    return False


class EgressWatchdog:
    """Lightweight asyncio HTTP/CONNECT proxy enforcing domain allowlists and recording audit events."""

    def __init__(
        self,
        allowlist: list[str],
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        audit_repo: AuditRepository | None = None,
        actor: str = "egress_watchdog",
    ) -> None:
        self.allowlist = list(allowlist)
        self.host = host
        self.requested_port = int(port)
        self.bound_port: int | None = None
        self.audit_repo = audit_repo
        self.actor = actor
        self.recent_events: deque[EgressDecision] = deque(maxlen=200)
        self._server: asyncio.AbstractServer | None = None

    @property
    def proxy_url(self) -> str:
        if self.bound_port is None:
            raise RuntimeError("EgressWatchdog is not started")
        return f"http://{self.host}:{self.bound_port}"

    async def start(self) -> str:
        if self._server is not None:
            return self.proxy_url
        self._server = await asyncio.start_server(
            self._handle_client,
            host=self.host,
            port=self.requested_port,
        )
        sockets = self._server.sockets or []
        if sockets:
            self.bound_port = int(sockets[0].getsockname()[1])
        return self.proxy_url

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            with contextlib.suppress(Exception):
                await self._server.wait_closed()
            self._server = None
            self.bound_port = None

    async def _log_decision(self, method: str, host: str, port: int, allowed: bool, reason: str) -> None:
        decision = EgressDecision(
            ts=utc_now_iso(),
            method=method,
            host=host,
            port=port,
            allowed=allowed,
            reason=reason,
        )
        self.recent_events.append(decision)
        if self.audit_repo is not None:
            with contextlib.suppress(Exception):
                await self.audit_repo.record(
                    category="egress",
                    actor=self.actor,
                    action="egress_allowed" if allowed else "egress_blocked",
                    target=f"{host}:{port}",
                    details={"method": method, "reason": reason},
                )

    @staticmethod
    async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                chunk = await reader.read(8192)
                if not chunk:
                    break
                writer.write(chunk)
                await writer.drain()
        except (ConnectionResetError, BrokenPipeError, OSError, asyncio.CancelledError):
            pass
        finally:
            if writer.can_write_eof():
                with contextlib.suppress(OSError):
                    writer.write_eof()

    async def _send_forbidden(self, writer: asyncio.StreamWriter, host: str) -> None:
        body = f"EgressWatchdog blocked host: {host}\n".encode()
        resp = (
            b"HTTP/1.1 403 Forbidden\r\n"
            b"Content-Type: text/plain\r\n"
            b"X-Chassis-Egress-Blocked: true\r\n"
            + f"Content-Length: {len(body)}\r\n".encode()
            + b"Connection: close\r\n\r\n"
            + body
        )
        writer.write(resp)
        await writer.drain()

    async def _handle_client(
        self,
        client_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
    ) -> None:
        upstream_writer: asyncio.StreamWriter | None = None
        try:
            header_block = await asyncio.wait_for(client_reader.readuntil(b"\r\n\r\n"), timeout=10.0)
        except Exception:
            client_writer.close()
            with contextlib.suppress(Exception):
                await client_writer.wait_closed()
            return

        try:
            lines = header_block.decode("latin-1").split("\r\n")
            if not lines or len(lines[0].split()) < 3:
                return
            method, target, version = lines[0].split(" ", 2)
            method_upper = method.upper()

            if method_upper == "CONNECT":
                host_part, _, port_part = target.rpartition(":")
                target_host = host_part.strip("[]") if host_part else target
                target_port = int(port_part) if port_part.isdigit() else 443
                allowed = is_host_allowed(target_host, self.allowlist)
                await self._log_decision(
                    "CONNECT",
                    target_host,
                    target_port,
                    allowed,
                    "allowlist_match" if allowed else "host_not_allowlisted",
                )
                if not allowed:
                    await self._send_forbidden(client_writer, target_host)
                    return

                upstream_reader, upstream_writer = await asyncio.open_connection(target_host, target_port)
                client_writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                await client_writer.drain()
                await asyncio.gather(
                    self._pipe(client_reader, upstream_writer),
                    self._pipe(upstream_reader, client_writer),
                    return_exceptions=True,
                )
                return

            # Plain HTTP proxy request (absolute URI: `GET http://host:port/path HTTP/1.1`)
            parsed = urlparse(target)
            target_host = parsed.hostname or ""
            target_port = parsed.port or 80
            if not target_host:
                for hdr in lines[1:]:
                    if hdr.lower().startswith("host:"):
                        hval = hdr.split(":", 1)[1].strip()
                        if ":" in hval:
                            target_host, p_str = hval.rsplit(":", 1)
                            if p_str.isdigit():
                                target_port = int(p_str)
                        else:
                            target_host = hval
                        break

            allowed = is_host_allowed(target_host, self.allowlist)
            await self._log_decision(
                method_upper,
                target_host,
                target_port,
                allowed,
                "allowlist_match" if allowed else "host_not_allowlisted",
            )
            if not allowed:
                await self._send_forbidden(client_writer, target_host)
                return

            rel_path = parsed.path or "/"
            if parsed.query:
                rel_path = f"{rel_path}?{parsed.query}"

            filtered_headers = [
                h for h in lines[1:] if h and not h.lower().startswith("proxy-connection:")
            ]
            forwarded = (
                f"{method} {rel_path} {version}\r\n"
                + "\r\n".join(filtered_headers)
                + "\r\nConnection: close\r\n\r\n"
            ).encode("latin-1")

            upstream_reader, upstream_writer = await asyncio.open_connection(target_host, target_port)
            upstream_writer.write(forwarded)
            await upstream_writer.drain()
            await asyncio.gather(
                self._pipe(client_reader, upstream_writer),
                self._pipe(upstream_reader, client_writer),
                return_exceptions=True,
            )
        except Exception:
            with contextlib.suppress(Exception):
                client_writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
                await client_writer.drain()
        finally:
            if upstream_writer is not None:
                upstream_writer.close()
                with contextlib.suppress(Exception):
                    await upstream_writer.wait_closed()
            client_writer.close()
            with contextlib.suppress(Exception):
                await client_writer.wait_closed()
