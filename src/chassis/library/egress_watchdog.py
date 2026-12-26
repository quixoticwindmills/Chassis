"""EgressWatchdog: local logging HTTP/HTTPS CONNECT proxy with domain allowlist & audit logging.

Mediates outbound access for model/template downloads and networked plugins (e.g. ComfyUI).
Never used inside offline `bwrap --unshare-net` inference workers.
"""

from __future__ import annotations

import asyncio
import contextlib
import fnmatch
import ipaddress
import socket
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from urllib.parse import urlsplit

from chassis.core.models import utc_now_iso
from chassis.db.repos.audit_repo import AuditRepository

DEFAULT_ALLOWED_CONNECT_PORTS: frozenset[int] = frozenset({443})
DEFAULT_CONNECT_TIMEOUT_S = 15.0
DEFAULT_IDLE_TIMEOUT_S = 120.0
_STRIP_PROXY_HEADERS = ("proxy-connection:", "proxy-authorization:", "connection:")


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


def _parse_authority(authority: str, default_port: int) -> tuple[str, int]:
    """Parse an RFC 3986 host[:port] authority (including IPv6 literals like `[2001:db8::1]:443`)."""
    raw = authority.strip()
    if not raw:
        return "", default_port
    parsed = urlsplit(f"//{raw}")
    host = parsed.hostname or ""
    try:
        port = parsed.port if parsed.port is not None else default_port
    except ValueError as exc:
        raise ValueError(f"Invalid port in authority: {authority!r}") from exc
    if port < 1 or port > 65535:
        raise ValueError(f"Port out of range in authority: {authority!r}")
    return host, port


def _is_ip_globally_routable(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True only if the IP address is globally routable (not private/loopback/link-local/etc.)."""
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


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
        allowed_ports: set[int] | frozenset[int] | None = None,
        allowed_http_ports: set[int] | frozenset[int] | None = None,
        allow_private_ips: bool = False,
        connect_timeout_s: float = DEFAULT_CONNECT_TIMEOUT_S,
        idle_timeout_s: float = DEFAULT_IDLE_TIMEOUT_S,
    ) -> None:
        self.allowlist = list(allowlist)
        self.host = host
        self.requested_port = int(port)
        self.bound_port: int | None = None
        self.audit_repo = audit_repo
        self.actor = actor
        self.allowed_ports: frozenset[int] = (
            frozenset(allowed_ports) if allowed_ports is not None else DEFAULT_ALLOWED_CONNECT_PORTS
        )
        self.allowed_http_ports: frozenset[int] | None = (
            frozenset(allowed_http_ports) if allowed_http_ports is not None else None
        )
        self.allow_private_ips = bool(allow_private_ips)
        self.connect_timeout_s = float(connect_timeout_s)
        self.idle_timeout_s = float(idle_timeout_s)
        self.recent_events: deque[EgressDecision] = deque(maxlen=200)
        self._server: asyncio.AbstractServer | None = None
        self._client_tasks: set[asyncio.Task[None]] = set()
        self._temp_allowlist_counts: dict[str, int] = {}

    @property
    def effective_allowlist(self) -> list[str]:
        if not self._temp_allowlist_counts:
            return self.allowlist
        return [*self.allowlist, *self._temp_allowlist_counts.keys()]

    @contextlib.contextmanager
    def temporary_allowlist(self, hosts: Iterable[str]) -> Iterator[None]:
        """Reference-counted temporary allowlist extension (e.g. during engine provisioning)."""
        added: list[str] = []
        for raw in hosts:
            host = raw.strip().lower()
            if not host:
                continue
            self._temp_allowlist_counts[host] = self._temp_allowlist_counts.get(host, 0) + 1
            added.append(host)
        try:
            yield
        finally:
            for host in added:
                remaining = self._temp_allowlist_counts.get(host, 0) - 1
                if remaining <= 0:
                    self._temp_allowlist_counts.pop(host, None)
                else:
                    self._temp_allowlist_counts[host] = remaining

    def _is_http_port_allowed(self, port: int) -> bool:
        if self.allowed_http_ports is not None:
            return port in self.allowed_http_ports
        if self.allow_private_ips:
            return 1 <= port <= 65535
        return port in (self.allowed_ports | {80})

    @property
    def proxy_url(self) -> str:
        if self.bound_port is None:
            raise RuntimeError("EgressWatchdog is not started")
        return f"http://{self.host}:{self.bound_port}"

    def _dispatch_client(
        self,
        client_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
    ) -> None:
        task = asyncio.create_task(self._handle_client(client_reader, client_writer))
        self._client_tasks.add(task)
        task.add_done_callback(self._client_tasks.discard)

    async def start(self) -> str:
        if self._server is not None:
            return self.proxy_url
        self._server = await asyncio.start_server(
            self._dispatch_client,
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
            for task in list(self._client_tasks):
                task.cancel()
            if self._client_tasks:
                await asyncio.gather(*list(self._client_tasks), return_exceptions=True)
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
    async def _pipe(
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        idle_timeout_s: float = DEFAULT_IDLE_TIMEOUT_S,
        on_write: Callable[[], None] | None = None,
    ) -> None:
        try:
            while True:
                chunk = await asyncio.wait_for(reader.read(8192), timeout=idle_timeout_s)
                if not chunk:
                    break
                writer.write(chunk)
                if on_write is not None:
                    on_write()
                await asyncio.wait_for(writer.drain(), timeout=idle_timeout_s)
        except (ConnectionResetError, BrokenPipeError, OSError, TimeoutError, asyncio.CancelledError):
            pass
        finally:
            if writer.can_write_eof():
                with contextlib.suppress(OSError):
                    writer.write_eof()

    async def _send_forbidden(
        self,
        writer: asyncio.StreamWriter,
        host: str,
        *,
        message: str | None = None,
    ) -> None:
        body = f"{message or f'EgressWatchdog blocked host: {host}'}\n".encode()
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

    async def _resolve_and_validate_target(
        self, host: str, port: int
    ) -> tuple[list[str], str | None]:
        """Resolve `host` and verify every returned IP is globally routable (unless allow_private_ips=True).

        Returns `(verified_ips, None)` on success or `([], block_reason)` if any IP is disallowed.
        """
        loop = asyncio.get_running_loop()
        infos = await asyncio.wait_for(
            loop.getaddrinfo(host, port, type=socket.SOCK_STREAM),
            timeout=self.connect_timeout_s,
        )
        if not infos:
            raise OSError(f"DNS resolution returned no addresses for {host}")

        verified_ips: list[str] = []
        for _family, _socktype, _proto, _canonname, sockaddr in infos:
            ip_str = str(sockaddr[0])
            if not self.allow_private_ips:
                try:
                    ip_obj = ipaddress.ip_address(ip_str)
                except ValueError:
                    return [], "invalid_resolved_ip"
                if not _is_ip_globally_routable(ip_obj):
                    return [], "private_ip_blocked"
            if ip_str not in verified_ips:
                verified_ips.append(ip_str)
        return verified_ips, None

    async def _open_verified_connection(
        self, verified_ips: list[str], port: int
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        """Connect to the first reachable IP in `verified_ips` (handles IPv6-first fallback on IPv4 hosts)."""
        last_exc: Exception | None = None
        for ip_str in verified_ips:
            try:
                return await asyncio.wait_for(
                    asyncio.open_connection(ip_str, port),
                    timeout=self.connect_timeout_s,
                )
            except Exception as exc:
                last_exc = exc
        assert last_exc is not None
        raise last_exc

    async def _handle_client(
        self,
        client_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
    ) -> None:
        upstream_writer: asyncio.StreamWriter | None = None
        headers_sent = False

        def _mark_headers_sent() -> None:
            nonlocal headers_sent
            headers_sent = True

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
                try:
                    target_host, target_port = _parse_authority(target, 443)
                except ValueError as exc:
                    await self._log_decision("CONNECT", target, 0, False, "invalid_target")
                    headers_sent = True
                    await self._send_forbidden(client_writer, target, message=f"EgressWatchdog blocked target: {exc}")
                    return

                if target_port not in self.allowed_ports:
                    await self._log_decision("CONNECT", target_host, target_port, False, "port_not_allowed")
                    headers_sent = True
                    await self._send_forbidden(
                        client_writer,
                        target_host,
                        message=f"EgressWatchdog blocked port {target_port} for host: {target_host}",
                    )
                    return

                allowed = is_host_allowed(target_host, self.effective_allowlist)
                if not allowed:
                    await self._log_decision("CONNECT", target_host, target_port, False, "host_not_allowlisted")
                    headers_sent = True
                    await self._send_forbidden(client_writer, target_host)
                    return

                resolved_ips, block_reason = await self._resolve_and_validate_target(target_host, target_port)
                if block_reason is not None or not resolved_ips:
                    await self._log_decision(
                        "CONNECT",
                        target_host,
                        target_port,
                        False,
                        block_reason or "resolution_failed",
                    )
                    headers_sent = True
                    await self._send_forbidden(
                        client_writer,
                        target_host,
                        message=f"EgressWatchdog blocked non-public IP for host: {target_host}",
                    )
                    return

                await self._log_decision("CONNECT", target_host, target_port, True, "allowlist_match")

                upstream_reader, upstream_writer = await self._open_verified_connection(
                    resolved_ips, target_port
                )
                client_writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                headers_sent = True
                await asyncio.wait_for(client_writer.drain(), timeout=self.idle_timeout_s)
                await asyncio.gather(
                    self._pipe(client_reader, upstream_writer, idle_timeout_s=self.idle_timeout_s),
                    self._pipe(upstream_reader, client_writer, idle_timeout_s=self.idle_timeout_s),
                    return_exceptions=True,
                )
                return

            # Plain HTTP proxy request (absolute URI: `GET http://host:port/path HTTP/1.1`)
            parsed = urlsplit(target)
            target_host = parsed.hostname or ""
            try:
                target_port = parsed.port if parsed.port is not None else 80
            except ValueError as exc:
                await self._log_decision(method_upper, target, 0, False, "invalid_target")
                headers_sent = True
                await self._send_forbidden(client_writer, target, message=f"EgressWatchdog blocked target: {exc}")
                return

            if not target_host:
                for hdr in lines[1:]:
                    if hdr.lower().startswith("host:"):
                        hval = hdr.split(":", 1)[1].strip()
                        try:
                            target_host, target_port = _parse_authority(hval, 80)
                        except ValueError as exc:
                            await self._log_decision(method_upper, hval, 0, False, "invalid_target")
                            headers_sent = True
                            await self._send_forbidden(
                                client_writer, hval, message=f"EgressWatchdog blocked target: {exc}"
                            )
                            return
                        break

            if not self._is_http_port_allowed(target_port):
                await self._log_decision(method_upper, target_host, target_port, False, "port_not_allowed")
                headers_sent = True
                await self._send_forbidden(
                    client_writer,
                    target_host,
                    message=f"EgressWatchdog blocked port {target_port} for host: {target_host}",
                )
                return

            allowed = is_host_allowed(target_host, self.effective_allowlist)
            if not allowed:
                await self._log_decision(method_upper, target_host, target_port, False, "host_not_allowlisted")
                headers_sent = True
                await self._send_forbidden(client_writer, target_host)
                return

            resolved_ips, block_reason = await self._resolve_and_validate_target(target_host, target_port)
            if block_reason is not None or not resolved_ips:
                await self._log_decision(
                    method_upper,
                    target_host,
                    target_port,
                    False,
                    block_reason or "resolution_failed",
                )
                headers_sent = True
                await self._send_forbidden(
                    client_writer,
                    target_host,
                    message=f"EgressWatchdog blocked non-public IP for host: {target_host}",
                )
                return

            await self._log_decision(method_upper, target_host, target_port, True, "allowlist_match")

            rel_path = parsed.path or "/"
            if parsed.query:
                rel_path = f"{rel_path}?{parsed.query}"

            filtered_headers = [
                h for h in lines[1:] if h and not h.lower().startswith(_STRIP_PROXY_HEADERS)
            ]
            forwarded = (
                f"{method} {rel_path} {version}\r\n"
                + "\r\n".join(filtered_headers)
                + "\r\nConnection: close\r\n\r\n"
            ).encode("latin-1")

            upstream_reader, upstream_writer = await self._open_verified_connection(
                resolved_ips, target_port
            )
            upstream_writer.write(forwarded)
            await asyncio.wait_for(upstream_writer.drain(), timeout=self.idle_timeout_s)
            await asyncio.gather(
                self._pipe(client_reader, upstream_writer, idle_timeout_s=self.idle_timeout_s),
                self._pipe(
                    upstream_reader,
                    client_writer,
                    idle_timeout_s=self.idle_timeout_s,
                    on_write=_mark_headers_sent,
                ),
                return_exceptions=True,
            )
        except Exception:
            if not headers_sent:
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
