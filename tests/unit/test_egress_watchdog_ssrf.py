"""Unit tests for EgressWatchdog SSRF protections, port filtering, IPv6 parsing, and error handling."""

from __future__ import annotations

import asyncio
import socket
from unittest.mock import AsyncMock

import pytest

from chassis.library.egress_watchdog import (
    EgressWatchdog,
    _parse_authority,
    is_host_allowed,
)


async def _raw_proxy_request(proxy_port: int, request: bytes) -> bytes:
    reader, writer = await asyncio.open_connection("127.0.0.1", proxy_port)
    try:
        writer.write(request)
        await writer.drain()
        data = await asyncio.wait_for(reader.read(65536), timeout=5.0)
        return data
    finally:
        writer.close()
        await writer.wait_closed()


def _fake_getaddrinfo(ips: list[str]):
    async def _getaddrinfo(host: str, port: int, type: int = 0):  # noqa: A002
        results = []
        for ip in ips:
            family = socket.AF_INET6 if ":" in ip else socket.AF_INET
            sockaddr = (ip, port, 0, 0) if family == socket.AF_INET6 else (ip, port)
            results.append((family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", sockaddr))
        return results

    return _getaddrinfo


def test_parse_authority_ipv4_and_ipv6() -> None:
    assert _parse_authority("release-assets.githubusercontent.com:443", 443) == (
        "release-assets.githubusercontent.com",
        443,
    )
    assert _parse_authority("example.com", 443) == ("example.com", 443)
    assert _parse_authority("[2001:db8::1]:443", 443) == ("2001:db8::1", 443)
    assert _parse_authority("[2001:db8::1]", 443) == ("2001:db8::1", 443)
    assert _parse_authority("[2001:db8::1]:8443", 443) == ("2001:db8::1", 8443)
    with pytest.raises(ValueError):
        _parse_authority("example.com:99999", 443)
    with pytest.raises(ValueError):
        _parse_authority("example.com:abc", 443)


@pytest.mark.asyncio
async def test_release_assets_githubusercontent_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    host = "release-assets.githubusercontent.com"
    assert is_host_allowed(host, [host]) is True

    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "getaddrinfo", _fake_getaddrinfo(["93.184.216.34"]))

    open_conn_calls: list[tuple[str, int]] = []

    async def _fake_open_connection(target_host: str, target_port: int):
        open_conn_calls.append((target_host, target_port))
        reader = asyncio.StreamReader()
        reader.feed_eof()
        writer = AsyncMock()
        writer.can_write_eof = lambda: False
        writer.close = lambda: None
        writer.wait_closed = AsyncMock(return_value=None)
        writer.drain = AsyncMock(return_value=None)
        return reader, writer

    monkeypatch.setattr(asyncio, "open_connection", _fake_open_connection)

    watchdog = EgressWatchdog(allowlist=[host])
    await watchdog.start()
    try:
        # Use direct raw TCP socket (don't recurse into monkeypatched open_connection)
        reader, writer = await _raw_connect_unpatched("127.0.0.1", watchdog.bound_port)  # type: ignore[arg-type]
        try:
            writer.write(f"CONNECT {host}:443 HTTP/1.1\r\nHost: {host}:443\r\n\r\n".encode())
            await writer.drain()
            resp = await asyncio.wait_for(reader.read(4096), timeout=5.0)
        finally:
            writer.close()
            await writer.wait_closed()

        assert resp.startswith(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        assert open_conn_calls == [("93.184.216.34", 443)]
        assert watchdog.recent_events[-1].allowed is True
        assert watchdog.recent_events[-1].host == host
    finally:
        await watchdog.stop()


_real_open_connection = asyncio.open_connection


async def _raw_connect_unpatched(host: str, port: int):
    return await _real_open_connection(host, port)


@pytest.mark.asyncio
async def test_connect_disallowed_port_rejected_403() -> None:
    watchdog = EgressWatchdog(allowlist=["allowed.host"])
    await watchdog.start()
    try:
        resp = await _raw_proxy_request(
            watchdog.bound_port,  # type: ignore[arg-type]
            b"CONNECT allowed.host:22 HTTP/1.1\r\nHost: allowed.host:22\r\n\r\n",
        )
        assert resp.startswith(b"HTTP/1.1 403 Forbidden\r\n")
        assert b"X-Chassis-Egress-Blocked: true" in resp
        assert watchdog.recent_events[-1].allowed is False
        assert watchdog.recent_events[-1].reason == "port_not_allowed"
        assert watchdog.recent_events[-1].port == 22
    finally:
        await watchdog.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_ip",
    ["127.0.0.1", "169.254.169.254", "10.0.0.1", "::1", "::ffff:127.0.0.1"],
)
async def test_dns_resolving_to_private_ip_rejected_403(
    bad_ip: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "getaddrinfo", _fake_getaddrinfo([bad_ip]))

    watchdog = EgressWatchdog(allowlist=["allowed.host"])
    await watchdog.start()
    try:
        resp = await _raw_proxy_request(
            watchdog.bound_port,  # type: ignore[arg-type]
            b"CONNECT allowed.host:443 HTTP/1.1\r\nHost: allowed.host:443\r\n\r\n",
        )
        assert resp.startswith(b"HTTP/1.1 403 Forbidden\r\n")
        assert b"X-Chassis-Egress-Blocked: true" in resp
        assert watchdog.recent_events[-1].allowed is False
        assert watchdog.recent_events[-1].reason == "private_ip_blocked"
    finally:
        await watchdog.stop()


@pytest.mark.asyncio
async def test_dns_mixed_public_and_private_ip_rejected_403(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "getaddrinfo", _fake_getaddrinfo(["93.184.216.34", "10.0.0.1"]))

    watchdog = EgressWatchdog(allowlist=["allowed.host"])
    await watchdog.start()
    try:
        resp = await _raw_proxy_request(
            watchdog.bound_port,  # type: ignore[arg-type]
            b"CONNECT allowed.host:443 HTTP/1.1\r\nHost: allowed.host:443\r\n\r\n",
        )
        assert resp.startswith(b"HTTP/1.1 403 Forbidden\r\n")
        assert watchdog.recent_events[-1].reason == "private_ip_blocked"
    finally:
        await watchdog.stop()


@pytest.mark.asyncio
async def test_ipv6_connect_target_port_check_and_routing() -> None:
    watchdog = EgressWatchdog(allowlist=["2001:db8::1"])
    await watchdog.start()
    try:
        # Disallowed port on IPv6 literal
        resp_22 = await _raw_proxy_request(
            watchdog.bound_port,  # type: ignore[arg-type]
            b"CONNECT [2001:db8::1]:22 HTTP/1.1\r\nHost: [2001:db8::1]:22\r\n\r\n",
        )
        assert resp_22.startswith(b"HTTP/1.1 403 Forbidden\r\n")
        assert watchdog.recent_events[-1].host == "2001:db8::1"
        assert watchdog.recent_events[-1].port == 22
        assert watchdog.recent_events[-1].reason == "port_not_allowed"

        # Allowed port on documentation IPv6 (reserved/private) -> blocked as non-public IP
        resp_443 = await _raw_proxy_request(
            watchdog.bound_port,  # type: ignore[arg-type]
            b"CONNECT [2001:db8::1]:443 HTTP/1.1\r\nHost: [2001:db8::1]:443\r\n\r\n",
        )
        assert resp_443.startswith(b"HTTP/1.1 403 Forbidden\r\n")
        assert watchdog.recent_events[-1].host == "2001:db8::1"
        assert watchdog.recent_events[-1].port == 443
        assert watchdog.recent_events[-1].reason == "private_ip_blocked"
    finally:
        await watchdog.stop()


@pytest.mark.asyncio
async def test_post_200_error_does_not_emit_duplicate_http_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "getaddrinfo", _fake_getaddrinfo(["93.184.216.34"]))

    async def _fake_open_connection(target_host: str, target_port: int):
        reader = asyncio.StreamReader()
        writer = AsyncMock()
        writer.can_write_eof = lambda: False
        writer.close = lambda: None
        writer.wait_closed = AsyncMock(return_value=None)
        writer.drain = AsyncMock(return_value=None)
        return reader, writer

    async def _boom_pipe(*args, **kwargs):
        raise RuntimeError("simulated tunnel failure after 200")

    monkeypatch.setattr(asyncio, "open_connection", _fake_open_connection)
    monkeypatch.setattr(EgressWatchdog, "_pipe", staticmethod(_boom_pipe))

    watchdog = EgressWatchdog(allowlist=["allowed.host"])
    await watchdog.start()
    try:
        reader, writer = await _raw_connect_unpatched("127.0.0.1", watchdog.bound_port)  # type: ignore[arg-type]
        try:
            writer.write(b"CONNECT allowed.host:443 HTTP/1.1\r\nHost: allowed.host:443\r\n\r\n")
            await writer.drain()
            resp = await asyncio.wait_for(reader.read(4096), timeout=5.0)
        finally:
            writer.close()
            await writer.wait_closed()

        assert resp == b"HTTP/1.1 200 Connection Established\r\n\r\n"
        assert b"502 Bad Gateway" not in resp
    finally:
        await watchdog.stop()


@pytest.mark.asyncio
async def test_plain_http_strips_proxy_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = bytearray()

    async def _upstream_handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            data = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
            captured.extend(data)
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    upstream = await asyncio.start_server(_upstream_handler, host="127.0.0.1", port=0)
    upstream_port = int(upstream.sockets[0].getsockname()[1])

    watchdog = EgressWatchdog(allowlist=["127.0.0.1"], allow_private_ips=True)
    await watchdog.start()
    try:
        req = (
            f"GET http://127.0.0.1:{upstream_port}/ping HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{upstream_port}\r\n"
            "Proxy-Authorization: Basic dXNlcjpwYXNz\r\n"
            "Proxy-Connection: keep-alive\r\n"
            "X-Custom: ok\r\n"
            "\r\n"
        ).encode()
        resp = await _raw_proxy_request(watchdog.bound_port, req)  # type: ignore[arg-type]
        assert resp.startswith(b"HTTP/1.1 200 OK")
        forwarded = captured.decode("latin-1").lower()
        assert "proxy-authorization:" not in forwarded
        assert "proxy-connection:" not in forwarded
        assert "x-custom: ok" in forwarded
    finally:
        await watchdog.stop()
        upstream.close()
        await upstream.wait_closed()
