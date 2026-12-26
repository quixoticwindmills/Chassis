"""Network address helpers separating server bind hosts from client connect hosts."""

from __future__ import annotations


def connect_host_for_bind(bind_host: str | None) -> str:
    """Map wildcard server bind addresses to a loopback client connect address.

    - ``"0.0.0.0"``, ``""``, ``"*"`` -> ``"127.0.0.1"``
    - ``"::"``, ``"[::]"`` -> ``"::1"``
    - Any other host is returned stripped verbatim.
    """
    raw = (bind_host or "").strip()
    if raw in ("", "0.0.0.0", "*"):
        return "127.0.0.1"
    if raw in ("::", "[::]"):
        return "::1"
    return raw


def format_http_url(host: str, port: int, *, scheme: str = "http") -> str:
    """Build an HTTP/HTTPS URL safely bracketing IPv6 literals."""
    connect = connect_host_for_bind(host)
    if ":" in connect and not connect.startswith("["):
        connect = f"[{connect}]"
    return f"{scheme}://{connect}:{port}"
