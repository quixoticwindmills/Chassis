"""Regression tests for `_try_daemon_request` auth selection and daemon proxying."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from chassis.cli import main as cli_main
from chassis.cli.main import _try_daemon_request, app
from chassis.core.config_store import ConfigStore
from chassis.core.secrets import SecretsStore
from chassis.core.workspace import Workspace

runner = CliRunner()


class _FakeResponse:
    def __init__(self, status_code: int, payload: object = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self) -> object:
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class _FakeClient:
    """Stand-in for httpx.Client recording requests; health succeeds unless configured otherwise."""

    def __init__(self, *, health_payload: object = {"router_connected": True}, health_status: int = 200, **_: object) -> None:
        self.health_payload = health_payload
        self.health_status = health_status
        self.requests: list[tuple[str, str, dict, object]] = []

    def __enter__(self) -> _FakeClient:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def get(self, url: str, *, headers: dict, timeout: float) -> _FakeResponse:
        self.requests.append(("GET", url, headers, None))
        return _FakeResponse(self.health_status, self.health_payload)

    def request(self, method: str, url: str, *, headers: dict, json: object = None, timeout: float) -> _FakeResponse:
        self.requests.append((method, url, headers, json))
        return _FakeResponse(200, {"ok": True})


def _workspace(tmp_path: Path, *, daemon_host: str = "127.0.0.1", require_local_auth: bool = False) -> Workspace:
    ws = Workspace(tmp_path)
    ws.ensure_layout()
    store = ConfigStore(ws)
    settings = store.load_settings()
    settings.daemon_host = daemon_host
    settings.daemon_port = 8420
    settings.require_local_auth = require_local_auth
    store.save_settings(settings)
    return ws


@pytest.fixture(autouse=True)
def _patch_httpx(monkeypatch: pytest.MonkeyPatch) -> _FakeClient:
    fake = _FakeClient()
    monkeypatch.setattr(cli_main.httpx if hasattr(cli_main, "httpx") else httpx, "Client", lambda **kw: fake)
    return fake  # type: ignore[return-value]


def test_open_localhost_no_admin_token_sends_no_authorization(tmp_path: Path, _patch_httpx: _FakeClient) -> None:
    ws = _workspace(tmp_path)
    SecretsStore(ws).set_secret("CHASSIS_DAEMON_TOKEN", "daemon-secret")

    reached, status, payload = _try_daemon_request(ws, "POST", "/api/v1/updates/x/promote", json_body={"version": "1"})

    assert (reached, status, payload) == (True, 200, {"ok": True})
    assert all("Authorization" not in headers for _, _, headers, _ in _patch_httpx.requests)


def test_admin_token_takes_precedence(tmp_path: Path, _patch_httpx: _FakeClient) -> None:
    ws = _workspace(tmp_path, daemon_host="0.0.0.0")
    secrets = SecretsStore(ws)
    secrets.set_secret("CHASSIS_ADMIN_TOKEN", "admin-secret")
    secrets.set_secret("CHASSIS_DAEMON_TOKEN", "daemon-secret")

    _try_daemon_request(ws, "GET", "/api/v1/health")

    assert _patch_httpx.requests[0][2]["Authorization"] == "Bearer admin-secret"
    assert _patch_httpx.requests[1][2]["Authorization"] == "Bearer admin-secret"


@pytest.mark.parametrize(
    ("daemon_host", "require_local_auth"),
    [("127.0.0.1", True), ("0.0.0.0", False)],
)
def test_daemon_token_used_when_auth_required_or_non_localhost(
    tmp_path: Path, _patch_httpx: _FakeClient, daemon_host: str, require_local_auth: bool
) -> None:
    ws = _workspace(tmp_path, daemon_host=daemon_host, require_local_auth=require_local_auth)
    SecretsStore(ws).set_secret("CHASSIS_DAEMON_TOKEN", "daemon-secret")

    _try_daemon_request(ws, "POST", "/api/v1/updates/x/rollback")

    assert _patch_httpx.requests[1][2]["Authorization"] == "Bearer daemon-secret"


def test_unreachable_daemon_returns_not_reached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path)

    class _DownClient:
        def __enter__(self) -> _DownClient:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def get(self, *args: object, **kw: object) -> _FakeResponse:
            raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "Client", lambda **kw: _DownClient())

    assert _try_daemon_request(ws, "POST", "/api/v1/updates/x/promote") == (False, 0, None)


def test_bad_health_payload_returns_not_reached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path)
    monkeypatch.setattr(httpx, "Client", lambda **kw: _FakeClient(health_payload={"status": "ok"}))

    assert _try_daemon_request(ws, "POST", "/api/v1/updates/x/promote") == (False, 0, None)


@pytest.mark.parametrize(
    "argv",
    [
        ["bench", "run", "--config", "cfg1"],
        ["update", "assess", "llama.cpp:baseline", "--version", "1.0", "--source", "/tmp/x", "--binary-relpath", "bin"],
        ["update", "promote", "llama.cpp:baseline", "--version", "1.0"],
        ["update", "rollback", "llama.cpp:baseline"],
    ],
)
def test_commands_proxy_via_daemon_without_nameerror(tmp_path: Path, _patch_httpx: _FakeClient, argv: list[str]) -> None:
    ws = _workspace(tmp_path)
    res = runner.invoke(app, [*argv, "--chassis-home", str(ws.root)])
    assert res.exit_code == 0, res.output
    assert res.exception is None or isinstance(res.exception, SystemExit)
    assert len(_patch_httpx.requests) == 2  # health probe + proxied request
    assert _patch_httpx.requests[1][1].startswith("http://127.0.0.1:8420/api/v1/")


def test_security_configure_admin_token_opt_in(tmp_path: Path) -> None:
    home = str(tmp_path)
    base = ["security", "configure", "--json", "--chassis-home", home]

    res = runner.invoke(app, base)
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["admin_token_configured"] is False
    assert SecretsStore(Workspace(tmp_path)).get_secret("CHASSIS_ADMIN_TOKEN") is None

    res = runner.invoke(app, [*base, "--admin-token"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["admin_token_configured"] is True
    token = SecretsStore(Workspace(tmp_path)).get_secret("CHASSIS_ADMIN_TOKEN")
    assert token is not None and token.startswith("chs_admin")

    res = runner.invoke(app, [*base, "--admin-token"])
    assert SecretsStore(Workspace(tmp_path)).get_secret("CHASSIS_ADMIN_TOKEN") == token  # not regenerated

    res = runner.invoke(app, [*base, "--no-admin-token"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["admin_token_configured"] is False
    assert SecretsStore(Workspace(tmp_path)).get_secret("CHASSIS_ADMIN_TOKEN") is None
