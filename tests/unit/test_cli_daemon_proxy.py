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


def test_open_localhost_without_tokens_sends_no_authorization(tmp_path: Path, _patch_httpx: _FakeClient) -> None:
    ws = _workspace(tmp_path)

    reached, status, payload = _try_daemon_request(ws, "POST", "/api/v1/updates/x/promote", json_body={"version": "1"})

    assert (reached, status, payload) == (True, 200, {"ok": True})
    assert all("Authorization" not in headers for _, _, headers, _ in _patch_httpx.requests)


def test_open_localhost_with_legacy_daemon_token_sends_bearer(tmp_path: Path, _patch_httpx: _FakeClient) -> None:
    ws = _workspace(tmp_path)
    SecretsStore(ws).set_secret("CHASSIS_DAEMON_TOKEN", "daemon-secret")

    reached, status, payload = _try_daemon_request(ws, "POST", "/api/v1/updates/x/promote", json_body={"version": "1"})

    assert (reached, status, payload) == (True, 200, {"ok": True})
    assert all(headers.get("Authorization") == "Bearer daemon-secret" for _, _, headers, _ in _patch_httpx.requests)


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


def test_foreign_workspace_health_payload_returns_not_reached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _workspace(tmp_path / "ws-a")
    foreign = tmp_path / "ws-b"
    foreign.mkdir()
    fake = _FakeClient(health_payload={"router_connected": True, "chassis_home": str(foreign.resolve())})
    monkeypatch.setattr(httpx, "Client", lambda **kw: fake)

    assert _try_daemon_request(ws, "POST", "/api/v1/benchmarks/runs", json_body={"config_id": "cfg1"}) == (
        False,
        0,
        None,
    )
    assert len(fake.requests) == 1  # never sends the mutating request to the foreign daemon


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


def test_security_configure_ensures_and_rotates_admin_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _DownClient:
        def __enter__(self): return self
        def __exit__(self, *a): return None
        def get(self, *a, **kw): raise httpx.ConnectError("refused")
    monkeypatch.setattr(httpx, "Client", lambda **kw: _DownClient())
    home = str(tmp_path)
    base = ["security", "configure", "--json", "--chassis-home", home]

    res = runner.invoke(app, base)
    assert res.exit_code == 0, res.output
    body = json.loads(res.output)
    assert body["admin_token_configured"] is True
    assert body["admin_token_rotated"] is False
    token = SecretsStore(Workspace(tmp_path)).get_secret("CHASSIS_ADMIN_TOKEN")
    assert token is not None and token.startswith("chs_admin_")

    # Re-running without --rotate-admin-token preserves existing token
    res2 = runner.invoke(app, base)
    assert res2.exit_code == 0, res2.output
    assert SecretsStore(Workspace(tmp_path)).get_secret("CHASSIS_ADMIN_TOKEN") == token

    # --rotate-admin-token replaces CHASSIS_ADMIN_TOKEN without resetting other security settings
    res_setup = runner.invoke(app, [*base, "--sandbox", "on", "--bind", "lan", "--require-local-auth"])
    assert res_setup.exit_code == 0, res_setup.output

    res3 = runner.invoke(app, [*base, "--rotate-admin-token"])
    assert res3.exit_code == 0, res3.output
    body3 = json.loads(res3.output)
    assert body3["admin_token_rotated"] is True
    assert body3["sandbox"] == "linux_bwrap_offline"
    assert body3["bind"] == "lan"
    assert body3["lan_enabled"] is True
    assert body3["require_local_auth"] is True
    rotated = SecretsStore(Workspace(tmp_path)).get_secret("CHASSIS_ADMIN_TOKEN")
    assert rotated is not None and rotated.startswith("chs_admin_") and rotated != token

    # `chassis secrets rotate-admin-token` also rotates without echoing raw value
    res4 = runner.invoke(app, ["secrets", "rotate-admin-token", "--json", "--chassis-home", home])
    assert res4.exit_code == 0, res4.output
    rot_payload = json.loads(res4.output)
    assert rot_payload["rotated"] is True
    rotated2 = SecretsStore(Workspace(tmp_path)).get_secret("CHASSIS_ADMIN_TOKEN")
    assert rotated2 is not None and rotated2 != rotated
    assert rotated2 not in res4.output

# --- Priority 2 Track 2 additions ---

def test_session_probes_health_once_and_mismatch_returns_not_reached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chassis.cli.common import DaemonProxySession
    ws = _workspace(tmp_path)
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    fake = _FakeClient(health_payload={"router_connected": True, "chassis_home": str(foreign.resolve())})
    monkeypatch.setattr(httpx, "Client", lambda **kw: fake)
    with DaemonProxySession(ws) as s:
        assert s.request("GET", "/api/v1/x") == (False, 0, None)
        assert s.request("GET", "/api/v1/y") == (False, 0, None)
        assert s.workspace_matches is False
        assert s.reachable is False
    assert len(fake.requests) == 1  # only health, once

def test_session_probes_once_across_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chassis.cli.common import DaemonProxySession
    ws = _workspace(tmp_path)
    fake = _FakeClient(health_payload={"router_connected": True, "chassis_home": str(ws.root.resolve())})
    monkeypatch.setattr(httpx, "Client", lambda **kw: fake)
    with DaemonProxySession(ws) as s:
        assert s.request("GET", "/api/v1/a")[0] is True
        assert s.request("POST", "/api/v1/b")[0] is True
    assert [r[1].endswith("/api/v1/health") for r in fake.requests] == [True, False, False]

def _seed_config(tmp_path: Path):
    ws = Workspace(tmp_path)
    ws.ensure_layout()
    store = ConfigStore(ws)
    from chassis.core.models import RunConfig
    store.save_config(RunConfig(config_id="cfg1", display_name="cfg1", artifact_id="art1", engine_component="llama.cpp:baseline"))
    return ws, store

def test_config_delete_and_role_set_proxy_and_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, store = _seed_config(tmp_path)
    calls = []
    def fake(ws_arg, method, path, **kw):
        calls.append((method, path))
        if path == "/api/v1/configs/cfg1":
            return True, 200, {"deleted": True, "unpinned_roles": []}
        if path == "/api/v1/roles/r1":
            return True, 200, kw.get("json_body")
        return True, 404, {"detail": "x"}
    monkeypatch.setattr(cli_main, "_try_daemon_request", fake)
    res = runner.invoke(app, ["config", "delete", "cfg1", "--json", "--chassis-home", str(ws.root)])
    assert res.exit_code == 0, res.output
    assert ("DELETE", "/api/v1/configs/cfg1") in calls
    # role set: need enabled config; re-seed
    _seed_config(tmp_path)
    res = runner.invoke(app, ["role", "set", "r1", "cfg1", "--json", "--chassis-home", str(ws.root)])
    assert res.exit_code == 0, res.output
    assert ("PUT", "/api/v1/roles/r1") in calls
    # fallback
    monkeypatch.setattr(cli_main, "_try_daemon_request", lambda *a, **k: (False, 0, None))
    res = runner.invoke(app, ["config", "delete", "cfg1", "--json", "--chassis-home", str(ws.root)])
    assert res.exit_code == 0, res.output
    assert store.load_config("cfg1") is None

def test_router_apply_and_engine_fork_proxy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, _ = _seed_config(tmp_path)
    calls = []
    def fake(ws_arg, method, path, **kw):
        calls.append((method, path))
        if path == "/api/v1/router/apply":
            return True, 200, {"validated": True, "warnings": [], "reason": None, "pending_staged": False}
        return True, 200, {"reloaded": True}
    monkeypatch.setattr(cli_main, "_try_daemon_request", fake)
    res = runner.invoke(app, ["router", "apply", "--json", "--chassis-home", str(ws.root)])
    assert res.exit_code == 0, res.output
    assert ("POST", "/api/v1/router/apply") in calls
    res = runner.invoke(app, ["engine", "fork", "llama.cpp:baseline", "myfork", "--chassis-home", str(ws.root)])
    assert res.exit_code == 0, res.output
    assert ("POST", "/api/v1/engines/reload") in calls

def test_engine_catalog_uses_shared_prereqs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path)
    import chassis.engines.compatibility as compat
    monkeypatch.setattr(compat, "check_runtime_prereqs", lambda m, hw: ["Requires CUDA 13+ (detected CUDA none)"])
    # catalog imports function inside loop from module, so patching module attr works
    res = runner.invoke(app, ["engine", "catalog", "--json", "--chassis-home", str(ws.root)])
    assert res.exit_code == 0, res.output
    rows = json.loads(res.output)
    assert rows and all(any("Requires CUDA 13+" in w for w in r["runtime_blockers"]) for r in rows)
