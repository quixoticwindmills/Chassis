"""Phase 7B: v2 Config + API Roles referential integrity and warm endpoints."""

from __future__ import annotations

import asyncio
import inspect
import json
from contextlib import asynccontextmanager
from pathlib import Path
from pathlib import Path as _Path
from types import SimpleNamespace

import pytest
import yaml
from fastapi.testclient import TestClient
from typer.testing import CliRunner as _CliRunner

from chassis.bench.runner import BenchmarkRunner
from chassis.cli.main import app as _cli_app
from chassis.core.config_store import ConfigStore
from chassis.core.models import ApiRole, ConfigRuntime, PowerProfile, RolesConfig, RunConfig
from chassis.core.workspace import Workspace
from chassis.daemon.app import create_app
from chassis.hardware.probe import probe_hardware
from chassis.router.client import RouterEvent
from chassis.updates.canary import run_engine_canary
from tests.fakes.fake_llama_swap import validate_llama_swap_yaml
from tests.fakes.fake_nvml import make_single_3090_nvml


def _make_app(tmp_path: Path):
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    store.save_hardware(probe_hardware(nvml_backend=make_single_3090_nvml()))
    store.save_roles(RolesConfig(roles=[
        ApiRole(id="coding", label="Coding", config_id=None),
        ApiRole(id="chatting", label="Chatting", config_id=None),
    ]))
    app = create_app(
        workspace=ws,
        nvml_backend=make_single_3090_nvml(),
        router_base_url="http://127.0.0.1:1",
        config_validator=validate_llama_swap_yaml,
        start_telemetry=False,
        start_router_sse=False,
    )
    return ws, store, app


def _config(config_id: str, **kw) -> RunConfig:
    return RunConfig(
        config_id=config_id,
        artifact_id="sha256:abc",
        engine_component="llama.cpp:baseline",
        **kw,
    )


def test_roles_crud_and_pin_validation(tmp_path: Path) -> None:
    ws, store, app = _make_app(tmp_path)
    with TestClient(app, base_url="http://127.0.0.1:8420") as client:
        assert client.post("/api/v1/configs", json=_config("cfg-1").model_dump(mode="json")).status_code == 201
        # Pin to unknown config -> 400
        r = client.post("/api/v1/roles", json={"id": "extra", "label": "Extra", "config_id": "nope"})
        assert r.status_code == 400
        # Create + pin via POST
        r = client.post("/api/v1/roles", json={"id": "extra", "label": "Extra", "config_id": "cfg-1"})
        assert r.status_code == 201
        # PUT /{id} unpin
        r = client.put("/api/v1/roles/extra", json={"id": "extra", "label": "Extra", "config_id": None})
        assert r.status_code == 200 and r.json()["config_id"] is None
        # PUT /roles (bulk) pinning to disabled config -> 400
        disabled = _config("cfg-disabled", enabled=False, status="disabled")
        assert client.post("/api/v1/configs", json=disabled.model_dump(mode="json")).status_code == 201
        bulk = RolesConfig(roles=[ApiRole(id="coding", label="Coding", config_id="cfg-disabled")])
        assert client.put("/api/v1/roles", json=bulk.model_dump(mode="json")).status_code == 400
        # DELETE /{id}
        assert client.delete("/api/v1/roles/extra").status_code == 200
        assert client.get("/api/v1/roles").json()["roles"] and all(
            r["id"] != "extra" for r in client.get("/api/v1/roles").json()["roles"]
        )
        # ID collision: config_id == role.id -> 400
        assert client.post("/api/v1/configs", json=_config("coding").model_dump(mode="json")).status_code == 400
        assert (ws.configs_dir / "cfg-1.yaml").is_file()


def test_config_yaml_export(tmp_path: Path) -> None:
    _ws, store, app = _make_app(tmp_path)
    config = _config(
        "cfg-export",
        runtime=ConfigRuntime(
            enable_abliteration=True,
            abliteration_path="auto",
            abliteration_scale=0.5,
        ),
    )
    store.save_config(config)
    with TestClient(app, base_url="http://127.0.0.1:8420") as client:
        response = client.get("/api/v1/configs/cfg-export/export")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("application/x-yaml")
        assert response.headers["content-disposition"] == 'attachment; filename="cfg-export.yaml"'
        assert yaml.safe_load(response.text) == config.model_dump(mode="json")
        assert client.get("/api/v1/configs/missing/export").status_code == 404


def test_delete_and_disable_config_unpin_roles(tmp_path: Path) -> None:
    ws, store, app = _make_app(tmp_path)
    with TestClient(app, base_url="http://127.0.0.1:8420") as client:
        assert client.post("/api/v1/configs", json=_config("cfg-1").model_dump(mode="json")).status_code == 201
        assert client.put("/api/v1/roles/coding", json={"id": "coding", "label": "Coding", "config_id": "cfg-1"}).status_code == 200
        assert client.put("/api/v1/roles/chatting", json={"id": "chatting", "label": "Chatting", "config_id": "cfg-1"}).status_code == 200
        # Disabling unpins
        disabled = _config("cfg-1", enabled=False, status="disabled")
        assert client.put("/api/v1/configs/cfg-1", json=disabled.model_dump(mode="json")).status_code == 200
        roles = {r["id"]: r for r in client.get("/api/v1/roles").json()["roles"]}
        assert roles["coding"]["config_id"] is None and roles["chatting"]["config_id"] is None
        # Re-enable, re-pin, then DELETE unpins and reports unpinned_roles
        assert client.put("/api/v1/configs/cfg-1", json=_config("cfg-1").model_dump(mode="json")).status_code == 200
        assert client.put("/api/v1/roles/coding", json={"id": "coding", "label": "Coding", "config_id": "cfg-1"}).status_code == 200
        r = client.delete("/api/v1/configs/cfg-1")
        assert r.status_code == 200 and r.json()["unpinned_roles"] == ["coding"]
        assert client.get("/api/v1/roles").json()["roles"][0]["config_id"] is None


class _FakeResp:
    status_code = 200
    text = "ok"


class _FakeClient:
    async def post(self, *a, **k):
        return _FakeResp()


class _StubRouterClient:
    state = SimpleNamespace(paused_all=False)

    @asynccontextmanager
    async def _make_client(self, timeout=None):
        yield _FakeClient()

    async def stop_event_stream(self):
        pass

    async def resume_all(self):
        pass


def test_router_warm_config_and_role(tmp_path: Path) -> None:
    ws, store, app = _make_app(tmp_path)
    with TestClient(app, base_url="http://127.0.0.1:8420") as client:
        app.state.chassis.router_client = _StubRouterClient()
        assert client.post("/api/v1/configs", json=_config("cfg-1").model_dump(mode="json")).status_code == 201
        assert client.put("/api/v1/roles/coding", json={"id": "coding", "label": "Coding", "config_id": "cfg-1"}).status_code == 200
        r = client.post("/api/v1/router/configs/cfg-1/warm")
        assert r.status_code == 200 and r.json() == {"config_id": "cfg-1", "warmed": True, "status_code": 200}
        r = client.post("/api/v1/router/roles/coding/warm")
        assert r.status_code == 200 and r.json()["role_id"] == "coding" and r.json()["config_id"] == "cfg-1"
        assert client.post("/api/v1/router/roles/chatting/warm").status_code == 409  # unpinned


# ---------------------------------------------------------------------------
# Regression: v2 audit findings
# ---------------------------------------------------------------------------


def test_cli_signatures_use_config_not_slot() -> None:
    assert "config" in inspect.signature(BenchmarkRunner.create_sweep_run).parameters
    assert "config" in inspect.signature(BenchmarkRunner.execute_run).parameters
    assert "config" in inspect.signature(run_engine_canary).parameters
    assert "slot" not in inspect.signature(BenchmarkRunner.create_sweep_run).parameters
    assert "slot" not in inspect.signature(run_engine_canary).parameters
    cli_dir = _Path(__file__).resolve().parents[2] / "src" / "chassis" / "cli"
    text = "\n".join(p.read_text(encoding="utf-8") for p in sorted(cli_dir.rglob("*.py")))
    assert "slot=cfg" not in text
    assert text.count("config=cfg") >= 5


def test_role_id_collision_with_disabled_config_rejected(tmp_path: Path) -> None:
    ws, store, app = _make_app(tmp_path)
    with TestClient(app, base_url="http://127.0.0.1:8420") as client:
        assert client.post("/api/v1/configs", json=_config("cfg-disabled", enabled=False, status="disabled").model_dump(mode="json")).status_code == 201
        assert client.post("/api/v1/configs", json=_config("cfg-1").model_dump(mode="json")).status_code == 201
        r = client.post("/api/v1/roles", json={"id": "cfg-disabled", "label": "Clash", "config_id": "cfg-1"})
        assert r.status_code == 400, r.text
        bulk = RolesConfig(roles=[ApiRole(id="cfg-disabled", label="Clash", config_id="cfg-1")])
        assert client.put("/api/v1/roles", json=bulk.model_dump(mode="json")).status_code == 400
    # CLI: `role set` rejects a role id colliding with a disabled config
    ws2 = Workspace(tmp_path / "cli-ws")
    ws2.ensure_layout()
    store2 = ConfigStore(ws2)
    store2.save_config(_config("disabled-cfg", enabled=False, status="disabled"))
    store2.save_config(_config("target-1"))
    runner = _CliRunner()
    res = runner.invoke(_cli_app, ["role", "set", "disabled-cfg", "target-1", "--json", "--chassis-home", str(ws2.root)])
    assert res.exit_code == 1, res.output
    assert "collides" in res.output


class _FakePowerController:
    enabled = True

    def __init__(self) -> None:
        self.calls: list[dict[str, int]] = []

    async def apply_power_limits(self, hw, limits, *, psu_cap_w=None, record_recovery=False):
        self.calls.append(dict(limits))


def test_router_event_triggers_apply_config_power_on_starting_and_ready(tmp_path: Path) -> None:
    ws, store, app = _make_app(tmp_path)
    state = app.state.chassis
    store.save_config(_config("cfg-power", power_limits_w={"0000:01:00.0": 250}))
    store.save_config(_config("cfg-profile", power_profile="balanced"))
    settings = store.load_settings()
    settings.power_enabled = True
    settings.power_profiles = [PowerProfile(id="balanced", label="Balanced", limits_w={"0000:01:00.0": 200})]
    store.save_settings(settings)
    fake = _FakePowerController()
    state.power_controller = fake

    async def _fire(data, event_type="ProcessStateChange"):
        await state._on_router_event(RouterEvent(event_type=event_type, data=data))

    # starting from unknown -> apply power_limits_w
    asyncio.run(_fire({"model": "cfg-power", "state": "starting"}))
    assert fake.calls == [{"0000:01:00.0": 250}]
    # duplicate starting -> no duplicate
    asyncio.run(_fire({"model": "cfg-power", "state": "starting"}))
    assert len(fake.calls) == 1
    # ready straight after starting -> already applied, no duplicate
    asyncio.run(_fire({"model": "cfg-power", "state": "ready"}))
    assert len(fake.calls) == 1
    # ready from a non-starting state (e.g. loaded) -> apply again
    state._prev_router_model_states["cfg-power"] = "loaded"
    asyncio.run(_fire({"id": "cfg-power", "status": "ready"}, event_type="modelStatus"))
    assert len(fake.calls) == 2
    # power_profile fallback via list-form event
    asyncio.run(_fire({"data": [{"id": "cfg-profile", "state": "starting"}]}))
    assert fake.calls[-1] == {"0000:01:00.0": 200}


def test_role_pin_and_create_auto_populate_matching_tag(tmp_path: Path) -> None:
    ws, store, app = _make_app(tmp_path)
    with TestClient(app, base_url="http://127.0.0.1:8420") as client:
        assert client.post("/api/v1/configs", json=_config("cfg-1").model_dump(mode="json")).status_code == 201
        assert client.post("/api/v1/configs", json=_config("cfg-2", tags=["fast"]).model_dump(mode="json")).status_code == 201

        # POST /api/v1/roles with config_id auto-populates matching tag
        r = client.post("/api/v1/roles", json={"id": "vision", "label": "Vision", "config_id": "cfg-1"})
        assert r.status_code == 201
        assert "vision" in client.get("/api/v1/configs/cfg-1").json()["tags"]

        # PUT /api/v1/roles/{id} pinning cfg-1 to coding auto-populates "coding"
        r = client.put("/api/v1/roles/coding", json={"id": "coding", "label": "Coding", "config_id": "cfg-1"})
        assert r.status_code == 200
        assert client.get("/api/v1/configs/cfg-1").json()["tags"] == ["vision", "coding"]

        # Swapping coding to cfg-2 tags cfg-2 while keeping "coding" on cfg-1
        r = client.put("/api/v1/roles/coding", json={"id": "coding", "label": "Coding", "config_id": "cfg-2"})
        assert r.status_code == 200
        assert "coding" in client.get("/api/v1/configs/cfg-1").json()["tags"]
        assert client.get("/api/v1/configs/cfg-2").json()["tags"] == ["fast", "coding"]

        # Unpinning coding keeps the tag on cfg-2
        r = client.put("/api/v1/roles/coding", json={"id": "coding", "label": "Coding", "config_id": None})
        assert r.status_code == 200
        assert "coding" in client.get("/api/v1/configs/cfg-2").json()["tags"]

        # Bulk PUT /api/v1/roles also auto-tags bound configs
        bulk = RolesConfig(roles=[
            ApiRole(id="chatting", label="Chatting", config_id="cfg-2"),
            ApiRole(id="coding", label="Coding", config_id=None),
        ])
        assert client.put("/api/v1/roles", json=bulk.model_dump(mode="json")).status_code == 200
        assert "chatting" in client.get("/api/v1/configs/cfg-2").json()["tags"]

    # CLI: role set + role create --config auto-tag and role unset preserves tag
    ws2 = Workspace(tmp_path / "cli-autotag")
    ws2.ensure_layout()
    store2 = ConfigStore(ws2)
    store2.save_config(_config("c1"))
    store2.save_config(_config("c2"))
    runner = _CliRunner()
    res = runner.invoke(_cli_app, ["role", "create", "research", "--config", "c1", "--json", "--chassis-home", str(ws2.root)])
    assert res.exit_code == 0, res.output
    assert store2.load_config("c1").tags == ["research"]
    res = runner.invoke(_cli_app, ["role", "set", "research", "c2", "--json", "--chassis-home", str(ws2.root)])
    assert res.exit_code == 0, res.output
    assert store2.load_config("c1").tags == ["research"]
    assert store2.load_config("c2").tags == ["research"]
    res = runner.invoke(_cli_app, ["role", "unset", "research", "--json", "--chassis-home", str(ws2.root)])
    assert res.exit_code == 0, res.output
    assert store2.load_config("c2").tags == ["research"]


def test_family_default_tags_sync_and_seed(tmp_path: Path) -> None:
    from chassis.core.models import ModelFamiliesConfig, ModelFamilyRecord

    ws, store, app = _make_app(tmp_path)
    store.save_model_families(
        ModelFamiliesConfig(
            families=[
                ModelFamilyRecord(
                    family_id="fam-alpha",
                    name="Alpha",
                    artifact_ids=["sha256:abc"],
                )
            ]
        )
    )
    with TestClient(app, base_url="http://127.0.0.1:8420") as client:
        assert (
            client.post("/api/v1/configs", json=_config("cfg-a", tags=["custom"]).model_dump(mode="json")).status_code
            == 201
        )

        # Adding family tags syncs to existing configs in the family without removing custom tags
        res = client.put(
            "/api/v1/families/fam-alpha/tags",
            json={"tags": ["coding", "chatting"], "sync_existing": True},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["updated_config_ids"] == ["cfg-a"]
        assert client.get("/api/v1/configs/cfg-a").json()["tags"] == ["custom", "coding", "chatting"]

        # New configs for artifacts in that family automatically receive family default_tags
        created = client.post("/api/v1/configs", json=_config("cfg-b").model_dump(mode="json"))
        assert created.status_code == 201
        assert created.json()["tags"] == ["coding", "chatting"]

        # Removing a family tag removes it from existing configs in the family while keeping other tags
        res2 = client.put(
            "/api/v1/families/fam-alpha/tags",
            json={"tags": ["coding"], "sync_existing": True},
        )
        assert res2.status_code == 200
        assert set(res2.json()["updated_config_ids"]) == {"cfg-a", "cfg-b"}
        assert client.get("/api/v1/configs/cfg-a").json()["tags"] == ["custom", "coding"]
        assert client.get("/api/v1/configs/cfg-b").json()["tags"] == ["coding"]

    # CLI: chassis tag list / add / remove / set across configs and families
    runner = _CliRunner()
    r_list = runner.invoke(_cli_app, ["tag", "list", "--json", "--chassis-home", str(ws.root)])
    assert r_list.exit_code == 0, r_list.output
    import json as _json
    tags_payload = _json.loads(r_list.output)
    tag_names = {item["tag"] for item in tags_payload["tags"]}
    assert {"coding", "chatting", "custom"}.issubset(tag_names)

    r_add = runner.invoke(
        _cli_app, ["tag", "add", "reasoning", "--family", "fam-alpha", "--json", "--chassis-home", str(ws.root)]
    )
    assert r_add.exit_code == 0, r_add.output
    assert "reasoning" in store.load_config("cfg-a").tags
    assert "reasoning" in store.load_config("cfg-b").tags

    r_rem = runner.invoke(
        _cli_app, ["tag", "remove", "reasoning", "--family", "fam-alpha", "--json", "--chassis-home", str(ws.root)]
    )
    assert r_rem.exit_code == 0, r_rem.output
    assert "reasoning" not in store.load_config("cfg-a").tags
    assert "reasoning" not in store.load_config("cfg-b").tags

    r_set = runner.invoke(
        _cli_app, ["tag", "set", "fast", "--config", "cfg-b", "--json", "--chassis-home", str(ws.root)]
    )
    assert r_set.exit_code == 0, r_set.output
    assert store.load_config("cfg-b").tags == ["fast"]

    # CLI config create seeds family default_tags when --tag is omitted, and respects explicit --tag
    r_c1 = runner.invoke(
        _cli_app,
        ["config", "create", "cfg-cli-default", "--artifact", "sha256:abc", "--gpu", "gpu0", "--json", "--chassis-home", str(ws.root)],
    )
    assert r_c1.exit_code == 0, r_c1.output
    assert store.load_config("cfg-cli-default").tags == ["coding"]

    r_c2 = runner.invoke(
        _cli_app,
        ["config", "create", "cfg-cli-explicit", "--artifact", "sha256:abc", "--gpu", "gpu0", "--tag", "solo", "--json", "--chassis-home", str(ws.root)],
    )
    assert r_c2.exit_code == 0, r_c2.output
    assert store.load_config("cfg-cli-explicit").tags == ["solo"]

    r_c3 = runner.invoke(
        _cli_app,
        ["config", "create", "cfg-cli-notags", "--artifact", "sha256:abc", "--gpu", "gpu0", "--no-default-tags", "--json", "--chassis-home", str(ws.root)],
    )
    assert r_c3.exit_code == 0, r_c3.output
    assert store.load_config("cfg-cli-notags").tags == []

    # config configure normalizes & case-insensitively adds/removes tags; config list --tag is case-insensitive
    r_cfg_tag = runner.invoke(
        _cli_app,
        ["config", "configure", "cfg-cli-notags", "--add-tag", " Coding ", "--add-tag", "coding", "--json", "--chassis-home", str(ws.root)],
    )
    assert r_cfg_tag.exit_code == 0, r_cfg_tag.output
    assert store.load_config("cfg-cli-notags").tags == ["Coding"]
    r_list_ci = runner.invoke(
        _cli_app,
        ["config", "list", "--tag", "CODING", "--json", "--chassis-home", str(ws.root)],
    )
    assert r_list_ci.exit_code == 0, r_list_ci.output
    assert any(item["config_id"] == "cfg-cli-notags" for item in json.loads(r_list_ci.output))
    r_cfg_rm = runner.invoke(
        _cli_app,
        ["config", "configure", "cfg-cli-notags", "--remove-tag", "coding", "--json", "--chassis-home", str(ws.root)],
    )
    assert r_cfg_rm.exit_code == 0, r_cfg_rm.output
    assert store.load_config("cfg-cli-notags").tags == []

    # CLI config configure rejects invalid abliteration mode or out-of-range scale without corrupting YAML
    r_bad_mode = runner.invoke(
        _cli_app,
        ["config", "configure", "cfg-b", "--abliteration-mode", "bogus", "--json", "--chassis-home", str(ws.root)],
    )
    assert r_bad_mode.exit_code != 0
    assert store.load_config("cfg-b").runtime.abliteration_mode == "auto"

    r_bad_scale = runner.invoke(
        _cli_app,
        ["config", "configure", "cfg-b", "--abliteration-scale", "99.0", "--json", "--chassis-home", str(ws.root)],
    )
    assert r_bad_scale.exit_code != 0
    assert store.load_config("cfg-b").runtime.abliteration_scale is None


def test_tag_cli_proxies_matching_daemon_and_skips_foreign_daemon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json as _json

    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    store.save_config(_config("cfg-1", tags=["coding"]))
    runner = _CliRunner()

    calls: list[tuple] = []

    def fake_matching_daemon(ws_arg, method, path, **kw):
        calls.append((method, path, kw.get("json_body")))
        if method == "GET" and path == "/api/v1/system/status":
            return True, 200, {"chassis_home": str(ws.root.resolve())}
        if method == "GET" and path == "/api/v1/configs/cfg-1":
            return True, 200, store.load_config("cfg-1").model_dump(mode="json")
        if method == "PUT" and path == "/api/v1/configs/cfg-1":
            return True, 200, kw["json_body"]
        return True, 404, {"detail": "not found"}

    monkeypatch.setattr("chassis.cli.main._try_daemon_request", fake_matching_daemon)
    res = runner.invoke(_cli_app, ["tag", "add", "fast", "--config", "cfg-1", "--json", "--chassis-home", str(ws.root)])
    assert res.exit_code == 0, res.output
    body = _json.loads(res.output)
    assert body["source"] == "daemon"
    assert body["tags"] == ["coding", "fast"]
    assert [(c[0], c[1]) for c in calls] == [
        ("GET", "/api/v1/system/status"),
        ("GET", "/api/v1/configs/cfg-1"),
        ("PUT", "/api/v1/configs/cfg-1"),
    ]

    foreign = tmp_path / "foreign"
    foreign.mkdir()
    foreign_calls: list[tuple] = []

    def fake_foreign_daemon(ws_arg, method, path, **kw):
        foreign_calls.append((method, path))
        return True, 200, {"chassis_home": str(foreign.resolve())}

    monkeypatch.setattr("chassis.cli.main._try_daemon_request", fake_foreign_daemon)
    res2 = runner.invoke(_cli_app, ["tag", "add", "localonly", "--config", "cfg-1", "--json", "--chassis-home", str(ws.root)])
    assert res2.exit_code == 0, res2.output
    body2 = _json.loads(res2.output)
    assert body2["source"] == "local" and body2["daemon_skipped"]
    assert foreign_calls == [("GET", "/api/v1/system/status")]
    assert "localonly" in store.load_config("cfg-1").tags

    # Daemon-first tag add reads authoritative daemon tags (not stale local disk tags)
    fam_calls: list[tuple] = []

    def fake_authoritative_daemon(ws_arg, method, path, **kw):
        fam_calls.append((method, path, kw.get("json_body")))
        if method == "GET" and path == "/api/v1/system/status":
            return True, 200, {"chassis_home": str(ws.root.resolve())}
        if method == "GET" and path == "/api/v1/configs/cfg-1":
            d = store.load_config("cfg-1").model_dump(mode="json")
            d["tags"] = ["from-daemon"]
            return True, 200, d
        if method == "PUT" and path == "/api/v1/configs/cfg-1":
            return True, 200, kw["json_body"]
        if method == "GET" and path == "/api/v1/families":
            return True, 200, {"families": [{"family_id": "fam-x", "default_tags": ["daemon-fam-tag"]}]}
        if method == "PUT" and path == "/api/v1/families/fam-x/tags":
            return True, 200, {"updated_config_ids": ["cfg-1"]}
        return True, 404, {"detail": "not found"}

    monkeypatch.setattr("chassis.cli.main._try_daemon_request", fake_authoritative_daemon)
    res3 = runner.invoke(_cli_app, ["tag", "add", "extra", "--config", "cfg-1", "--json", "--chassis-home", str(ws.root)])
    assert res3.exit_code == 0, res3.output
    assert _json.loads(res3.output)["tags"] == ["from-daemon", "extra"]

    res4 = runner.invoke(_cli_app, ["tag", "add", "reasoning", "--family", "fam-x", "--json", "--chassis-home", str(ws.root)])
    assert res4.exit_code == 0, res4.output
    body4 = _json.loads(res4.output)
    assert body4["source"] == "daemon"
    assert body4["tags"] == ["daemon-fam-tag", "reasoning"]
    assert body4["updated_config_ids"] == ["cfg-1"]
