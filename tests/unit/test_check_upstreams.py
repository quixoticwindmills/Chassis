"""Offline unit tests for scripts/check_upstreams.py and docs/upstream_compat.json."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import httpx
import pytest

from chassis.engines.registry import build_registry

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_upstreams.py"
COMPAT_PATH = REPO_ROOT / "docs" / "upstream_compat.json"


def _load_script_module():
    # scripts/check_upstreams.py still uses v1 names; alias them to v2 before exec.
    import chassis.core.models as _m
    _m.SlotConfig = _m.RunConfig
    _m.SlotGpuBinding = _m.ConfigGpuBinding
    _m.SlotPlacement = _m.ConfigPlacement
    _m.SlotRuntime = _m.ConfigRuntime
    _m.VirtualAlias = type("VirtualAlias", (), {})
    spec = importlib.util.spec_from_file_location("check_upstreams", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_upstream_compat_json_is_valid_and_matches_registry() -> None:
    mod = _load_script_module()
    data = mod.load_compat_file(COMPAT_PATH)
    assert data["schema_version"] == 1
    reg = build_registry()
    known_ids = {m.id for m in reg.list_components()}
    for cid, entry in data["components"].items():
        assert cid in known_ids
        assert entry["repo"] == reg.get_component(cid).provisioning.repo
        assert entry["last_verified_tag"]


@pytest.mark.asyncio
async def test_audit_component_detects_update_and_suspicious_assets(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_script_module()

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "tag_name": "v287",
                "body": "- Breaking: changed --config flag behavior\n- Minor tweak",
                "assets": [
                    {
                        "name": "llama-swap_287_linux_amd64.tar.gz",
                        "browser_download_url": "https://example.test/linux-amd64.tar.gz",
                        "size": 100,
                    },
                    {
                        "name": "llama-swap_287_linux_arm64.tar.gz",
                        "browser_download_url": "https://example.test/linux-arm64.tar.gz",
                        "size": 100,
                    },
                    {
                        "name": "llama-swap_287_windows_amd64.zip",
                        "browser_download_url": "https://example.test/win-amd64.zip",
                        "size": 100,
                    },
                    {
                        "name": "llama-swap_287_checksums.txt",
                        "browser_download_url": "https://example.test/checksums.txt",
                        "size": 50,
                    },
                ],
            },
        )

    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        "chassis.updates.fetcher.httpx.AsyncClient",
        lambda **kw: orig_client(transport=httpx.MockTransport(_handler)),
    )

    res = await mod.audit_component(
        "llama-swap",
        registry=build_registry(),
        compat_entry={"last_verified_tag": "v286"},
    )
    assert res.status == "update_available"
    assert res.latest_tag == "v287"
    assert res.errors == []
    assert all(tm.matched_asset and tm.has_checksum for tm in res.target_matches)
    assert any("Breaking" in h for h in res.release_highlights)


@pytest.mark.asyncio
async def test_audit_component_flags_prebuilt_opportunity_for_uv_or_source(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_script_module()

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "tag_name": "v1.0.0",
                "body": "Now ships prebuilt binaries",
                "assets": [
                    {
                        "name": "tabby-v1.0.0-linux-x86_64-cuda12.tar.gz",
                        "browser_download_url": "https://example.test/tabby.tar.gz",
                        "size": 100,
                    }
                ],
            },
        )

    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        "chassis.updates.fetcher.httpx.AsyncClient",
        lambda **kw: orig_client(transport=httpx.MockTransport(_handler)),
    )

    res = await mod.audit_component(
        "exllamav3:tabbyapi",
        registry=build_registry(),
        compat_entry=None,
    )
    assert res.status == "untracked"
    assert res.prebuilt_opportunity == ["tabby-v1.0.0-linux-x86_64-cuda12.tar.gz"]
