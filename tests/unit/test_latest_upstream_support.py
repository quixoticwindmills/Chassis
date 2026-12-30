"""Tests for latest upstream support: llama.cpp v1.2.0+, llamAmpere v0.9.4+, llama-swap v286+."""

from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path
from typing import Any

import httpx
import pytest

from chassis.core.models import (
    ConfigGpuBinding,
    ConfigPlacement,
    ConfigRuntime,
    GpuInfo,
    HardwareProfile,
    HostMemoryInfo,
    ModelArtifact,
    RunConfig,
)
from chassis.core.workspace import Workspace
from chassis.engines.provisioner import _match_release_asset, _resolve_release_asset_sha256
from chassis.engines.registry import build_registry
from chassis.updates.fetcher import fetch_github_release, stage_candidate_binary


def _hw(*, cuda_version: str | None = "12.8", with_gpu: bool = True) -> HardwareProfile:
    gpus = (
        [
            GpuInfo(
                index=0,
                pool="gpu0",
                name="NVIDIA GeForce RTX 3090",
                gpu_uuid="GPU-0",
                pci_bus_id="0000:01:00.0",
                sm_major=8,
                sm_minor=6,
                sm_arch="sm_86",
                vram_total_mib=24576,
                vram_usable_mib=23552,
            )
        ]
        if with_gpu
        else []
    )
    return HardwareProfile(
        os_name="Linux",
        cuda_version=cuda_version,
        gpus=gpus,
        host_memory=HostMemoryInfo(ram_total_mib=65536, ram_usable_mib=58000, ram_available_mib=48000),
    )


def test_llama_cpp_asset_matching_avoids_cudart_and_respects_cuda_version(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("chassis.engines.provisioner.os.name", "posix")
    monkeypatch.setattr("chassis.engines.provisioner._platform.machine", lambda: "x86_64")

    reg = build_registry()
    manifest = reg.get_manifest("llama.cpp:baseline")
    gh_strat = next(s for s in manifest.provisioning.strategies if s.method == "github_release")

    assets = [
        {"name": "cudart-llama-b13735-bin-ubuntu-cuda-12.8-x64.tar.gz", "url": "https://example/cudart12"},
        {"name": "cudart-llama-b13735-bin-ubuntu-cuda-13.5-x64.tar.gz", "url": "https://example/cudart13"},
        {"name": "llama-b13735-bin-ubuntu-cuda-12.8-x64.tar.gz", "url": "https://example/cuda12"},
        {"name": "llama-b13735-bin-ubuntu-cuda-13.5-arm64.tar.gz", "url": "https://example/cuda13-arm64"},
        {"name": "llama-b13735-bin-ubuntu-cuda-13.5-x64.tar.gz", "url": "https://example/cuda13"},
        {"name": "llama-b13735-bin-ubuntu-x64.tar.gz", "url": "https://example/cpu"},
    ]

    picked_13 = _match_release_asset(assets, gh_strat.asset_patterns, _hw(cuda_version="13.5"))
    assert picked_13 is not None and picked_13["name"] == "llama-b13735-bin-ubuntu-cuda-13.5-x64.tar.gz"

    picked_12 = _match_release_asset(assets, gh_strat.asset_patterns, _hw(cuda_version="12.8"))
    assert picked_12 is not None and picked_12["name"] == "llama-b13735-bin-ubuntu-cuda-12.8-x64.tar.gz"

    picked_cpu = _match_release_asset(assets, gh_strat.asset_patterns, _hw(cuda_version=None, with_gpu=False))
    assert picked_cpu is not None and picked_cpu["name"] == "llama-b13735-bin-ubuntu-x64.tar.gz"


def test_llamampere_v094_prebuilt_asset_matching(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("chassis.engines.provisioner.os.name", "posix")
    monkeypatch.setattr("chassis.engines.provisioner._platform.machine", lambda: "x86_64")

    reg = build_registry()
    manifest = reg.get_manifest("llama.cpp:llamAmpere")
    gh_strat = next(s for s in manifest.provisioning.strategies if s.method == "github_release")

    assets = [
        {"name": "gcc-16_16-20260315.orig.tar.gz", "url": "https://example/gcc"},
        {"name": "llamampere-v0.9.4-linux-x86_64-cuda12-server.tar", "url": "https://example/linux-tar"},
        {"name": "llamampere-v0.9.4-linux-x86_64-cuda12-server.tar.sha256", "url": "https://example/linux-sha"},
        {"name": "llamampere-v0.9.4-windows-x86_64-cuda12-server.zip", "url": "https://example/win-zip"},
    ]

    picked = _match_release_asset(assets, gh_strat.asset_patterns, _hw(cuda_version="12.8"))
    assert picked is not None and picked["name"] == "llamampere-v0.9.4-linux-x86_64-cuda12-server.tar"


@pytest.mark.asyncio
async def test_llama_swap_v286_checksums_txt_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    expected_sha = "a" * 64
    checksum_body = (
        f"{'b' * 64}  llama-swap_286_darwin_arm64.tar.gz\n"
        f"{expected_sha}  llama-swap_286_linux_amd64.tar.gz\n"
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=checksum_body)

    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        "chassis.engines.provisioner.httpx.AsyncClient",
        lambda **kw: orig_client(transport=httpx.MockTransport(_handler)),
    )

    asset = {"name": "llama-swap_286_linux_amd64.tar.gz", "url": "https://example/linux.tar.gz"}
    assets = [
        asset,
        {"name": "llama-swap_286_checksums.txt", "url": "https://example/llama-swap_286_checksums.txt"},
    ]
    sha = await _resolve_release_asset_sha256(asset, assets)
    assert sha == expected_sha


@pytest.mark.asyncio
async def test_fetch_github_release_follows_llama_cpp_nightly_tag_pointer(monkeypatch: pytest.MonkeyPatch) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/releases/latest"):
            return httpx.Response(
                200,
                json={
                    "tag_name": "v1.2.0",
                    "body": "llama.cpp v1.2.0",
                    "assets": [
                        {"name": "nightly-tag.txt", "browser_download_url": "https://example.test/nightly-tag.txt", "size": 7}
                    ],
                },
            )
        if url == "https://example.test/nightly-tag.txt":
            return httpx.Response(200, text="b13368\n")
        if url.endswith("/releases/tags/b13368"):
            return httpx.Response(
                200,
                json={
                    "tag_name": "b13368",
                    "body": "nightly",
                    "assets": [
                        {
                            "name": "llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz",
                            "browser_download_url": "https://example.test/llama.tar.gz",
                            "size": 12345,
                        }
                    ],
                },
            )
        return httpx.Response(404)

    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        "chassis.updates.fetcher.httpx.AsyncClient",
        lambda **kw: orig_client(transport=httpx.MockTransport(_handler)),
    )

    rel = await fetch_github_release("llama.cpp:baseline", repo="ggml-org/llama.cpp")
    assert rel.version == "v1.2.0"
    assert [a["name"] for a in rel.assets] == ["llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz"]


@pytest.mark.asyncio
async def test_stage_candidate_binary_handles_nested_tar_layout(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()

    archive = tmp_path / "llamampere-v0.9.4-linux-x86_64-cuda12-server.tar"
    with tarfile.open(archive, "w") as tf:
        payload = b"#!/bin/sh\necho ok\n"
        info = tarfile.TarInfo(name="llamampere-v0.9.4-linux-x86_64-cuda12-server/llama-server")
        info.size = len(payload)
        info.mode = 0o755
        tf.addfile(info, io.BytesIO(payload))

    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    staged = await stage_candidate_binary(
        workspace=ws,
        component="llama.cpp:llamAmpere",
        version="v0.9.4",
        source=archive,
        binary_relpath="llama-server",
        expected_sha256=sha,
    )
    assert staged.binary_path.is_file()
    assert staged.binary_relpath == "llamampere-v0.9.4-linux-x86_64-cuda12-server/llama-server"


def test_latest_v120_and_llamampere_v094_launch_flags(tmp_path: Path) -> None:
    reg = build_registry()
    hw = _hw(cuda_version="12.8")
    bin_path = tmp_path / "llama-server"
    bin_path.write_text("#!/bin/sh\n")
    art = ModelArtifact(
        artifact_id="sha256:abc",
        name="qwen4",
        path=str(tmp_path / "qwen4.gguf"),
        format="gguf",
        size_bytes=1024,
        n_ctx_train=131072,
    )

    base_slot = RunConfig(
        config_id="base-1",
        artifact_id=art.artifact_id,
        engine_component="llama.cpp:baseline",
        placement=ConfigPlacement(gpus=[ConfigGpuBinding(pool="gpu0", pci_bus_id="0000:01:00.0", gpu_uuid="GPU-0")]),
        runtime=ConfigRuntime(
            n_ctx=8192,
            parallel=1,
            engine_config_overrides={"no_chat_input_special": True, "no_webui": True},
        ),
    )
    synth_dir = tmp_path / "synth"
    synth_dir.mkdir()
    base_spec = reg.get("llama.cpp:baseline").build_launch_spec(base_slot, art, bin_path, 8090, hw, synth_dir, None, {})
    assert "--no-chat-input-special" in base_spec.argv
    assert "--no-webui" in base_spec.argv

    amp_overrides: dict[str, Any] = {
        "ple": str(tmp_path / "ple.gguf"),
        "kv_tier": "auto",
        "attn_sparse": "lsa",
        "lsa_map": "auto",
        "spec_tree": True,
        "moe_cache": "auto",
        "cpu_moe": True,
        "loop_effort_map": "low=1,high=4",
    }
    amp_slot = RunConfig(
        config_id="amp-1",
        artifact_id=art.artifact_id,
        engine_component="llama.cpp:llamAmpere",
        placement=ConfigPlacement(gpus=[ConfigGpuBinding(pool="gpu0", pci_bus_id="0000:01:00.0", gpu_uuid="GPU-0")]),
        runtime=ConfigRuntime(n_ctx=32768, parallel=1, engine_config_overrides=amp_overrides),
    )
    amp_spec = reg.get("llama.cpp:llamAmpere").build_launch_spec(amp_slot, art, bin_path, 8091, hw, synth_dir, None, {})
    for expected in (
        "--ple",
        "--kv-tier",
        "auto",
        "--attn-sparse",
        "lsa",
        "--lsa-map",
        "--spec-tree",
        "--moe-cache",
        "--cpu-moe",
        "--loop-effort-map",
    ):
        assert expected in amp_spec.argv
