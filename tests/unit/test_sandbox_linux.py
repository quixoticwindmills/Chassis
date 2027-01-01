"""Unit tests for Linux bwrap sandbox mount safety and UDS bridge reliability (Phases 1.6 & 2.2)."""

from __future__ import annotations

import asyncio
import shutil
import socket
import stat
from pathlib import Path

import pytest

from chassis.core.workspace import Workspace
from chassis.worker import sandbox_init
from chassis.worker.sandbox_linux import (
    DEFAULT_TMPFS_SIZE_BYTES,
    MAX_UDS_PATH_BYTES,
    TcpToUdsBridge,
    build_bwrap_argv,
    resolve_uds_path,
)


def _make_workspace(tmp_path: Path) -> Workspace:
    ws = Workspace(tmp_path / "parent" / ".chassis")
    ws.ensure_layout()
    (ws.config_dir / "secrets.env").write_text("CHASSIS_ADMIN_TOKEN=secret\n", encoding="utf-8")
    ws.db_path.write_bytes(b"sqlite")
    return ws


def _mock_which_bwrap(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_which = shutil.which

    def _fake_which(cmd: str) -> str | None:
        if cmd == "bwrap":
            return "/usr/bin/bwrap"
        return orig_which(cmd)

    monkeypatch.setattr(shutil, "which", _fake_which)


def test_bwrap_refuses_workspace_home_parent_mount(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_which_bwrap(monkeypatch)
    ws = _make_workspace(tmp_path)
    sock_dir = tmp_path / "sock"
    sock_dir.mkdir()

    with pytest.raises((PermissionError, ValueError), match="CHASSIS_HOME"):
        build_bwrap_argv(
            engine_argv=["/bin/true"],
            inner_port=18080,
            sock_dir=sock_dir,
            workspace=ws,
            ro_bind_paths=[str(ws.root.parent)],
        )


def test_bwrap_refuses_workspace_home_mount(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_which_bwrap(monkeypatch)
    ws = _make_workspace(tmp_path)
    sock_dir = tmp_path / "sock"
    sock_dir.mkdir()

    with pytest.raises((PermissionError, ValueError), match="CHASSIS_HOME"):
        build_bwrap_argv(
            engine_argv=["/bin/true"],
            inner_port=18080,
            sock_dir=sock_dir,
            workspace=ws,
            ro_bind_paths=[str(ws.root)],
        )


def test_bwrap_refuses_config_and_db_dirs_and_descendants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_which_bwrap(monkeypatch)
    ws = _make_workspace(tmp_path)
    sock_dir = tmp_path / "sock"
    sock_dir.mkdir()

    for forbidden in (
        ws.config_dir,
        ws.config_dir / "secrets.env",
        ws.db_dir,
        ws.db_path,
    ):
        with pytest.raises((PermissionError, ValueError)):
            build_bwrap_argv(
                engine_argv=["/bin/true"],
                inner_port=18080,
                sock_dir=sock_dir,
                workspace=ws,
                ro_bind_paths=[str(forbidden)],
            )


def test_bwrap_allows_models_dir_and_external_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_which_bwrap(monkeypatch)
    ws = _make_workspace(tmp_path)
    sock_dir = tmp_path / "sock"
    sock_dir.mkdir()
    ext_models = tmp_path / "ext_models"
    ext_models.mkdir()

    argv = build_bwrap_argv(
        engine_argv=["/bin/true"],
        inner_port=18080,
        sock_dir=sock_dir,
        workspace=ws,
        ro_bind_paths=[str(ws.models_dir), str(ext_models)],
    )
    assert str(ws.models_dir.resolve()) in argv
    assert str(ext_models.resolve()) in argv
    assert str(ws.config_dir.resolve()) not in argv
    assert str(ws.db_dir.resolve()) not in argv
    assert str(ws.root.resolve()) not in argv
    assert str(ws.root.parent.resolve()) not in argv


def test_bwrap_invokes_sandbox_init_by_script_path_without_module_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_which_bwrap(monkeypatch)
    ws = _make_workspace(tmp_path)
    sock_dir = tmp_path / "sock"
    sock_dir.mkdir()

    argv = build_bwrap_argv(
        engine_argv=["/bin/true"],
        inner_port=18080,
        sock_dir=sock_dir,
        workspace=ws,
        ro_bind_paths=[],
    )
    script_path = str(Path(sandbox_init.__file__).resolve())
    script_parent = str(Path(sandbox_init.__file__).resolve().parent)

    sep_idx = argv.index("--")
    cmd = argv[sep_idx + 1 :]
    assert "-m" not in cmd
    assert cmd[1] == script_path
    assert ["--ro-bind", script_parent, script_parent] == [
        argv[i : i + 3] for i in range(len(argv) - 2) if argv[i : i + 3] == ["--ro-bind", script_parent, script_parent]
    ][0]


def test_bwrap_tmpfs_and_shm_size_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_which_bwrap(monkeypatch)
    ws = _make_workspace(tmp_path)
    sock_dir = tmp_path / "sock"
    sock_dir.mkdir()

    argv = build_bwrap_argv(
        engine_argv=["/bin/true"],
        inner_port=18080,
        sock_dir=sock_dir,
        workspace=ws,
        ro_bind_paths=[],
        shm_size_bytes=512 * 1024 * 1024,
    )
    tmp_idx = argv.index("/tmp")
    assert argv[tmp_idx - 3 : tmp_idx + 1] == [
        "--size",
        str(DEFAULT_TMPFS_SIZE_BYTES),
        "--tmpfs",
        "/tmp",
    ]
    shm_idx = argv.index("/dev/shm")
    assert argv[shm_idx - 3 : shm_idx + 1] == [
        "--size",
        str(512 * 1024 * 1024),
        "--tmpfs",
        "/dev/shm",
    ]


def test_bwrap_resolves_hf_snapshot_blobs_symlink_and_rejects_forbidden_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_which_bwrap(monkeypatch)
    ws = _make_workspace(tmp_path)
    sock_dir = tmp_path / "sock"
    sock_dir.mkdir()

    hf_repo = tmp_path / "hf_cache" / "models--org--demo"
    blobs_dir = hf_repo / "blobs"
    snap_dir = hf_repo / "snapshots" / "abc123"
    blobs_dir.mkdir(parents=True)
    snap_dir.mkdir(parents=True)
    blob_file = blobs_dir / "deadbeef"
    blob_file.write_bytes(b"weights")
    (snap_dir / "model.safetensors").symlink_to("../../blobs/deadbeef")

    argv = build_bwrap_argv(
        engine_argv=["/bin/true"],
        inner_port=18080,
        sock_dir=sock_dir,
        workspace=ws,
        ro_bind_paths=[str(snap_dir)],
    )
    assert str(snap_dir.resolve()) in argv
    assert str(blobs_dir.resolve()) in argv

    # Symlink escaping from a model snapshot into protected config_dir must be rejected.
    evil_snap = tmp_path / "evil_snap"
    evil_snap.mkdir()
    (evil_snap / "leak.bin").symlink_to(ws.config_dir / "secrets.env")
    with pytest.raises((PermissionError, ValueError)):
        build_bwrap_argv(
            engine_argv=["/bin/true"],
            inner_port=18080,
            sock_dir=sock_dir,
            workspace=ws,
            ro_bind_paths=[str(evil_snap)],
        )


def test_resolve_uds_path_long_path_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    short_sock = tmp_path / "w.sock"
    effective, temp_dir = resolve_uds_path(short_sock)
    assert effective == short_sock
    assert temp_dir is None

    long_root = tmp_path / ("a" * 110)
    long_sock = long_root / "w.sock"
    assert len(str(long_sock).encode("utf-8")) > MAX_UDS_PATH_BYTES

    xdg_dir = tmp_path / "xr"
    xdg_dir.mkdir()
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(xdg_dir))

    effective, temp_dir = resolve_uds_path(long_sock)
    try:
        assert temp_dir is not None
        assert len(str(effective).encode("utf-8")) <= MAX_UDS_PATH_BYTES
        assert effective.parent == temp_dir
        assert stat.S_IMODE(temp_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(temp_dir.parent.stat().st_mode) == 0o700
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.asyncio
async def test_uds_bridge_clean_shutdown_with_slow_client_and_long_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    port = _free_tcp_port()
    long_sock = tmp_path / ("b" * 110) / "w.sock"
    bridge = TcpToUdsBridge(host_port=port, uds_path=long_sock, startup_timeout_s=5.0)
    await bridge.start()

    temp_dir = bridge._temp_uds_dir
    assert temp_dir is not None and temp_dir.exists()
    assert len(str(bridge.effective_uds_path).encode("utf-8")) <= MAX_UDS_PATH_BYTES

    # Connect a slow client while the UDS backend does not exist yet (forces connect retry loop).
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    await asyncio.sleep(0.1)
    assert len(bridge._active_tasks) == 1

    # Shutdown must abort the retry loop and close cleanly without hanging or leaking tasks.
    await asyncio.wait_for(bridge.stop(), timeout=1.5)
    assert not bridge._active_tasks
    assert not temp_dir.exists()

    writer.close()
    with pytest.raises((OSError, asyncio.IncompleteReadError)):
        await asyncio.wait_for(reader.readexactly(1), timeout=1.0)
    await writer.wait_closed()


def test_bwrap_rejects_symlink_escape_to_ssh_and_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_which_bwrap(monkeypatch)
    ws = _make_workspace(tmp_path)
    sock_dir = tmp_path / "sock"
    sock_dir.mkdir()
    ssh_dir = tmp_path / "home" / ".ssh"
    ssh_dir.mkdir(parents=True)
    (ssh_dir / "id_rsa").write_bytes(b"key")
    secret = tmp_path / "secret"
    secret.write_bytes(b"s")
    for target in (ssh_dir / "id_rsa", secret):
        model_dir = tmp_path / f"model-{target.name}"
        model_dir.mkdir()
        (model_dir / "model.gguf").symlink_to(target)
        with pytest.raises(PermissionError):
            build_bwrap_argv(engine_argv=["/bin/true"], inner_port=18080, sock_dir=sock_dir,
                             workspace=ws, ro_bind_paths=[str(model_dir)])
    # Symlink inside data_dir (non-db) is allowed
    inside = ws.data_dir / "models" / "inside.gguf"
    inside.parent.mkdir(parents=True, exist_ok=True)
    inside.write_bytes(b"w")
    model_dir = tmp_path / "model-inside"
    model_dir.mkdir()
    (model_dir / "model.gguf").symlink_to(inside)
    argv = build_bwrap_argv(engine_argv=["/bin/true"], inner_port=18080, sock_dir=sock_dir,
                            workspace=ws, ro_bind_paths=[str(model_dir)])
    assert str(inside.parent.resolve()) in argv
