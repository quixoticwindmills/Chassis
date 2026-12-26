"""Parametrized regression tests for strict path validation and traversal defenses."""

from __future__ import annotations

import io
import stat
import tarfile
import zipfile
from pathlib import Path

import pytest

from chassis.bench.runner import load_bench_profile
from chassis.core.config_store import atomic_write_json
from chassis.core.models import ComponentLock, ComponentVersion, UpstreamLock
from chassis.core.paths import safe_resolve_under, validate_safe_segment
from chassis.core.workspace import Workspace, WorkspaceError
from chassis.library.loras import LoraRecord, LoraRegistry
from chassis.library.templates import ChatTemplateRegistry
from chassis.updates.fetcher import (
    _safe_extract_tar,
    _safe_extract_zip,
    sanitize_pkg_segment,
    stage_candidate_binary,
)

BAD_SEGMENTS = [
    "",
    "   ",
    ".",
    "..",
    ".hidden",
    ".meta",
    "../settings",
    "/etc/passwd",
    "a/../../b",
    "a/b",
    "a\\b",
    "..\\etc\\passwd",
    "foo\x00bar",
    "foo\nbar",
    "foo\n",
    "foo\r",
    "foo\tbar",
    "foo bar",
    "-leading-dash",
    "_leading-underscore",
]


@pytest.mark.parametrize("bad", BAD_SEGMENTS)
def test_validate_safe_segment_rejects_bad_inputs(bad: str) -> None:
    with pytest.raises(ValueError, match="test_field"):
        validate_safe_segment(bad, field_name="test_field")


def test_validate_safe_segment_dot_and_length_rules() -> None:
    assert validate_safe_segment("llama-swap_v1.2.3", field_name="ver", allow_dot_inside=True) == "llama-swap_v1.2.3"
    assert validate_safe_segment("my-plugin_1", field_name="id", allow_dot_inside=False) == "my-plugin_1"

    with pytest.raises(ValueError, match="plugin_id"):
        validate_safe_segment("my.plugin", field_name="plugin_id", allow_dot_inside=False)

    with pytest.raises(ValueError, match="max_len"):
        validate_safe_segment("a" * 129, field_name="name", max_len=128)


@pytest.mark.parametrize(
    "parts",
    [
        ("..",),
        ("../settings",),
        ("/etc/passwd",),
        ("\\windows\\system32",),
        ("a/../../b",),
        ("a\\..\\b",),
        ("foo\x00bar",),
        ("",),
        ("sub", ""),
    ],
)
def test_safe_resolve_under_rejects_traversals(tmp_path: Path, parts: tuple[str, ...]) -> None:
    base = tmp_path / "base"
    base.mkdir()
    with pytest.raises(ValueError):
        safe_resolve_under(base, *parts)


def test_safe_resolve_under_allow_self_and_symlink_escape(tmp_path: Path) -> None:
    base = tmp_path / "base"
    base.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    with pytest.raises(ValueError):
        safe_resolve_under(base, allow_self=False)
    assert safe_resolve_under(base, allow_self=True) == base.resolve()

    with pytest.raises(ValueError):
        safe_resolve_under(base, ".", allow_self=False)
    assert safe_resolve_under(base, ".", allow_self=True) == base.resolve()

    escape_link = base / "escape"
    escape_link.symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        safe_resolve_under(base, "escape", "secret.txt")

    valid = safe_resolve_under(base, "sub", "item.yaml")
    assert valid == (base / "sub" / "item.yaml").resolve()


@pytest.mark.parametrize("bad", ["..", ".", "../settings", "/etc/passwd", "a/../../b", "foo\x00bar"])
def test_fetcher_sanitize_pkg_segment_rejects_bad(bad: str) -> None:
    with pytest.raises(ValueError):
        sanitize_pkg_segment(bad)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("comp", "ver", "relpath"),
    [
        ("..", "v1", "bin"),
        ("comp", "..", "bin"),
        ("comp", "v1", "../../evil"),
        ("comp", "v1", "/etc/passwd"),
        ("comp", "v1", "a/../../b"),
        ("comp", "v1", "foo\x00bar"),
        ("comp", "v1", "."),
    ],
)
async def test_stage_candidate_binary_rejects_traversal(
    tmp_path: Path, comp: str, ver: str, relpath: str
) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    sentinel = ws.data_dir / "keep.txt"
    sentinel.write_text("safe", encoding="utf-8")

    src = tmp_path / "dummy.bin"
    src.write_bytes(b"ELF")

    with pytest.raises(ValueError):
        await stage_candidate_binary(
            workspace=ws,
            component=comp,
            version=ver,
            source=src,
            binary_relpath=relpath,
        )
    assert sentinel.is_file()


def _build_tar(path: Path, entries: list[tuple[str, bytes | None, str | None, str | None]]) -> None:
    """Create a tar archive from (name, content, symlink_target, hardlink_target) tuples."""
    with tarfile.open(path, "w:gz") as tf:
        for name, content, sym, lnk in entries:
            info = tarfile.TarInfo(name=name)
            if sym is not None:
                info.type = tarfile.SYMTYPE
                info.linkname = sym
                tf.addfile(info)
            elif lnk is not None:
                info.type = tarfile.LNKTYPE
                info.linkname = lnk
                tf.addfile(info)
            else:
                data = content or b""
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))


@pytest.mark.parametrize(
    "entries",
    [
        [("../escape.txt", b"bad", None, None)],
        [("/etc/passwd", b"bad", None, None)],
        [("a/../../escape.txt", b"bad", None, None)],
        [("sub/link", None, "../../outside", None)],
        [("sub/abslink", None, "/etc/passwd", None)],
        [("sub/hlink", None, None, "../outside")],
    ],
)
def test_safe_extract_tar_rejects_slip_and_escaping_links(tmp_path: Path, entries: list) -> None:
    archive = tmp_path / "bad.tar.gz"
    dest = tmp_path / "dest"
    dest.mkdir()
    _build_tar(archive, entries)

    with pytest.raises(ValueError, match="Unsafe tar"):
        _safe_extract_tar(archive, dest)


def test_safe_extract_tar_allows_valid_archive(tmp_path: Path) -> None:
    archive = tmp_path / "good.tar.gz"
    dest = tmp_path / "dest"
    dest.mkdir()
    _build_tar(
        archive,
        [
            ("bin/tool", b"#!/bin/sh\n", None, None),
            ("bin/tool-alias", None, "tool", None),
        ],
    )
    _safe_extract_tar(archive, dest)
    assert (dest / "bin" / "tool").is_file()


@pytest.mark.parametrize(
    ("name", "data", "is_symlink"),
    [
        ("../escape.txt", b"bad", False),
        ("/etc/passwd", b"bad", False),
        ("a/../../escape.txt", b"bad", False),
        ("sub/link", b"../../outside", True),
        ("sub/abslink", b"/etc/passwd", True),
    ],
)
def test_safe_extract_zip_rejects_slip_and_escaping_symlinks(
    tmp_path: Path, name: str, data: bytes, is_symlink: bool
) -> None:
    archive = tmp_path / "bad.zip"
    dest = tmp_path / "dest"
    dest.mkdir()
    with zipfile.ZipFile(archive, "w") as zf:
        zi = zipfile.ZipInfo(name)
        if is_symlink:
            zi.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zi, data)

    with pytest.raises(ValueError, match="Unsafe zip"):
        _safe_extract_zip(archive, dest)


@pytest.mark.parametrize("bad", ["..", ".", "../settings", "/etc/passwd", "a/../../b", "foo\x00bar"])
def test_lora_registry_rejects_traversal_ids(tmp_path: Path, bad: str) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    reg = LoraRegistry(ws)

    with pytest.raises(ValueError, match="lora_id"):
        reg.get_lora(bad)
    with pytest.raises(ValueError, match="lora_id"):
        reg.delete_lora(bad)


def test_lora_registry_delete_refuses_to_rmtree_loras_dir(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    reg = LoraRegistry(ws)
    sentinel = ws.loras_dir / "keep.gguf"
    sentinel.write_bytes(b"keep")

    rec = LoraRecord(
        lora_id="sneaky",
        name="sneaky",
        format="peft",
        path=str(ws.loras_dir),
        sha256="a" * 64,
    )
    atomic_write_json(ws.loras_dir / "sneaky.meta.json", rec.model_dump(mode="json"))

    assert reg.delete_lora("sneaky") is True
    assert ws.loras_dir.is_dir()
    assert sentinel.is_file()


@pytest.mark.parametrize("bad", ["..", ".", "../settings", "/etc/passwd", "a/../../b", "foo\x00bar"])
def test_template_registry_rejects_traversal_ids(tmp_path: Path, bad: str) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    reg = ChatTemplateRegistry(ws)

    with pytest.raises(ValueError, match="template_id"):
        reg.template_path(bad)
    with pytest.raises(ValueError, match="template_id"):
        reg.meta_path(bad)
    with pytest.raises(ValueError, match="template_id"):
        reg.register_source(bad, "{{ messages[0]['content'] }}", strict=False)
    with pytest.raises(ValueError, match="template_id"):
        reg.get_template(bad)
    with pytest.raises(ValueError, match="template_id"):
        reg.delete_template(bad)


@pytest.mark.parametrize("bad", ["..", ".", "../settings", "/etc/passwd", "a/../../b", "foo\x00bar"])
def test_load_bench_profile_rejects_traversal(tmp_path: Path, bad: str) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    with pytest.raises(ValueError, match="profile_name"):
        load_bench_profile(bad, ws)


def test_load_bench_profile_loads_valid_bundled() -> None:
    profile = load_bench_profile("quick")
    assert profile.name == "quick"


def test_workspace_resolve_venv_rejects_intermediate_dir_symlink_escape(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()

    outside = tmp_path / "outside_venv"
    (outside / "bin").mkdir(parents=True)
    outside_py = outside / "bin" / "python"
    outside_py.write_text("#!/bin/sh\n", encoding="utf-8")

    # Intermediate directory symlink inside data/venvs/ pointing outside
    (ws.venvs_dir / "evil").symlink_to(outside)

    lock = UpstreamLock(
        components={
            "evil-venv": ComponentLock(
                active_version="v1",
                versions={
                    "v1": ComponentVersion(
                        platform="linux-amd64",
                        asset="venv",
                        url="https://example.invalid/venv",
                        sha256="a" * 64,
                        install_dir="data/venvs/evil",
                        binary_relpath="bin/python",
                    )
                },
            ),
            "good-venv": ComponentLock(
                active_version="v1",
                versions={
                    "v1": ComponentVersion(
                        platform="linux-amd64",
                        asset="venv",
                        url="https://example.invalid/venv",
                        sha256="b" * 64,
                        install_dir="data/venvs/good",
                        binary_relpath="bin/python",
                    )
                },
            ),
        }
    )

    with pytest.raises(WorkspaceError, match="outside confined venvs"):
        ws.resolve_component_binary(lock, "evil-venv")

    # Valid venv where only the final bin/python symlink points into data/python/
    py_target = ws.python_dir / "cpython-3.12" / "bin" / "python3"
    py_target.parent.mkdir(parents=True)
    py_target.write_text("#!/bin/sh\n", encoding="utf-8")
    good_bin = ws.venvs_dir / "good" / "bin"
    good_bin.mkdir(parents=True)
    (good_bin / "python").symlink_to(py_target)

    resolved = ws.resolve_component_binary(lock, "good-venv")
    assert resolved == ws.venvs_dir / "good" / "bin" / "python"
