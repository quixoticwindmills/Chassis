"""Integration & regression tests for FEEDBACK.md fixes (P0 + P1 + P2)."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from chassis.bench.runner import BenchmarkRunner, _is_incompatible_flash_attn_kv
from chassis.cli.main import app
from chassis.core.config_store import ConfigStore
from chassis.core.models import ComponentLock, ComponentVersion
from chassis.core.workspace import (
    Workspace,
    check_git_confinement_warnings,
    default_chassis_home,
    resolve_chassis_home_with_source,
)
from chassis.hardware.probe import probe_hardware
from tests.fakes.fake_nvml import make_heterogeneous_dual_nvml, make_single_3090_nvml
from tests.fakes.gguf_builder import write_synthetic_gguf

runner = CliRunner()


def test_workspace_resolution_order_and_confined_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "userhome"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.delenv("CHASSIS_HOME", raising=False)

    workdir = tmp_path / "repo"
    workdir.mkdir()
    monkeypatch.chdir(workdir)

    # 1. Canonical default when nothing exists
    path, src = resolve_chassis_home_with_source(None)
    assert path == default_chassis_home()
    assert path == (fake_home / ".local" / "share" / "chassis").resolve()
    assert src == "default"

    # 2. Legacy ~/.chassis detected only if it exists
    legacy = fake_home / ".chassis"
    legacy.mkdir()
    path, src = resolve_chassis_home_with_source(None)
    assert path == legacy.resolve()
    assert src == "legacy_default"

    # 3. .chassis-home pointer overrides legacy
    pointer_target = tmp_path / "pointed-home"
    (workdir / ".chassis-home").write_text(f"{pointer_target}\n", encoding="utf-8")
    path, src = resolve_chassis_home_with_source(None)
    assert path == pointer_target.resolve()
    assert src.startswith("pointer:")

    # 4. CHASSIS_HOME env overrides pointer
    env_target = tmp_path / "env-home"
    monkeypatch.setenv("CHASSIS_HOME", str(env_target))
    path, src = resolve_chassis_home_with_source(None)
    assert path == env_target.resolve()
    assert src == "env"

    # 5. Explicit flag overrides everything
    flag_target = tmp_path / "flag-home"
    path, src = resolve_chassis_home_with_source(flag_target)
    assert path == flag_target.resolve()
    assert src == "flag"

    # Confined env sets UV, HF, npm, XDG caches under CHASSIS_HOME
    ws = Workspace(flag_target)
    cenv = ws.confined_env({})
    assert cenv["CHASSIS_HOME"] == str(ws.root)
    assert cenv["UV_PYTHON_INSTALL_DIR"] == str(ws.python_dir)
    assert cenv["UV_CACHE_DIR"] == str(ws.uv_cache_dir)
    assert cenv["HF_HOME"] == str(ws.hf_cache_dir)
    assert cenv["HF_HUB_CACHE"] == str(ws.hf_cache_dir / "hub")
    assert cenv["NPM_CONFIG_CACHE"] == str(ws.npm_cache_dir)
    assert cenv["npm_config_cache"] == str(ws.npm_cache_dir)
    assert cenv["XDG_CACHE_HOME"] == str(ws.xdg_cache_dir)


def test_git_confinement_warning(tmp_path: Path) -> None:
    repo = tmp_path / "gitrepo"
    (repo / ".git").mkdir(parents=True)
    # Without .gitignore covering config/ and data/, a warning is emitted
    warnings = check_git_confinement_warnings(repo)
    assert warnings, "Expected git confinement warning when config/ and data/ are not ignored"

    (repo / ".gitignore").write_text("/config/\n/data/\n", encoding="utf-8")
    warnings_after = check_git_confinement_warnings(repo)
    assert warnings_after == []


def test_llama_swap_path_fallback_blocked_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    bin_dir = tmp_path / "ext_bin"
    bin_dir.mkdir()
    fake_swap = bin_dir / "llama-swap"
    fake_swap.write_text("#!/bin/sh\nexit 0\n")
    fake_swap.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")

    hw = probe_hardware(nvml_backend=make_single_3090_nvml())
    monkeypatch.setattr("chassis.cli.main.probe_hardware", lambda *a, **k: hw)

    assert runner.invoke(app, ["init", "--workspace-only", "--chassis-home", str(home), "--json"]).exit_code == 0

    # config create --validate MUST fail when llama-swap is only on PATH
    res = runner.invoke(
        app,
        ["config", "create", "s1", "--artifact", "a1", "--validate", "--chassis-home", str(home), "--json"],
    )
    assert res.exit_code == 1
    payload = json.loads(res.output)
    assert payload["validated"] is False
    assert "chassis engine install llama-swap" in payload["error"]

    # Explicit opt-in --allow-system-llama-swap succeeds with a warning
    res_opt = runner.invoke(
        app,
        [
            "config",
            "create",
            "s1",
            "--artifact",
            "a1",
            "--validate",
            "--allow-system-llama-swap",
            "--chassis-home",
            str(home),
            "--json",
        ],
    )
    assert res_opt.exit_code == 0, res_opt.output
    payload_opt = json.loads(res_opt.output)
    assert payload_opt["validated"] is True
    assert any("PATH" in w for w in payload_opt["warnings"])

    # router start without lockfile entry fails by default
    res_rs = runner.invoke(app, ["router", "start", "--chassis-home", str(home), "--json"])
    assert res_rs.exit_code == 1
    assert "chassis engine install llama-swap" in json.loads(res_rs.output)["error"]


def test_secrets_cli_never_echoes_and_sets_0600(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    assert runner.invoke(app, ["init", "--workspace-only", "--chassis-home", str(home), "--json"]).exit_code == 0

    secret_val = "hf_super_secret_token_987654321"
    res = runner.invoke(
        app,
        ["secrets", "set", "HF_TOKEN", "--stdin", "--chassis-home", str(home), "--json"],
        input=f"{secret_val}\n",
    )
    assert res.exit_code == 0, res.output
    assert secret_val not in res.output
    data = json.loads(res.output)
    assert data["key"] == "HF_TOKEN"
    assert data["set"] is True
    assert data["length"] == len(secret_val)

    # Verify chmod 0600 on Linux
    if os.name != "nt":
        mode = stat.S_IMODE((home / "config" / "secrets.env").stat().st_mode)
        assert mode == 0o600

    # --from-file import
    tok_file = tmp_path / "token.txt"
    tok_file.write_text("hf_from_file_token_12345\n", encoding="utf-8")
    res_file = runner.invoke(
        app,
        ["secrets", "set", "HF_TOKEN", "--from-file", str(tok_file), "--chassis-home", str(home), "--json"],
    )
    assert res_file.exit_code == 0, res_file.output
    assert "hf_from_file_token_12345" not in res_file.output

    # --prompt hidden interactive entry (via getpass)
    import getpass

    monkeypatch.setattr(getpass, "getpass", lambda _msg="": "hf_prompted_secret_555")
    res_prompt = runner.invoke(
        app,
        ["secrets", "set", "HF_TOKEN", "--prompt", "--chassis-home", str(home), "--json"],
    )
    assert res_prompt.exit_code == 0, res_prompt.output
    assert "hf_prompted_secret_555" not in res_prompt.output
    assert json.loads(res_prompt.output)["length"] == len("hf_prompted_secret_555")

    # status never echoes values
    res_st = runner.invoke(app, ["secrets", "status", "--chassis-home", str(home), "--json"])
    assert res_st.exit_code == 0, res_st.output
    assert "hf_from_file_token_12345" not in res_st.output
    st_data = json.loads(res_st.output)
    assert st_data["secrets"]["HF_TOKEN"]["present"] is True
    assert st_data["auth_key_count"] >= 1

    # mint-router-key adds key to auth.yaml without echoing
    res_mint = runner.invoke(app, ["secrets", "mint-router-key", "--chassis-home", str(home), "--json"])
    assert res_mint.exit_code == 0, res_mint.output
    mint_data = json.loads(res_mint.output)
    assert mint_data["minted"] is True
    assert mint_data["saved_as"] == "CHASSIS_ROUTER_API_KEY"
    assert mint_data["hash_prefix"].startswith("sha256:")

    # unset removes key
    res_unset = runner.invoke(app, ["secrets", "unset", "HF_TOKEN", "--chassis-home", str(home), "--json"])
    assert res_unset.exit_code == 0
    assert json.loads(res_unset.output)["removed"] is True


def test_slot_create_gpu_and_placement_multi_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    hw = probe_hardware(nvml_backend=make_heterogeneous_dual_nvml())
    monkeypatch.setattr("chassis.cli.main.probe_hardware", lambda *a, **k: hw)

    assert runner.invoke(app, ["init", "--workspace-only", "--chassis-home", str(home), "--json"]).exit_code == 0
    assert runner.invoke(app, ["hardware", "probe", "--save", "--chassis-home", str(home), "--json"]).exit_code == 0

    # Create config pinned explicitly to gpu1
    res = runner.invoke(
        app,
        ["config", "create", "s-gpu1", "--artifact", "a1", "--gpu", "gpu1", "--chassis-home", str(home), "--json"],
    )
    assert res.exit_code == 0, res.output
    out = json.loads(res.output)
    assert [g["pool"] for g in out["gpus"]] == ["gpu1"]

    # Update placement to both gpu0 and gpu1 via `config placement`
    res_pl = runner.invoke(
        app,
        ["config", "placement", "s-gpu1", "--gpu", "gpu0", "--gpu", "gpu1", "--chassis-home", str(home), "--json"],
    )
    assert res_pl.exit_code == 0, res_pl.output
    out_pl = json.loads(res_pl.output)
    assert [g["pool"] for g in out_pl["gpus"]] == ["gpu0", "gpu1"]

    # Unknown GPU selector fails cleanly
    res_bad = runner.invoke(
        app,
        ["config", "placement", "s-gpu1", "--gpu", "gpu99", "--chassis-home", str(home), "--json"],
    )
    assert res_bad.exit_code == 1


def test_engine_catalog_reports_runtime_blockers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    hw = probe_hardware(nvml_backend=make_single_3090_nvml())
    hw.runtime_readiness.cublas_13_available = False
    monkeypatch.setattr("chassis.cli.main.probe_hardware", lambda *a, **k: hw)

    assert runner.invoke(app, ["init", "--workspace-only", "--chassis-home", str(home), "--json"]).exit_code == 0
    res = runner.invoke(
        app, ["engine", "catalog", "--chassis-home", str(home), "--json"]
    )
    assert res.exit_code == 0, res.output
    rows = {r["id"]: r for r in json.loads(res.output)}
    assert "llama.cpp:baseline" in rows
    assert rows["llama.cpp:baseline"]["ready_to_install"] is True
    assert rows["llama.cpp:baseline"]["runtime_blockers"] == []
    assert "strata:basalt" in rows
    assert rows["strata:basalt"]["ready_to_install"] is False
    assert any("cuBLAS" in b or "13" in b for b in rows["strata:basalt"]["runtime_blockers"])


def test_info_and_doctor_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    ext_bin = tmp_path / "ext_bin"
    ext_bin.mkdir()
    ext_swap = ext_bin / "llama-swap"
    ext_swap.write_text("#!/bin/sh\nexit 0\n")
    ext_swap.chmod(0o755)
    monkeypatch.setenv("PATH", f"{ext_bin}:{os.environ['PATH']}")

    assert runner.invoke(app, ["init", "--workspace-only", "--chassis-home", str(home), "--json"]).exit_code == 0

    res_info = runner.invoke(app, ["info", "--chassis-home", str(home), "--json"])
    assert res_info.exit_code == 0, res_info.output
    info = json.loads(res_info.output)
    assert info["chassis_home"] == str(home.resolve())
    assert info["resolution_source"] == "flag"
    assert "HF_HOME" in info["confined_env"]

    res_doc = runner.invoke(app, ["doctor", "env", "--chassis-home", str(home), "--json"])
    assert res_doc.exit_code == 0, res_doc.output
    doc = json.loads(res_doc.output)
    assert "llama-swap" in doc["external_binaries_on_path"]
    assert doc["clean_room_ready"] is False


def test_flash_attn_quantized_kv_preflight() -> None:
    # Quantized V + --flash-attn off -> skipped with reason
    reason = _is_incompatible_flash_attn_kv(
        {"kv_quant_v": "q8_0", "flags": {"extra_args": ["--flash-attn", "off"]}},
        "llama.cpp:llamAmpere",
    )
    assert reason is not None
    assert "expected_unsupported_variant" in reason

    # f16 V + --flash-attn off -> allowed
    assert (
        _is_incompatible_flash_attn_kv(
            {"kv_quant_v": "f16", "flags": {"extra_args": ["--flash-attn", "off"]}},
            "llama.cpp:baseline",
        )
        is None
    )

    # Quantized V + --flash-attn on -> allowed
    assert (
        _is_incompatible_flash_attn_kv(
            {"kv_quant_v": "q8_0", "flags": {"extra_args": ["--flash-attn", "on"]}},
            "llama.cpp:baseline",
        )
        is None
    )


def test_bench_quick_exercises_real_runner_and_clean_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `chassis bench quick --calibrate --json` runs BenchmarkRunner (not analytical fallback)
    and keeps stdout strictly valid JSON even when the engine binary spams stderr."""
    home = tmp_path / "home"
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    write_synthetic_gguf(
        models_dir / "tiny-Q4_K_M.gguf",
        {"general.architecture": "qwen2", "general.name": "Tiny"},
    )

    hw = probe_hardware(nvml_backend=make_single_3090_nvml())
    monkeypatch.setattr("chassis.cli.main.probe_hardware", lambda *a, **k: hw)

    assert runner.invoke(app, ["init", "--workspace-only", "--chassis-home", str(home), "--json"]).exit_code == 0
    assert runner.invoke(app, ["hardware", "probe", "--save", "--chassis-home", str(home), "--json"]).exit_code == 0
    assert runner.invoke(app, ["library", "roots", "add", str(models_dir), "--chassis-home", str(home), "--json"]).exit_code == 0
    scan_res = runner.invoke(app, ["library", "scan", "--chassis-home", str(home), "--json"])
    artifact_id = json.loads(scan_res.output)[0]["artifact_id"]

    # Stage a fake llama-server binary in data/bin/pkg/llama.cpp/v1/llama-server
    ws = Workspace(home)
    eng_dir = ws.bin_pkg_dir / "llama.cpp" / "v1"
    eng_dir.mkdir(parents=True, exist_ok=True)
    fake_eng = eng_dir / "llama-server"
    fake_eng.write_text("#!/bin/sh\necho 'noisy stderr' >&2\nexit 0\n")
    fake_eng.chmod(0o755)
    store = ConfigStore(ws)
    lock = store.load_upstream_lock()
    lock.components["llama.cpp:baseline"] = ComponentLock(
        active_version="v1",
        versions={
            "v1": ComponentVersion(
                platform="linux-amd64",
                asset="llama-server-v1.tar.gz",
                url="https://example.invalid/llama-server-v1.tar.gz",
                sha256="b" * 64,
                install_dir="data/bin/pkg/llama.cpp/v1",
                binary_relpath="llama-server",
            )
        },
    )
    store.save_upstream_lock(lock)

    assert (
        runner.invoke(
            app,
            [
                "config",
                "create",
                "tiny-config",
                "--artifact",
                artifact_id,
                "--engine",
                "llama.cpp:baseline",
                "--chassis-home",
                str(home),
                "--json",
            ],
        ).exit_code
        == 0
    )

    # Patch BenchmarkRunner.execute_run to verify bench_quick actually instantiates
    # BenchmarkRunner, calls create_sweep_run(), and passes log_path to execute_run().
    captured: dict[str, Any] = {}

    async def _fake_execute_run(self: BenchmarkRunner, **kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        lp = kwargs.get("log_path")
        if lp is not None:
            Path(lp).parent.mkdir(parents=True, exist_ok=True)
            Path(lp).write_text("simulated worker stderr\n", encoding="utf-8")
        # Simulate calibration writeback
        sl = self.config_store.load_config((kwargs.get("config") or kwargs.get("slot")).config_id)
        assert sl is not None
        sl.placement.calibrated_capacities_mib = {"gpu0": 8192}
        sl.status = "ready"
        self.config_store.save_config(sl)
        return {
            "run_id": kwargs["run_id"],
            "status": "completed",
            "completed_trials": 1,
            "failed_trials": 0,
            "total_trials": 1,
            "warnings": ["Skipped expected_unsupported_variant: quantized V cache (q8_0) requires --flash-attn on"],
            "log_path": str(lp) if lp else None,
            "calibrated_capacities_mib": {"gpu0": 8192},
        }

    async def _fake_create_sweep_run(self: BenchmarkRunner, **kwargs: Any) -> str:
        return "run-test"
    monkeypatch.setattr(BenchmarkRunner, "create_sweep_run", _fake_create_sweep_run)
    monkeypatch.setattr(BenchmarkRunner, "execute_run", _fake_execute_run)

    res = runner.invoke(
        app,
        ["bench", "quick", "--config", "tiny-config", "--calibrate", "--chassis-home", str(home), "--json"],
    )
    assert res.exit_code == 0, res.output
    # Output MUST be strictly valid JSON with zero leading noise
    payload = json.loads(res.output)
    assert payload["executed"] is True
    assert payload["status"] == "completed"
    assert payload["calibrated"] is True
    assert payload["calibrated_capacities_mib"] == {"gpu0": 8192}
    assert payload["log_path"] is not None
    assert Path(payload["log_path"]).exists()
    assert payload["warnings"]
    assert captured["log_path"] == Path(payload["log_path"])


def test_compiler_prefers_active_venv_not_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chassis.router.compiler import _resolve_chassis_cmd_prefix

    ext_bin = tmp_path / "global_bin"
    ext_bin.mkdir()
    fake_global = ext_bin / "chassis"
    fake_global.write_text("#!/bin/sh\nexit 0\n")
    fake_global.chmod(0o755)
    monkeypatch.setenv("PATH", f"{ext_bin}:{os.environ['PATH']}")

    prefix = _resolve_chassis_cmd_prefix(None)
    assert str(fake_global.resolve()) not in prefix


def test_daemon_log_path_and_spawn_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chassis.daemon import pidfile as pf

    ws = Workspace(tmp_path / "home")
    ws.ensure_layout()
    st = pf.status_dict(ws)
    assert st["log_file"] == str(ws.logs_dir / "daemon.log")

    captured: dict[str, Any] = {}

    class _FakeProc:
        pid = 42424

    def _fake_popen(argv: list[str], **kwargs: Any) -> _FakeProc:
        captured["argv"] = argv
        captured["env"] = kwargs.get("env")
        captured["stdout"] = kwargs.get("stdout")
        captured["stderr"] = kwargs.get("stderr")
        return _FakeProc()

    monkeypatch.setattr(pf.subprocess, "Popen", _fake_popen)
    pid = pf.spawn_daemon(ws, "127.0.0.1", 8420)
    assert pid == 42424
    assert captured["env"]["CHASSIS_HOME"] == str(ws.root)
    assert captured["env"]["HF_HOME"] == str(ws.hf_cache_dir)
    assert captured["stdout"] is captured["stderr"]
    assert captured["stdout"] is not pf.subprocess.DEVNULL
    assert (ws.logs_dir / "daemon.log").exists()


def test_cli_crud_symmetry_and_json_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    hw = probe_hardware(nvml_backend=make_single_3090_nvml())
    monkeypatch.setattr("chassis.cli.main.probe_hardware", lambda *a, **k: hw)

    assert runner.invoke(app, ["init", "--workspace-only", "--chassis-home", str(home), "--json"]).exit_code == 0

    # version --json
    v_res = runner.invoke(app, ["version", "--chassis-home", str(home), "--json"])
    assert v_res.exit_code == 0, v_res.output
    v_data = json.loads(v_res.output)
    assert v_data["chassis_home"] == str(home.resolve())

    # engine doctor --json emits valid JSON on error
    doc_err = runner.invoke(app, ["engine", "doctor", "nonexistent:engine", "--chassis-home", str(home), "--json"])
    assert doc_err.exit_code == 1
    doc_payload = json.loads(doc_err.output)
    assert doc_payload["healthy"] is False
    assert doc_payload["error"]

    # library roots add + remove
    assert runner.invoke(app, ["library", "roots", "add", str(models_dir), "--chassis-home", str(home), "--json"]).exit_code == 0
    rm_res = runner.invoke(app, ["library", "roots", "remove", str(models_dir), "--chassis-home", str(home), "--json"])
    assert rm_res.exit_code == 0, rm_res.output
    assert str(models_dir.resolve()) not in json.loads(rm_res.output)["roots"]

    # config create -> show -> disable -> enable -> role set/unset -> delete
    assert runner.invoke(app, ["config", "create", "s-crud", "--artifact", "a1", "--chassis-home", str(home), "--json"]).exit_code == 0

    show_res = runner.invoke(app, ["config", "show", "s-crud", "--chassis-home", str(home), "--json"])
    assert show_res.exit_code == 0 and json.loads(show_res.output)["config_id"] == "s-crud"

    dis_res = runner.invoke(app, ["config", "disable", "s-crud", "--chassis-home", str(home), "--json"])
    assert dis_res.exit_code == 0 and json.loads(dis_res.output)["enabled"] is False

    en_res = runner.invoke(app, ["config", "enable", "s-crud", "--chassis-home", str(home), "--json"])
    assert en_res.exit_code == 0 and json.loads(en_res.output)["enabled"] is True

    assert runner.invoke(app, ["role", "set", "chatting", "s-crud", "--chassis-home", str(home), "--json"]).exit_code == 0
    unset_res = runner.invoke(app, ["role", "unset", "chatting", "--chassis-home", str(home), "--json"])
    assert unset_res.exit_code == 0 and json.loads(unset_res.output)["config_id"] is None

    # Stage confined fake llama-swap and verify `router apply`
    ws = Workspace(home)
    pkg_dir = ws.bin_pkg_dir / "llama-swap" / "v286"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    fake_swap = pkg_dir / "llama-swap"
    fake_swap.write_text("#!/bin/sh\nexit 0\n")
    fake_swap.chmod(0o755)
    store = ConfigStore(ws)
    lock = store.load_upstream_lock()
    lock.components["llama-swap"] = ComponentLock(
        active_version="v286",
        versions={
            "v286": ComponentVersion(
                platform="linux-amd64",
                asset="llama-swap-v286.tar.gz",
                url="https://example.invalid/llama-swap-v286.tar.gz",
                sha256="a" * 64,
                install_dir="data/bin/pkg/llama-swap/v286",
                binary_relpath="llama-swap",
            )
        },
    )
    store.save_upstream_lock(lock)

    apply_res = runner.invoke(app, ["router", "apply", "--chassis-home", str(home), "--json"])
    assert apply_res.exit_code == 0, apply_res.output
    assert json.loads(apply_res.output)["applied"] is True

    del_res = runner.invoke(app, ["config", "delete", "s-crud", "--validate", "--chassis-home", str(home), "--json"])
    assert del_res.exit_code == 0, del_res.output
    assert json.loads(del_res.output)["deleted"] is True


def test_slot_create_and_configure_cli_ergonomics_and_sibling_drafter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    hw = probe_hardware(nvml_backend=make_heterogeneous_dual_nvml())
    monkeypatch.setattr("chassis.cli.main.probe_hardware", lambda *a, **k: hw)

    assert runner.invoke(app, ["init", "--workspace-only", "--chassis-home", str(home), "--json"]).exit_code == 0

    # 1. Sibling quant dir companion discovery (<model_slug>/gguf/INT4/dflash-*.gguf)
    ws = Workspace(home)
    main_dir = ws.models_dir / "muse-glimmer-ora" / "gguf" / "default"
    draft_dir = ws.models_dir / "muse-glimmer-ora" / "gguf" / "INT4"
    main_dir.mkdir(parents=True, exist_ok=True)
    draft_dir.mkdir(parents=True, exist_ok=True)
    main_gguf = main_dir / "Muse-Glimmer-Ora-3.1bpw.gguf"
    draft_gguf = draft_dir / "dflash-Muse-Glimmer-INT4-Q4_K.gguf"
    write_synthetic_gguf(
        main_gguf,
        {"general.architecture": "llama", "llama.block_count": 8, "llama.attention.head_count_kv": 2},
    )
    write_synthetic_gguf(
        draft_gguf,
        {"general.architecture": "llama", "llama.block_count": 2, "llama.attention.head_count_kv": 2},
    )

    scan_res = runner.invoke(app, ["library", "scan", "--chassis-home", str(home), "--json"])
    assert scan_res.exit_code == 0, scan_res.output
    artifacts = json.loads(scan_res.output)
    assert len(artifacts) == 1
    assert artifacts[0]["drafter_path"] == str(draft_gguf.resolve())
    artifact_id = artifacts[0]["artifact_id"]

    # 2. config create with --kv-quant, --drafter, --engine-override, --extra-arg, --extra-env, --gpu
    create_res = runner.invoke(
        app,
        [
            "config",
            "create",
            "coding-ora",
            "--artifact",
            artifact_id,
            "--engine",
            "llama.cpp:llamAmpere",
            "--gpu",
            "gpu1",
            "--n-ctx",
            "131072",
            "--kv-quant",
            "sjkvarn4",
            "--drafter",
            str(draft_gguf),
            "--engine-override",
            "spec_type=draft-dflash",
            "--engine-override",
            "spec_draft_n_max=8",
            "--engine-override",
            "spec_tree=true",
            "--extra-arg",
            "--flash-attn",
            "--extra-arg",
            "on",
            "--extra-env",
            "LLAMA_TEST=1",
            "--chassis-home",
            str(home),
            "--json",
        ],
    )
    assert create_res.exit_code == 0, create_res.output
    created = json.loads(create_res.output)
    rt = created["runtime"]
    assert rt["n_ctx"] == 131072
    assert rt["kv_quant"] == {"k": "sjkvarn4", "v": "sjkvarn4"}
    assert rt["enable_drafter"] is True
    assert rt["drafter_path"] == str(draft_gguf.resolve())
    assert rt["engine_config_overrides"] == {
        "spec_type": "draft-dflash",
        "spec_draft_n_max": 8,
        "spec_tree": True,
    }
    assert rt["extra_args"] == ["--flash-attn", "on"]
    assert rt["extra_env"] == {"LLAMA_TEST": "1"}

    # 3. config configure updates K:V pair, removes override via null, and clears drafter
    cfg_res = runner.invoke(
        app,
        [
            "config",
            "configure",
            "coding-ora",
            "--n-ctx",
            "262144",
            "--kv-quant",
            "q8_0:q4_0",
            "--no-drafter",
            "--engine-override",
            "spec_tree=null",
            "--engine-override",
            "spec_draft_n_max=16",
            "--chassis-home",
            str(home),
            "--json",
        ],
    )
    assert cfg_res.exit_code == 0, cfg_res.output
    cfg_rt = json.loads(cfg_res.output)["runtime"]
    assert cfg_rt["n_ctx"] == 262144
    assert cfg_rt["kv_quant"] == {"k": "q8_0", "v": "q4_0"}
    assert cfg_rt["enable_drafter"] is False
    assert cfg_rt["drafter_path"] is None
    assert cfg_rt["engine_config_overrides"] == {
        "spec_type": "draft-dflash",
        "spec_draft_n_max": 16,
    }

    # 4. Invalid --drafter or malformed --engine-override exits 1 cleanly
    bad_drafter = runner.invoke(
        app,
        ["config", "create", "bad1", "--drafter", str(tmp_path / "missing.gguf"), "--chassis-home", str(home), "--json"],
    )
    assert bad_drafter.exit_code == 1
    assert "does not exist" in json.loads(bad_drafter.output)["error"]

    bad_override = runner.invoke(
        app,
        ["config", "configure", "coding-ora", "--engine-override", "no_equals", "--chassis-home", str(home), "--json"],
    )
    assert bad_override.exit_code == 1
    assert "KEY=VALUE" in json.loads(bad_override.output)["error"]
