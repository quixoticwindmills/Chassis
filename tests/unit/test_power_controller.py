"""Unit tests for hardened Linux chassis-priv-helper and PowerController (Phase 1.5)."""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import json
import os
import stat
import subprocess
import types
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from chassis.core.models import GpuInfo, HardwareProfile, HostMemoryInfo, SettingsConfig
from chassis.core.recovery import RecoveryJournalManager
from chassis.core.workspace import Workspace
from chassis.hardware.power import (
    LinuxSudoersPowerController,
    NoopPowerController,
    PowerControlError,
    bundled_priv_helper_sha256,
    render_sudoers_snippet,
    validate_power_targets,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
HELPER_SCRIPT = REPO_ROOT / "src" / "chassis" / "hardware" / "scripts" / "chassis-priv-helper"


def _load_helper_module() -> types.ModuleType:
    loader = importlib.machinery.SourceFileLoader("chassis_priv_helper", str(HELPER_SCRIPT))
    spec = importlib.util.spec_from_loader("chassis_priv_helper", loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def _dual_gpu_hw(
    *,
    min0: float = 100.0,
    max0: float = 350.0,
    default0: float = 300.0,
    min1: float = 100.0,
    max1: float = 350.0,
    default1: float = 300.0,
) -> HardwareProfile:
    return HardwareProfile(
        os_name="Linux",
        driver_version="575.51.02",
        gpus=[
            GpuInfo(
                index=0,
                pool="gpu0",
                name="RTX 3090",
                gpu_uuid="GPU-00000000-0000-0000-0000-000000000001",
                pci_bus_id="0000:09:00.0",
                sm_major=8,
                sm_minor=6,
                sm_arch="sm_86",
                vram_total_mib=24576,
                vram_usable_mib=23552,
                power_min_w=min0,
                power_max_w=max0,
                power_default_w=default0,
            ),
            GpuInfo(
                index=1,
                pool="gpu1",
                name="RTX 3090",
                gpu_uuid="GPU-00000000-0000-0000-0000-000000000002",
                pci_bus_id="0000:0a:00.0",
                sm_major=8,
                sm_minor=6,
                sm_arch="sm_86",
                vram_total_mib=24576,
                vram_usable_mib=23552,
                power_min_w=min1,
                power_max_w=max1,
                power_default_w=default1,
            ),
        ],
        host_memory=HostMemoryInfo(
            ram_total_mib=65536, ram_usable_mib=58000, ram_available_mib=48000
        ),
    )


class _FakePciInfo:
    def __init__(self, bus_id: str) -> None:
        self.busId = bus_id.encode("ascii")


class _FakeNvml:
    def __init__(self, gpus: dict[str, dict[str, int]]) -> None:
        # gpus: {pci: {"min_w": ..., "max_w": ..., "limit_w": ...}}
        self.gpus = {k: dict(v) for k, v in gpus.items()}
        self.order = list(self.gpus.keys())
        self.set_calls: list[tuple[str, int]] = []

    def nvmlInit(self) -> None:
        pass

    def nvmlShutdown(self) -> None:
        pass

    def nvmlDeviceGetCount(self) -> int:
        return len(self.order)

    def nvmlDeviceGetHandleByIndex(self, idx: int) -> str:
        return self.order[idx]

    def nvmlDeviceGetHandleByPciBusId(self, bus_id: bytes) -> str:
        pci = bus_id.decode("ascii").lower()
        if pci not in self.gpus:
            raise KeyError(f"Unknown GPU {pci}")
        return pci

    def nvmlDeviceGetPciInfo(self, handle: str) -> _FakePciInfo:
        return _FakePciInfo(handle)

    def nvmlDeviceGetPowerManagementLimitConstraints(self, handle: str) -> tuple[int, int]:
        g = self.gpus[handle]
        return g["min_w"] * 1000, g["max_w"] * 1000

    def nvmlDeviceGetPowerManagementLimit(self, handle: str) -> int:
        return self.gpus[handle]["limit_w"] * 1000

    def nvmlDeviceSetPowerManagementLimit(self, handle: str, limit_mw: int) -> None:
        watts = limit_mw // 1000
        self.gpus[handle]["limit_w"] = watts
        self.set_calls.append((handle, watts))


# ---------------------------------------------------------------------------
# chassis-priv-helper tests
# ---------------------------------------------------------------------------


def test_helper_shebang_isolated_mode() -> None:
    first_line = HELPER_SCRIPT.read_text(encoding="utf-8").splitlines()[0]
    assert first_line == "#!/usr/bin/python3 -I"


def test_helper_pci_validation_and_domain_normalization() -> None:
    mod = _load_helper_module()

    assert mod._norm_pci("0000:09:00.0") == "0000:09:00.0"
    assert mod._norm_pci("00000000:09:00.0") == "0000:09:00.0"
    assert mod._norm_pci("0000000a:01:02.7") == "000a:01:02.7"
    assert mod._norm_pci("09:00.0") == "0000:09:00.0"
    assert mod._norm_pci(b"00000000:0A:00.3\x00") == "0000:0a:00.3"

    for bad in ("0000:09:00.8", "0000:09:00.f", "0000:09:00.a", "not-a-pci", "0000:09:00.0;id"):
        with pytest.raises(ValueError, match="Invalid PCI Bus ID"):
            mod._norm_pci(bad)


def test_helper_validate_batch_args_and_15w_floor() -> None:
    mod = _load_helper_module()

    # Single-GPU backward compat + new 15W floor
    assert mod.validate_args(["set-power", "0000:09:00.0", "15"]) == ("0000:09:00.0", 15)
    assert mod.validate_args(["set-power", "00000000:09:00.0", "250"]) == ("0000:09:00.0", 250)

    with pytest.raises(ValueError, match="outside hard safety bounds"):
        mod.validate_args(["set-power", "0000:09:00.0", "14"])

    with pytest.raises(ValueError, match="Invalid PCI Bus ID"):
        mod.validate_args(["set-power", "0000:09:00.8", "200"])

    # Batch forms
    assert mod.validate_batch_args(
        ["set-power", "--batch", "0000:09:00.0=200", "00000000:0a:00.0=350"]
    ) == [("0000:09:00.0", 200), ("0000:0a:00.0", 350)]
    assert mod.validate_batch_args(["--batch", "09:00.0=150", "0a:00.0=250"]) == [
        ("0000:09:00.0", 150),
        ("0000:0a:00.0", 250),
    ]

    with pytest.raises(ValueError, match="Duplicate PCI Bus ID"):
        mod.validate_batch_args(["set-power", "--batch", "0000:09:00.0=200", "0000:09:00.0=250"])


def test_helper_policy_symlink_and_ownership_checks(tmp_path: Path) -> None:
    mod = _load_helper_module()

    real_policy = tmp_path / "policy.json"
    real_policy.write_text(json.dumps({"psu_cap_w": 500}), encoding="utf-8")
    link_policy = tmp_path / "link-policy.json"
    link_policy.symlink_to(real_policy)

    with pytest.raises(ValueError, match="must not be a symlink"):
        mod._load_psu_cap_w(link_policy, check_ownership=False)

    # Non-root owner rejected when check_ownership=True
    if os.geteuid() != 0:
        with pytest.raises(ValueError, match="root-owned"):
            mod._load_psu_cap_w(real_policy, check_ownership=True)


def test_helper_nvml_atomic_multi_gpu_swap_and_order(tmp_path: Path) -> None:
    mod = _load_helper_module()

    policy = tmp_path / "power-policy.json"
    policy.write_text(json.dumps({"psu_cap_w": 550}), encoding="utf-8")
    lock = tmp_path / "helper.lock"

    nvml = _FakeNvml(
        {
            "0000:09:00.0": {"min_w": 100, "max_w": 350, "limit_w": 300},
            "0000:0a:00.0": {"min_w": 100, "max_w": 350, "limit_w": 250},
        }
    )

    # Simultaneously lower GPU0 (300 -> 200) and raise GPU1 (250 -> 350): sum == 550W == cap
    # GPU0 lowering MUST be applied before GPU1 raising.
    mod.apply_power_limits_batch(
        {"0000:0a:00.0": 350, "0000:09:00.0": 200},
        policy_path=policy,
        lock_path=lock,
        nvml_module=nvml,
        check_ownership=False,
    )
    assert nvml.set_calls == [("0000:09:00.0", 200), ("0000:0a:00.0", 350)]

    # Exceeding cap rejects atomically with zero writes
    nvml.set_calls.clear()
    with pytest.raises(ValueError, match="exceed root PSU cap"):
        mod.apply_power_limits_batch(
            {"0000:09:00.0": 300, "0000:0a:00.0": 300},
            policy_path=policy,
            lock_path=lock,
            nvml_module=nvml,
            check_ownership=False,
        )
    assert nvml.set_calls == []


def test_helper_nvidia_smi_fallback_enforces_aggregate_psu_cap(tmp_path: Path) -> None:
    mod = _load_helper_module()

    policy = tmp_path / "power-policy.json"
    policy.write_text(json.dumps({"psu_cap_w": 550}), encoding="utf-8")
    lock = tmp_path / "helper.lock"
    fake_smi = tmp_path / "nvidia-smi"
    fake_smi.write_text("#!/bin/sh\n", encoding="utf-8")

    calls: list[list[str]] = []

    def _runner(cmd: list[str], **kwargs):  # type: ignore[no-untyped-def]
        calls.append(cmd)
        if "--query-gpu=pci.bus_id,power.limit" in cmd:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout="00000000:09:00.0, 300.00\n00000000:0a:00.0, 250.00\n",
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    # Force pynvml ImportError so nvidia-smi fallback executes
    with patch.dict("sys.modules", {"pynvml": None}):
        # Single raise to 310W pushes total to 310 + 250 = 560W > 550W cap
        with pytest.raises(ValueError, match="exceed root PSU cap"):
            mod.apply_power_limits_batch(
                {"0000:09:00.0": 310},
                policy_path=policy,
                lock_path=lock,
                nvml_module=None,
                check_ownership=False,
                nvidia_smi_path=fake_smi,
                subprocess_runner=_runner,
            )
        assert len(calls) == 1
        assert calls[0][0] == str(fake_smi)

        # Atomic batch swap (09: 300->200, 0a: 250->350) succeeds, lowering first
        calls.clear()
        mod.apply_power_limits_batch(
            {"0000:0a:00.0": 350, "0000:09:00.0": 200},
            policy_path=policy,
            lock_path=lock,
            nvml_module=None,
            check_ownership=False,
            nvidia_smi_path=fake_smi,
            subprocess_runner=_runner,
        )
        assert calls[1] == [str(fake_smi), "-i", "0000:09:00.0", "-pl", "200"]
        assert calls[2] == [str(fake_smi), "-i", "0000:0a:00.0", "-pl", "350"]


# ---------------------------------------------------------------------------
# PowerController tests
# ---------------------------------------------------------------------------


def test_bundled_sha256_and_render_sudoers_snippet() -> None:
    expected = hashlib.sha256(HELPER_SCRIPT.read_bytes()).hexdigest()
    assert bundled_priv_helper_sha256() == expected

    snippet = render_sudoers_snippet(user="alice")
    assert f"alice ALL=(root) NOPASSWD: sha256:{expected} " in snippet
    assert "set-power *" in snippet

    custom = render_sudoers_snippet(user="bob", expected_sha256="deadbeef")
    assert "bob ALL=(root) NOPASSWD: sha256:deadbeef " in custom


def test_validate_power_targets_ceil_floor_pci_and_live_limits() -> None:
    hw = _dual_gpu_hw(min0=100.2, max0=349.8, default0=300.0, default1=300.0)

    # ceil(100.2) == 101
    with pytest.raises(PowerControlError, match="below hardware min 101W"):
        validate_power_targets(hw, {"0000:09:00.0": 100})
    assert validate_power_targets(hw, {"0000:09:00.0": 101}) == {"0000:09:00.0": 101}

    # floor(349.8) == 349
    with pytest.raises(PowerControlError, match="exceeds hardware max 349W"):
        validate_power_targets(hw, {"0000:09:00.0": 350})
    assert validate_power_targets(hw, {"0000:09:00.0": 349}) == {"0000:09:00.0": 349}

    # PCI function nibble validation (.8 / .f rejected)
    for bad_pci in ("0000:09:00.8", "0000:09:00.f"):
        with pytest.raises(PowerControlError, match="Invalid PCI Bus ID"):
            validate_power_targets(hw, {bad_pci: 200})

    # Live current_limits_w overrides power_default_w (300W default vs 200W live)
    assert validate_power_targets(
        hw,
        {"0000:09:00.0": 300},
        current_limits_w={"0000:0a:00.0": 200},
        psu_cap_w=500,
    ) == {"0000:09:00.0": 300}

    # Atomic multi-GPU swap succeeds even when defaults sum to 600W > 550W cap
    assert validate_power_targets(
        hw,
        {"0000:09:00.0": 200, "0000:0a:00.0": 349},
        psu_cap_w=550,
    ) == {"0000:09:00.0": 200, "0000:0a:00.0": 349}


def test_verify_helper_checks_symlink_uid_mode_and_sha256(tmp_path: Path) -> None:
    helper = tmp_path / "chassis-priv-helper"
    helper.write_text("#!/usr/bin/python3 -I\n", encoding="utf-8")
    digest = hashlib.sha256(helper.read_bytes()).hexdigest()

    link = tmp_path / "helper-link"
    link.symlink_to(helper)

    # Symlink rejected
    with pytest.raises(PowerControlError, match="must not be a symlink"):
        LinuxSudoersPowerController(helper_path=link, check_ownership=False).verify_helper()

    # Non-root UID rejected
    fake_non_root = os.stat_result((stat.S_IFREG | 0o755, 0, 0, 1, 1000, 1000, 10, 0, 0, 0))
    with (
        patch("chassis.hardware.power.os.lstat", return_value=fake_non_root),
        pytest.raises(PowerControlError, match="must be root-owned"),
    ):
        LinuxSudoersPowerController(helper_path=helper, check_ownership=True).verify_helper()

    # Group/world-writable rejected
    fake_writable = os.stat_result((stat.S_IFREG | 0o775, 0, 0, 1, 0, 0, 10, 0, 0, 0))
    with (
        patch("chassis.hardware.power.os.lstat", return_value=fake_writable),
        pytest.raises(PowerControlError, match="must not be group/world-writable"),
    ):
        LinuxSudoersPowerController(helper_path=helper, check_ownership=True).verify_helper()

    # Valid root-owned 0755, wrong SHA-256 rejected
    fake_ok = os.stat_result((stat.S_IFREG | 0o755, 0, 0, 1, 0, 0, 10, 0, 0, 0))
    with patch("chassis.hardware.power.os.lstat", return_value=fake_ok):
        with pytest.raises(PowerControlError, match="SHA-256 mismatch"):
            LinuxSudoersPowerController(
                helper_path=helper, expected_sha256="0" * 64, check_ownership=True
            ).verify_helper()

        # Missing SHA-256 rejected when require_sha256=True
        with pytest.raises(PowerControlError, match="SHA-256 pin is required"):
            LinuxSudoersPowerController(
                helper_path=helper,
                expected_sha256=None,
                require_sha256=True,
                check_ownership=True,
            ).verify_helper()

        # Matching SHA-256 passes
        LinuxSudoersPowerController(
            helper_path=helper,
            expected_sha256=digest,
            require_sha256=True,
            check_ownership=True,
        ).verify_helper()


@pytest.mark.asyncio
async def test_apply_power_limits_async_batch_and_recovery_flag(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    journal = RecoveryJournalManager(ws)

    helper = tmp_path / "chassis-priv-helper"
    helper.write_text("#!/usr/bin/python3 -I\n", encoding="utf-8")
    digest = hashlib.sha256(helper.read_bytes()).hexdigest()

    hw = _dual_gpu_hw(default0=300.0, default1=250.0)
    ctrl = LinuxSudoersPowerController(
        helper_path=helper,
        expected_sha256=digest,
        recovery_journal=journal,
        settings=SettingsConfig(power_psu_cap_w=550),
        check_ownership=False,
    )

    fake_proc = MagicMock()
    fake_proc.returncode = 0
    fake_proc.communicate = AsyncMock(return_value=(b"", b""))
    fake_proc.kill = MagicMock()

    with patch("chassis.hardware.power.asyncio.create_subprocess_exec", AsyncMock(return_value=fake_proc)) as mock_exec:
        # record_recovery=False leaves recovery_journal.json untouched
        res = await ctrl.apply_power_limits(
            hw,
            {"0000:0a:00.0": 350, "0000:09:00.0": 200},
            current_limits_w={"0000:09:00.0": 300, "0000:0a:00.0": 250},
            record_recovery=False,
        )
        assert not ws.recovery_journal_json.exists()
        assert res["0000:09:00.0"].applied_w == 200
        assert res["0000:0a:00.0"].applied_w == 350

        # Lowering (09: 300->200) ordered before raising (0a: 250->350)
        called_argv = list(mock_exec.call_args.args)
        assert called_argv == [
            "sudo",
            "-n",
            str(helper),
            "set-power",
            "--batch",
            "0000:09:00.0=200",
            "0000:0a:00.0=350",
        ]

        # record_recovery=True records baselines in recovery_journal.json
        await ctrl.set_power_limit(
            hw,
            "0000:09:00.0",
            220,
            current_limits_w={"0000:09:00.0": 300, "0000:0a:00.0": 250},
            record_recovery=True,
        )
        loaded = journal.load()
        assert loaded.baseline_power_limits_w == {"0000:09:00.0": 300}


@pytest.mark.asyncio
async def test_noop_power_controller_apply_raises() -> None:
    noop = NoopPowerController()
    hw = _dual_gpu_hw()
    with pytest.raises(PowerControlError, match="Power limiting is disabled"):
        await noop.apply_power_limits(hw, {"0000:09:00.0": 200})
