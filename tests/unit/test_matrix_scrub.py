"""Unit tests for privacy-scrubbed Performance Matrix, recipe import/export, and clamped power helper."""

from __future__ import annotations

import importlib.util
from importlib.machinery import SourceFileLoader
from pathlib import Path

import pytest

from chassis.bench.matrix import (
    MATRIX_COLUMNS,
    apply_recipe_to_config,
    build_matrix_row,
    export_matrix_csv,
    export_matrix_jsonl,
    export_matrix_markdown,
    export_matrix_tsv,
    export_row_as_recipe,
    import_external_matrix,
)
from chassis.core.models import (
    GpuInfo,
    HardwareProfile,
    HostMemoryInfo,
    ModelArtifact,
    ConfigGpuBinding,
    ConfigPlacement,
)
from chassis.hardware.power import PowerControlError, validate_power_targets

HELPER_SCRIPT = Path(__file__).resolve().parents[2] / "src" / "chassis" / "hardware" / "scripts" / "chassis-priv-helper"


def _hw() -> HardwareProfile:
    return HardwareProfile(
        os_name="Linux",
        driver_version="575.51.02",
        p2p_ready=False,
        gpus=[
            GpuInfo(
                index=0,
                pool="gpu0",
                name="NVIDIA GeForce RTX 3090",
                gpu_uuid="GPU-0000",
                pci_bus_id="0000:09:00.0",
                sm_major=8,
                sm_minor=6,
                sm_arch="sm_86",
                vram_total_mib=24576,
                vram_usable_mib=23552,
                pcie_gen=4,
                pcie_width=16,
                power_min_w=100.0,
                power_max_w=350.0,
                power_default_w=350.0,
            ),
            GpuInfo(
                index=1,
                pool="gpu1",
                name="NVIDIA GeForce RTX 3090",
                gpu_uuid="GPU-1111",
                pci_bus_id="0000:0a:00.0",
                sm_major=8,
                sm_minor=6,
                sm_arch="sm_86",
                vram_total_mib=24576,
                vram_usable_mib=24320,
                pcie_gen=4,
                pcie_width=16,
                power_min_w=100.0,
                power_max_w=350.0,
                power_default_w=350.0,
            ),
        ],
        host_memory=HostMemoryInfo(
            ram_total_mib=65536, ram_usable_mib=58000, ram_available_mib=48000
        ),
    )


def test_matrix_privacy_scrubbing_export_import_and_recipe() -> None:
    row = build_matrix_row(
        hw=_hw(),
        artifact_label="/home/asht/models/Qwen4-35B-A3B 192.168.1.42 hf_secret1234567890",
        artifact_sha256="abcdef0123456789" * 4,
        quant="Q4_K_M",
        trial={
            "engine_component": "llama.cpp:llamAmpere",
            "engine_version": "v0.9.5",
            "offload_strategy": "moe_ram_offload",
            "quality_shortcuts_json": '["kv_quant:sjkvarn3/sjkvarn2"]',
            "n_ctx": 65536,
            "parallel": 1,
            "prompt_fill_tokens": 32768,
            "kv_quant_k": "sjkvarn3",
            "kv_quant_v": "sjkvarn2",
            "power_cap_w": 260,
            "client_ttft_ms": 420.5,
            "client_effective_prefill_tps": 1650.2,
            "client_decode_tps": 78.4,
            "host_peak_rss_mib": 9120,
            "toks_per_watt": 0.3015,
            "sanity_passed": 1,
        },
        gpu_metrics=[
            {
                "gpu_name": "NVIDIA GeForce RTX 3090",
                "vram_total_mib": 24576,
                "peak_vram_mib": 20480,
            }
        ],
    )

    assert set(row.keys()) == set(MATRIX_COLUMNS)
    # Privacy scrubbing must strip home dir, IP, and HF token
    assert "/home/asht" not in row["Model (Repo + SHA)"]
    assert "192.168.1.42" not in row["Model (Repo + SHA)"]
    assert "hf_secret1234567890" not in row["Model (Repo + SHA)"]
    assert row["Sanity Pass"] == "PASS"

    tsv = export_matrix_tsv([row])
    csv_text = export_matrix_csv([row])
    jsonl = export_matrix_jsonl([row])
    md = export_matrix_markdown([row])

    assert "\t" in tsv
    assert "| GPU(s) |" in md
    assert len(import_external_matrix(csv_text, fmt="csv")) == 1
    assert len(import_external_matrix(tsv, fmt="tsv")) == 1
    assert len(import_external_matrix(jsonl, fmt="jsonl")) == 1

    # Recipe export + apply onto local artifact
    recipe = export_row_as_recipe(row)
    assert recipe["engine_component"] == "llama.cpp:llamAmpere"
    assert recipe["kv_quant"] == {"k": "sjkvarn3", "v": "sjkvarn2"}

    local_art = ModelArtifact(
        artifact_id="sha256:local123",
        name="Qwen4-35B",
        path="/models/qwen4.gguf",
        format="gguf",
        size_bytes=20_000_000_000,
        sha256="b" * 64,
    )
    slot = apply_recipe_to_config(
        recipe,
        config_id="imported-qwen4",
        artifact=local_art,
        placement=ConfigPlacement(
            gpus=[ConfigGpuBinding(pool="gpu1", pci_bus_id="0000:0a:00.0", gpu_uuid="GPU-1111")]
        ),
    )
    assert slot.runtime.n_ctx == 65536
    assert slot.runtime.kv_quant.k == "sjkvarn3"
    assert slot.placement.offload_strategy == "moe_ram_offload"
    assert slot.status == "uncalibrated"


def test_power_clamping_psu_cap_and_priv_helper_validation() -> None:
    hw = _hw()

    # Valid within NVML bounds & PSU cap (250 + 250 = 500 <= 550)
    ok = validate_power_targets(hw, {"0000:09:00.0": 250, "0000:0a:00.0": 250}, psu_cap_w=550)
    assert ok == {"0000:09:00.0": 250, "0000:0a:00.0": 250}

    # Exceeds GPU hardware max (350W)
    with pytest.raises(PowerControlError, match="exceeds hardware max"):
        validate_power_targets(hw, {"0000:09:00.0": 450})

    # Below GPU hardware min (100W)
    with pytest.raises(PowerControlError, match="below hardware min"):
        validate_power_targets(hw, {"0000:09:00.0": 80})

    # Exceeds combined rig PSU cap (300 + 300 = 600 > 550)
    with pytest.raises(PowerControlError, match="PSU cap"):
        validate_power_targets(hw, {"0000:09:00.0": 300, "0000:0a:00.0": 300}, psu_cap_w=550)

    # Load src/chassis/hardware/scripts/chassis-priv-helper and verify strict CLI argument rejection
    loader = SourceFileLoader("chassis_priv_helper", str(HELPER_SCRIPT))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    helper_mod = importlib.util.module_from_spec(spec)
    loader.exec_module(helper_mod)

    assert helper_mod.validate_args(["set-power", "0000:09:00.0", "250"]) == ("0000:09:00.0", 250)
    with pytest.raises(ValueError):
        helper_mod.validate_args(["--exec", "rm -rf /"])
    with pytest.raises(ValueError):
        helper_mod.validate_args(["set-power", "not-a-pci-id", "250"])
    with pytest.raises(ValueError):
        helper_mod.validate_args(["set-power", "0000:09:00.0", "9999"])


def test_priv_helper_enforces_root_psu_cap_policy(tmp_path: Path) -> None:
    """Root helper must reject combined GPU wattage exceeding /etc/chassis/power-policy.json."""
    loader = SourceFileLoader("chassis_priv_helper_psu", str(HELPER_SCRIPT))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    helper_mod = importlib.util.module_from_spec(spec)
    loader.exec_module(helper_mod)

    policy = tmp_path / "power-policy.json"
    policy.write_text('{"psu_cap_w": 550}\n', encoding="utf-8")

    class _Pci:
        def __init__(self, bus_id: str) -> None:
            self.busId = bus_id.encode("ascii")

    class _FakePrivNvml:
        def __init__(self) -> None:
            self.limits = {"0000:09:00.0": 350_000, "0000:0a:00.0": 350_000}
            self.order = ["0000:09:00.0", "0000:0a:00.0"]

        def nvmlInit(self) -> None:
            pass

        def nvmlShutdown(self) -> None:
            pass

        def nvmlDeviceGetCount(self) -> int:
            return len(self.order)

        def nvmlDeviceGetHandleByIndex(self, idx: int) -> str:
            return self.order[idx]

        def nvmlDeviceGetHandleByPciBusId(self, pci_b: bytes) -> str:
            return pci_b.decode("ascii")

        def nvmlDeviceGetPciInfo(self, handle: str) -> _Pci:
            return _Pci(handle)

        def nvmlDeviceGetPowerManagementLimitConstraints(self, _handle: str) -> tuple[int, int]:
            return (100_000, 350_000)

        def nvmlDeviceGetPowerManagementLimit(self, handle: str) -> int:
            return self.limits[handle]

        def nvmlDeviceSetPowerManagementLimit(self, handle: str, limit_mw: int) -> None:
            self.limits[handle] = limit_mw

    fake_nvml = _FakePrivNvml()
    # Other GPU is at 350W, requesting 250W -> 600W > 550W PSU cap MUST fail!
    with pytest.raises(ValueError, match="root PSU cap"):
        helper_mod.apply_power_limit(
            "0000:09:00.0", 250, policy_path=policy, nvml_module=fake_nvml, check_ownership=False
        )
    assert fake_nvml.limits["0000:09:00.0"] == 350_000

    # Lowering GPU0 to 200W -> 200 + 350 = 550W <= 550W PSU cap MUST succeed!
    helper_mod.apply_power_limit(
        "0000:09:00.0", 200, policy_path=policy, nvml_module=fake_nvml, check_ownership=False
    )
    assert fake_nvml.limits["0000:09:00.0"] == 200_000
