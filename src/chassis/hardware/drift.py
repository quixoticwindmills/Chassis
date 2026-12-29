"""Boot-time hardware drift comparison against config/hardware.json."""

from __future__ import annotations

from dataclasses import dataclass, field

from chassis.core.config_store import ConfigStore
from chassis.core.models import HardwareProfile, RunConfig


@dataclass
class HardwareDriftReport:
    drifted: bool = False
    driver_changed: tuple[str | None, str | None] | None = None
    gpus_added: list[str] = field(default_factory=list)
    gpus_removed: list[str] = field(default_factory=list)
    pci_bus_shifts: dict[str, tuple[str, str]] = field(default_factory=dict)
    p2p_changed: tuple[bool, bool] | None = None
    affected_configs: dict[str, list[str]] = field(default_factory=dict)


def _rekey_pool_map(values: dict[str, int], remap: dict[str, str]) -> dict[str, int]:
    """Re-key a pool-indexed dict simultaneously so swaps (gpu0 <-> gpu1) do not collide."""
    return {remap.get(key, key): val for key, val in values.items()}


def detect_hardware_drift(
    previous: HardwareProfile | None,
    current: HardwareProfile,
    configs: list[RunConfig],
) -> tuple[HardwareDriftReport, list[RunConfig]]:
    """Compare live hardware against saved hardware.json and flag affected configs.

    Returns `(report, mutated_configs)` where `mutated_configs` are configs updated in memory
    (caller persists them via ConfigStore).
    """
    report = HardwareDriftReport()
    mutated_configs: list[RunConfig] = []

    current_by_uuid = {g.gpu_uuid: g for g in current.gpus}

    if previous is not None:
        prev_by_uuid = {g.gpu_uuid: g for g in previous.gpus}

        if previous.driver_version != current.driver_version:
            report.driver_changed = (previous.driver_version, current.driver_version)
            report.drifted = True

        for uuid in current_by_uuid:
            if uuid not in prev_by_uuid:
                report.gpus_added.append(uuid)
                report.drifted = True

        for uuid in prev_by_uuid:
            if uuid not in current_by_uuid:
                report.gpus_removed.append(uuid)
                report.drifted = True

        for uuid, cur_gpu in current_by_uuid.items():
            prev_gpu = prev_by_uuid.get(uuid)
            if prev_gpu is not None and prev_gpu.pci_bus_id != cur_gpu.pci_bus_id:
                report.pci_bus_shifts[uuid] = (prev_gpu.pci_bus_id, cur_gpu.pci_bus_id)
                report.drifted = True

        if len(current.gpus) >= 2 and previous.p2p_ready != current.p2p_ready:
            report.p2p_changed = (previous.p2p_ready, current.p2p_ready)
            report.drifted = True

    # Evaluate every config against the live hardware profile & global drift events
    for config in configs:
        if config.status == "disabled":
            continue

        reasons: list[str] = []
        config_changed = False

        if report.driver_changed is not None and config.placement.gpus:
            old_drv, new_drv = report.driver_changed
            reasons.append(f"driver_version_changed:{old_drv}->{new_drv}")

        if report.p2p_changed is not None and len(config.placement.gpus) > 1:
            old_p2p, new_p2p = report.p2p_changed
            reasons.append(f"p2p_status_changed:{old_p2p}->{new_p2p}")

        pool_remap: dict[str, str] = {}
        live_bindings = []
        for binding in config.placement.gpus:
            live_gpu = current_by_uuid.get(binding.gpu_uuid)
            if live_gpu is None:
                reasons.append(f"gpu_missing:{binding.gpu_uuid}")
                report.drifted = True
                continue

            if binding.pci_bus_id != live_gpu.pci_bus_id:
                reasons.append(
                    f"pci_bus_shifted:{binding.gpu_uuid}:{binding.pci_bus_id}->{live_gpu.pci_bus_id}"
                )
                binding.pci_bus_id = live_gpu.pci_bus_id
                config_changed = True
                report.drifted = True

            if binding.pool != live_gpu.pool:
                reasons.append(
                    f"gpu_pool_reindexed:{binding.gpu_uuid}:{binding.pool}->{live_gpu.pool}"
                )
                pool_remap[binding.pool] = live_gpu.pool
                binding.pool = live_gpu.pool
                config_changed = True
                report.drifted = True

            live_bindings.append(live_gpu)

        if pool_remap:
            if config.placement.calibrated_capacities_mib:
                config.placement.calibrated_capacities_mib = _rekey_pool_map(
                    config.placement.calibrated_capacities_mib, pool_remap
                )
            if config.placement.observed_peak_mib:
                config.placement.observed_peak_mib = _rekey_pool_map(
                    config.placement.observed_peak_mib, pool_remap
                )

        for live_gpu in live_bindings:
            calibrated = config.placement.calibrated_capacities_mib.get(live_gpu.pool)
            if calibrated is not None and calibrated > live_gpu.vram_usable_mib:
                reasons.append(
                    f"vram_usable_below_calibrated:{live_gpu.pool}:"
                    f"{live_gpu.vram_usable_mib}<{calibrated}"
                )
                report.drifted = True

        if reasons:
            report.affected_configs[config.config_id] = reasons
            merged_reasons = list(dict.fromkeys([*config.drift_reasons, *reasons]))
            if config.status != "needs_recalibration" or merged_reasons != config.drift_reasons:
                config.status = "needs_recalibration"
                config.drift_reasons = merged_reasons
                config_changed = True
            if config_changed:
                mutated_configs.append(config)

    return report, mutated_configs


def reconcile_hardware_drift(
    store: ConfigStore,
    current: HardwareProfile,
) -> HardwareDriftReport:
    """Load saved hardware.json + configs, detect drift, flag affected configs, and save hardware.json."""
    previous = store.load_hardware()
    configs = store.list_configs()
    report, mutated_configs = detect_hardware_drift(previous, current, configs)

    for config in mutated_configs:
        store.save_config(config)
    store.save_hardware(current)
    return report
