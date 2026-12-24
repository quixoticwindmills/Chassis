"""Hardware Bay Card and P2P Bridge indicator widgets for N-GPU discovery."""

from __future__ import annotations

from textual.widgets import Static

from chassis.core.models import GpuInfo, HardwareProfile


def render_gpu_bay_text(gpu: GpuInfo) -> str:
    """Format a compact tabular Hardware Bay Card string for a discovered GPU."""
    badge = "DISPLAY" if gpu.display_attached else "HEADLESS"
    total_gib = gpu.vram_total_mib / 1024.0
    usable_gib = gpu.vram_usable_mib / 1024.0
    ratio = gpu.vram_usable_mib / max(1, gpu.vram_total_mib)
    filled = max(1, min(20, int(round(ratio * 20))))
    bar = "█" * filled + "░" * (20 - filled)
    pwr = (
        f"{int(gpu.power_min_w)}–{int(gpu.power_max_w)}W"
        if gpu.power_min_w is not None and gpu.power_max_w is not None
        else "n/a"
    )
    pcie = f"PCIe Gen{gpu.pcie_gen}x{gpu.pcie_width}" if gpu.pcie_gen and gpu.pcie_width else "PCIe"
    rebar = (
        "  |  ReBAR: ON"
        if gpu.rebar_enabled is True
        else ("  |  ReBAR: OFF" if gpu.rebar_enabled is False else "")
    )
    numa = f"  |  NUMA {gpu.numa_node}" if gpu.numa_node is not None else ""
    return (
        f"[{gpu.pool.upper()}] {gpu.name} ({gpu.sm_arch})  [{badge}]\n"
        f"  PCI: {gpu.pci_bus_id}  |  {pcie}{rebar}{numa}  |  Power: {pwr}\n"
        f"  VRAM: [{bar}] {usable_gib:5.1f} / {total_gib:5.1f} GiB usable (-{gpu.reserved_headroom_mib} MiB reserve)"
    )


def render_p2p_bridge_text(hw: HardwareProfile) -> str:
    if len(hw.gpus) < 2:
        return "Topology: Single-GPU / CPU mode (no inter-GPU P2P bridge needed)"
    if any(link.nvlink_supported for link in hw.p2p_links):
        return f"P2P Bridge: ═══ NVLINK ({len(hw.p2p_links)} pair(s) OK) ═══"
    if hw.p2p_ready:
        topo = hw.p2p_links[0].topology_level.upper() if hw.p2p_links and hw.p2p_links[0].topology_level else "PCIe"
        return f"P2P BAR1 Bridge: ═══ LINKED via {topo} ({len(hw.p2p_links)} pair(s) OK) ═══"
    return f"P2P BAR1 Bridge: ╌╌╌ AUTO-GATED FALLBACK ({len(hw.p2p_links)} pair(s) without P2P) ╌╌╌"


class HardwareBayCard(Static):
    """Live Hardware Bay Card snapping in as each GPU resolves."""

    def __init__(self, gpu: GpuInfo, **kwargs: object) -> None:
        super().__init__(render_gpu_bay_text(gpu), **kwargs)
        self.gpu = gpu


class P2PBridgeWidget(Static):
    """P2P topology bridge indicator between multi-GPU Hardware Bay Cards."""

    def __init__(self, hw: HardwareProfile, **kwargs: object) -> None:
        super().__init__(render_p2p_bridge_text(hw), **kwargs)
