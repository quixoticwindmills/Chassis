"""Step 1: Animated Rig-Assembly Boot & Concurrent Background Hardware Scan."""

from __future__ import annotations

import asyncio

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Footer, Header, Static

from chassis.cli.wizard.widgets.hardware_bay_card import HardwareBayCard, P2PBridgeWidget
from chassis.cli.wizard.widgets.rig_assembly import RigAssemblyWidget
from chassis.hardware.probe import probe_hardware


class HardwareScanScreen(Screen[None]):
    """Step 1/8: Probe 1..N GPUs, PCIe/P2P, display headroom, and host RAM concurrently."""

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        with Vertical(classes="wizard-body"):
            yield Static("Step 1/8 — Hardware Discovery & Rig Assembly", classes="step-title")
            yield RigAssemblyWidget(no_anim=self.app.no_anim, id="rig-assembly")  # type: ignore[attr-defined]
            yield VerticalScroll(id="bay-cards")
            yield Static("", id="host-ram-line")
            with Horizontal(classes="nav-bar"):
                yield Button("Next: Workspace →", id="btn-next", variant="primary", disabled=True)
        yield Footer()

    def on_mount(self) -> None:
        self.run_worker(self._run_probe(), exclusive=True)

    async def _run_probe(self) -> None:
        hw = await asyncio.to_thread(
            probe_hardware,
            nvml_backend=self.app.nvml_backend,  # type: ignore[attr-defined]
        )
        self.app.hardware = hw  # type: ignore[attr-defined]
        rig = self.query_one("#rig-assembly", RigAssemblyWidget)
        rig.mark_complete()

        container = self.query_one("#bay-cards", VerticalScroll)
        if hw.gpus:
            for gpu in hw.gpus:
                await container.mount(HardwareBayCard(gpu, classes="bay-card"))
            await container.mount(P2PBridgeWidget(hw, classes="p2p-bridge"))
        else:
            await container.mount(Static("No NVIDIA GPUs detected — CPU-only / fallback mode."))

        ram_gib = hw.host_memory.ram_usable_mib / 1024.0
        total_gib = hw.host_memory.ram_total_mib / 1024.0
        cpu_line = ""
        if hw.cpu is not None:
            simd = ", ".join(s.upper() for s in hw.cpu.simd_flags[:4]) or "generic"
            cpu_line = (
                f"\nCPU: {hw.cpu.physical_cores}C/{hw.cpu.logical_cores}T "
                f"(rec. -t {hw.cpu.recommended_threads}, SIMD: {simd}, NUMA: {hw.cpu.numa_nodes})"
            )
        warn_line = ""
        if hw.runtime_readiness and hw.runtime_readiness.warnings:
            warn_line = "\n⚠ " + "\n⚠ ".join(hw.runtime_readiness.warnings[:3])
        self.query_one("#host-ram-line", Static).update(
            f"Host Memory: {ram_gib:.1f} / {total_gib:.1f} GiB usable physical RAM "
            f"(driver: {hw.driver_version or 'none'}, CUDA: {hw.cuda_version or 'n/a'})"
            f"{cpu_line}{warn_line}"
        )
        self.query_one("#btn-next", Button).disabled = False

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-next":
            self.app.push_screen("workspace")
