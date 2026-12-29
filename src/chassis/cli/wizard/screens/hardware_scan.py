"""Step 1/8: Machine Registration & Hardware/Kernel/CUDA Readiness Audit."""

from __future__ import annotations

import asyncio

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Footer, Header, Static

from chassis.cli.wizard.widgets.hardware_bay_card import HardwareBayCard, P2PBridgeWidget
from chassis.core.models import HardwareProfile
from chassis.hardware.probe import (
    KERNEL_P2P_UNLOCK_URL,
    REBAR_GUIDE_URL,
    UV_INSTALL_URL,
    probe_hardware,
)


def render_readiness_checklist(hw: HardwareProfile) -> str:
    """Render a thorough machine-state & readiness audit with remediation links."""
    rr = hw.runtime_readiness
    lines: list[str] = ["Machine State & Readiness Audit:"]

    # 1. Driver & CUDA stack
    drv = hw.driver_version or "not detected"
    cuda_drv = hw.cuda_version or "n/a"
    nvcc = rr.nvcc_version if (rr and rr.nvcc_version) else "not found (needed for local CUDA builds)"
    c12 = "OK" if (rr and rr.cublas_12_available) else "missing"
    c13 = "OK" if (rr and rr.cublas_13_available) else "missing"
    drv_icon = "✓" if hw.driver_version else "⚠"
    lines.append(f"  {drv_icon} NVIDIA Driver  : {drv}  (Driver CUDA: {cuda_drv})")
    nvcc_icon = "✓" if (rr and rr.nvcc_version) else "⚠"
    lines.append(f"  {nvcc_icon} CUDA Toolkit   : nvcc {nvcc}  |  cuBLAS 12: {c12}  |  cuBLAS 13: {c13}")

    # 2. Resizable BAR (ReBAR)
    if hw.gpus:
        rebar_disabled = [g.pool.upper() for g in hw.gpus if g.rebar_enabled is False]
        rebar_unknown = [g.pool.upper() for g in hw.gpus if g.rebar_enabled is None]
        if rebar_disabled:
            lines.append(
                f"  ⚠ Resizable BAR  : DISABLED on {', '.join(rebar_disabled)} "
                f"— enable Above 4G Decoding + ReBAR in BIOS"
            )
            lines.append(f"      Guide: {REBAR_GUIDE_URL}")
        elif rebar_unknown and len(rebar_unknown) == len(hw.gpus):
            lines.append("  • Resizable BAR  : unknown (BAR1 size not reported by NVML)")
        else:
            lines.append(f"  ✓ Resizable BAR  : ENABLED across all {len(hw.gpus)} GPU(s)")

    # 3. Kernel P2P Unlock (multi-GPU)
    if len(hw.gpus) >= 2:
        mod_type = (rr.kernel_module_type or "unknown") if rr else "unknown"
        if hw.p2p_ready:
            lines.append(f"  ✓ Kernel P2P     : UNLOCKED / READY ({len(hw.p2p_links)} pair(s) OK, module={mod_type})")
        else:
            lines.append(
                f"  ⚠ Kernel P2P     : LOCKED / UNAVAILABLE (module={mod_type}) — multi-GPU configs will auto-gate P2P"
            )
            lines.append(f"      Unlock instructions: {KERNEL_P2P_UNLOCK_URL}")
    elif len(hw.gpus) == 1:
        lines.append("  ✓ Kernel P2P     : single-GPU rig (no inter-GPU P2P unlock required)")

    # 4. CPU & Host RAM
    ram_gib = hw.host_memory.ram_usable_mib / 1024.0
    total_gib = hw.host_memory.ram_total_mib / 1024.0
    lines.append(f"  ✓ Host RAM       : {ram_gib:.1f} / {total_gib:.1f} GiB usable physical RAM")
    if hw.cpu is not None:
        simd = ", ".join(s.upper() for s in hw.cpu.simd_flags[:5]) or "generic"
        lines.append(
            f"  ✓ CPU & SIMD     : {hw.cpu.physical_cores}C/{hw.cpu.logical_cores}T "
            f"(rec. -t {hw.cpu.recommended_threads}, SIMD: {simd}, NUMA: {hw.cpu.numa_nodes})"
        )

    # 5. Build & Runtime Toolchain (needed for git clone + local builds)
    if rr is not None:
        uv_st = "✓ uv" if rr.uv_available else "⚠ uv (will install)"
        git_st = "✓ git" if rr.git_available else "⚠ git (missing)"
        cmake_st = "✓ cmake" if rr.cmake_available else "⚠ cmake (missing)"
        go_st = "✓ go" if rr.go_available else "• go (optional, for llama-swap)"
        bwrap_st = "✓ bwrap" if rr.bwrap_available else "• bwrap (optional sandbox)"
        lines.append(f"  • Toolchain      : {uv_st} | {git_st} | {cmake_st} | {go_st} | {bwrap_st}")
        if not rr.uv_available:
            lines.append(f"      uv docs: {UV_INSTALL_URL}")

        if hw.os_name == "Linux":
            mlock = "unlimited" if rr.memlock_unlimited else f"{rr.memlock_limit_mib or 0} MiB"
            mlock_icon = "✓" if (rr.memlock_unlimited or (rr.memlock_limit_mib or 0) >= 1024) else "⚠"
            glibc = rr.glibc_version or "unknown"
            lines.append(f"  {mlock_icon} Linux Limits   : RLIMIT_MEMLOCK={mlock}  |  glibc={glibc}")

    # 6. Any extra synthesized warnings (e.g. persistence mode, PCIe x4)
    if rr and rr.warnings:
        extra = [
            w for w in rr.warnings
            if "Resizable BAR" not in w and "P2P BAR1 is locked" not in w
        ]
        if extra:
            lines.append("\nAdditional Recommendations:")
            for w in extra:
                lines.append(f"  ⚠ {w}")

    return "\n".join(lines)


class HardwareScanScreen(Screen[None]):
    """Step 1/8: Register 1..N GPUs, CUDA/cuBLAS, Kernel P2P Unlock, ReBAR & Build Toolchain."""

    BINDINGS = [
        ("escape", "go_back", "Back"),
        ("r", "rescan", "Re-scan"),
        ("enter", "go_next", "Next"),
        ("ctrl+n", "go_next", "Next"),
    ]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        with VerticalScroll(classes="wizard-body"):
            yield Static("Step 1/8 — Machine Registration & Readiness Audit", classes="step-title")
            yield Static(
                "Chassis registers your GPUs, CUDA runtime, ReBAR/P2P kernel state, and local build "
                "toolchain. If anything shows ⚠, you can fix it in another terminal and press [R] Re-scan.",
                classes="help-text",
            )
            yield Vertical(id="bay-cards")
            yield Static("Probing hardware & kernel state...", id="readiness-box")
        with Horizontal(classes="nav-bar"):
            yield Button("← Title [Esc]", id="btn-back")
            yield Button("↻ Re-scan [R]", id="btn-rescan")
            yield Button("Next: Workspace [Ctrl+N] →", id="btn-next", variant="primary", disabled=True)
        yield Footer()

    def on_mount(self) -> None:
        if self.app.hardware is not None:  # type: ignore[attr-defined]
            self.run_worker(self._render_hardware(self.app.hardware), exclusive=True)  # type: ignore[attr-defined]
        else:
            self.run_worker(self._run_probe(), exclusive=True)

    async def _run_probe(self) -> None:
        self.query_one("#readiness-box", Static).update("Probing GPUs, CUDA, ReBAR, P2P & toolchain...")
        self.query_one("#btn-next", Button).disabled = True
        hw = await asyncio.to_thread(
            probe_hardware,
            nvml_backend=self.app.nvml_backend,  # type: ignore[attr-defined]
        )
        self.app.hardware = hw  # type: ignore[attr-defined]
        await self._render_hardware(hw)

    async def _render_hardware(self, hw: HardwareProfile) -> None:
        container = self.query_one("#bay-cards", Vertical)
        await container.remove_children()
        if hw.gpus:
            for gpu in hw.gpus:
                await container.mount(HardwareBayCard(gpu, classes="bay-card"))
            await container.mount(P2PBridgeWidget(hw, classes="p2p-bridge"))
        else:
            await container.mount(Static("No NVIDIA GPUs detected — CPU-only / fallback mode."))

        self.query_one("#readiness-box", Static).update(render_readiness_checklist(hw))
        btn = self.query_one("#btn-next", Button)
        btn.disabled = False
        btn.focus()

    def action_go_back(self) -> None:
        self.app.pop_screen()

    def action_rescan(self) -> None:
        self.run_worker(self._run_probe(), exclusive=True)

    def action_go_next(self) -> None:
        if not self.query_one("#btn-next", Button).disabled:
            self.app.push_screen("workspace")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-back":
            self.action_go_back()
        elif event.button.id == "btn-rescan":
            self.action_rescan()
        elif event.button.id == "btn-next":
            self.action_go_next()
