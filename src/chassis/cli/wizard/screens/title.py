"""Dedicated 4-second animated Title Screen with background hardware pre-scan and Start button."""

from __future__ import annotations

import asyncio
import contextlib

from textual.app import ComposeResult
from textual.containers import Center, Middle, Vertical
from textual.screen import Screen
from textual.widgets import Button, Footer, Static

from chassis.cli.wizard.widgets.rig_assembly import RigAssemblyWidget
from chassis.hardware.probe import probe_hardware


class TitleScreen(Screen[None]):
    """Opening splash screen: 4-second Chassis assembly animation + Start Setup button."""

    BINDINGS = [
        ("enter", "start_setup", "Start"),
        ("space", "start_setup", "Start"),
    ]

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self._probe_done = False
        self._anim_done = False
        self._skip_event = asyncio.Event()

    def compose(self) -> ComposeResult:
        with Middle(id="title-middle"), Vertical(id="title-box"):
            with Center():
                yield RigAssemblyWidget(no_anim=self.app.no_anim, id="rig-assembly")  # type: ignore[attr-defined]
            with Center():
                yield Static("Pre-scanning GPUs, CUDA & toolchain in background...", id="title-status")
            with Center():
                yield Button(
                    "Start Setup [Enter] →",
                    id="btn-start",
                    variant="primary",
                    disabled=not self.app.no_anim,  # type: ignore[attr-defined]
                )
        yield Footer()

    def on_mount(self) -> None:
        self.run_worker(self._run_intro_and_probe(), exclusive=True)

    async def _run_intro_and_probe(self) -> None:
        hw = await asyncio.to_thread(
            probe_hardware,
            nvml_backend=self.app.nvml_backend,  # type: ignore[attr-defined]
        )

        self.app.hardware = hw  # type: ignore[attr-defined]
        self._probe_done = True

        # Enable Start immediately once hardware probing completes so users can skip the intro sleep
        btn = self.query_one("#btn-start", Button)
        btn.disabled = False
        btn.focus()

        if not self.app.no_anim and not self._skip_event.is_set():  # type: ignore[attr-defined]
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._skip_event.wait(), timeout=4.0)

        self._anim_done = True
        rig = self.query_one("#rig-assembly", RigAssemblyWidget)
        rig.mark_complete()

        gpu_summary = (
            f"{len(hw.gpus)} NVIDIA GPU(s) detected ({sum(g.vram_total_mib for g in hw.gpus) / 1024:.0f} GiB VRAM)"
            if hw.gpus
            else "CPU-only mode (no NVIDIA GPUs detected)"
        )
        self.query_one("#title-status", Static).update(
            f"Ready — {gpu_summary} · Driver {hw.driver_version or 'none'} · CUDA {hw.cuda_version or 'n/a'}"
        )

    def action_start_setup(self) -> None:
        self._skip_event.set()
        btn = self.query_one("#btn-start", Button)
        if self._probe_done or not btn.disabled:
            self.app.push_screen("hardware_scan")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-start":
            self.action_start_setup()
