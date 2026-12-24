"""Step 6/8: Opt-In GPU Power Limiting / Profiles & Linux bwrap Worker Sandboxing."""

from __future__ import annotations

import os
import shutil

from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Checkbox, Footer, Header, Input, Static

from chassis.cli.wizard.state import build_default_power_profiles


class PowerSandboxScreen(Screen[None]):
    """Step 6/8: Configure opt-in GPU power tuning/profiles and opt-in Linux bwrap sandboxing."""

    def compose(self) -> ComposeResult:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        hw = self.app.hardware  # type: ignore[attr-defined]

        bwrap_path = shutil.which("bwrap") if os.name == "posix" else None
        bwrap_available = bool(bwrap_path)
        if os.name != "posix":
            bwrap_note = "Linux-only (Windows uses Job Object containment automatically)"
        elif bwrap_path:
            bwrap_note = f"bwrap detected at {bwrap_path}"
        else:
            bwrap_note = "bwrap not found on PATH (install bubblewrap to enable offline worker sandboxing)"

        power_preview_lines: list[str] = []
        if hw and hw.gpus:
            profiles = build_default_power_profiles(hw)
            for prof in profiles:
                caps = ", ".join(f"{pci[-7:]}={w}W" for pci, w in prof.limits_w.items())
                power_preview_lines.append(f"  • {prof.label:<10}: {caps}")
        else:
            power_preview_lines.append("  • Profiles will be seeded when NVIDIA GPUs are probed.")

        yield Header(show_clock=False)
        with VerticalScroll(classes="wizard-body"):
            yield Static("Step 6/8 — Power Tuning & Worker Sandboxing", classes="step-title")

            yield Static(
                "GPU Power Limiting & Profiles (read-only wattage/thermal telemetry works with ZERO sudo):"
            )
            yield Checkbox(
                "Enable opt-in GPU power limiting & named Power Profiles (Silent / Balanced / Max Perf)",
                value=cfg.power_enabled,
                id="chk-power",
            )
            yield Static(
                "Auto-clamped default profiles seeded from live NVML bounds (editable in Settings, switchable in Rig):\n"
                + "\n".join(power_preview_lines),
                id="power-preview",
            )
            yield Static("Optional combined rig PSU cap in Watts (enforced by clamped chassis-priv-helper):")
            yield Input(
                value=str(cfg.power_psu_cap_w) if cfg.power_psu_cap_w is not None else "",
                placeholder="e.g. 650 (leave blank for per-GPU NVML limits only)",
                id="input-psu-cap",
            )

            yield Static(f"\nLinux Worker Sandboxing ({bwrap_note}):")
            yield Checkbox(
                "Enable Linux bwrap --unshare-net offline worker sandboxing by default (zero kernel egress)",
                value=bwrap_available and cfg.sandbox_profile == "linux_bwrap_offline",
                disabled=not bwrap_available,
                id="chk-sandbox",
            )
            yield Static("", id="error-banner", classes="error-banner")

            with Horizontal(classes="nav-bar"):
                yield Button("← Back", id="btn-back")
                yield Button("Next: Networking & Remote Access →", id="btn-next", variant="primary")
        yield Footer()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        if event.button.id == "btn-back":
            self.app.pop_screen()
            return
        if event.button.id == "btn-next":
            err_widget = self.query_one("#error-banner", Static)
            raw_cap = self.query_one("#input-psu-cap", Input).value.strip()
            if raw_cap:
                if not raw_cap.isdigit() or int(raw_cap) < 50:
                    err_widget.update("Combined PSU cap must be a whole number of Watts (>= 50) or left blank.")
                    return
                cfg.power_psu_cap_w = int(raw_cap)
            else:
                cfg.power_psu_cap_w = None

            err_widget.update("")
            cfg.power_enabled = bool(self.query_one("#chk-power", Checkbox).value)
            chk_sandbox = self.query_one("#chk-sandbox", Checkbox)
            cfg.sandbox_profile = (
                "linux_bwrap_offline"
                if (not chk_sandbox.disabled and chk_sandbox.value)
                else "direct"
            )
            self.app.push_screen("networking")
