"""Steps 5, 6, 7: Opt-In Linux Sandboxing, Opt-In Power Control, and Networking & Security."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import Button, Checkbox, Footer, Header, Select, Static


class SecurityScreen(Screen[None]):
    """Steps 5–7/8: Sandbox isolation, zero-sudo vs opt-in power helper, and Local/LAN/Tailscale networking."""

    def compose(self) -> ComposeResult:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        yield Header(show_clock=False)
        with Vertical(classes="wizard-body"):
            yield Static("Steps 5–7/8 — Sandboxing, Power Limiting & Networking", classes="step-title")

            yield Static("Step 5 — Linux Worker Sandboxing (opt-in bwrap --unshare-net):")
            yield Checkbox(
                "Enable Linux bwrap --unshare-net offline worker sandboxing (zero network egress, two-sided UDS bridge)",
                value=cfg.sandbox_profile == "linux_bwrap_offline",
                id="chk-sandbox",
            )

            yield Static("Step 6 — GPU Power Limiting (read-only telemetry works with zero sudo):")
            yield Checkbox(
                "Opt into clamped Linux sudoers power helper (run `chassis power sudoers` after init to install)",
                value=cfg.power_enabled,
                id="chk-power",
            )

            yield Static("Step 7 — Networking & Security (127.0.0.1 default; LAN generates auth.yaml Bearer key):")
            yield Select(
                [
                    ("Localhost only (127.0.0.1:8420 & :8080 — Recommended)", "localhost"),
                    ("LAN API exposure (0.0.0.0:8080 + auto-generated auth.yaml Bearer key)", "lan"),
                    ("Private Tailscale Serve HTTPS (:443 -> :8420, :8443 -> :8080 + auth.yaml)", "tailscale"),
                ],
                value=cfg.network_mode,
                id="sel-network",
            )

            with Horizontal(classes="nav-bar"):
                yield Button("← Back", id="btn-back")
                yield Button("Next: Finalize & Smoke Test →", id="btn-next", variant="primary")
        yield Footer()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        if event.button.id == "btn-back":
            self.app.pop_screen()
            return
        if event.button.id == "btn-next":
            cfg.sandbox_profile = (
                "linux_bwrap_offline"
                if self.query_one("#chk-sandbox", Checkbox).value
                else "direct"
            )
            cfg.power_enabled = bool(self.query_one("#chk-power", Checkbox).value)
            net_val = self.query_one("#sel-network", Select).value
            if net_val in ("localhost", "lan", "tailscale"):
                cfg.network_mode = net_val  # type: ignore[assignment]
            self.app.push_screen("smoke_test")
