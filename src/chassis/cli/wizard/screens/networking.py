"""Step 7/8: Networking, Local LAN API Exposure & Tailscale Serve HTTPS."""

from __future__ import annotations

import asyncio

from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Checkbox, Footer, Header, Input, Static

from chassis.cli.wizard.state import detect_local_lan_ip, detect_tailscale_hostname


class NetworkingScreen(Screen[None]):
    """Step 7/8: Configure Daemon/Router ports, opt-in Local LAN API access, and opt-in Tailscale Serve."""

    def compose(self) -> ComposeResult:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        lan_on = cfg.effective_lan_enabled()
        ts_on = cfg.effective_tailscale_enabled()

        suggested_lan = ", ".join(cfg.allowed_lan_hosts)
        if not suggested_lan:
            detected_ip = detect_local_lan_ip()
            if detected_ip:
                suggested_lan = detected_ip

        suggested_ts = cfg.tailscale_hostname or ""

        yield Header(show_clock=False)
        with VerticalScroll(classes="wizard-body"):
            yield Static("Step 7/8 — Networking, LAN API & Tailscale", classes="step-title")
            yield Static(
                "By default Chassis binds strictly to 127.0.0.1 (localhost only). "
                "Adjust ports if :8080 or :8420 is already in use on this machine:"
            )

            with Horizontal(classes="port-row"):
                yield Static("Control Plane / Web UI port:", classes="port-label")
                yield Input(value=str(cfg.daemon_port), id="input-daemon-port")
                yield Static("Inference Router (llama-swap) port:", classes="port-label")
                yield Input(value=str(cfg.router_port), id="input-router-port")

            yield Static("\nLocal LAN Exposure (generates chmod 0600 auth.yaml Bearer key + admin token):")
            yield Checkbox(
                "Expose Inference API & Web UI on Local LAN (0.0.0.0 + strict Host allowlist & Bearer auth)",
                value=lan_on,
                id="chk-lan",
            )
            yield Static("Allowed LAN Hostnames / IPs (comma-separated, used by strict Host-header protection):")
            yield Input(
                value=suggested_lan,
                placeholder="192.168.1.50, workstation.local",
                id="input-lan-hosts",
            )

            yield Static("\nTailscale Serve HTTPS (loopback-verified identity :443 -> Web UI, :8443 -> Router):")
            yield Checkbox(
                "Configure Tailscale Serve HTTPS remote access (+ auth.yaml Bearer key)",
                value=ts_on,
                id="chk-tailscale",
            )
            yield Static("Tailscale MagicDNS Hostname (auto-detected if tailscale CLI is signed in):")
            yield Input(
                value=suggested_ts,
                placeholder="myrig.tail1234.ts.net",
                id="input-ts-host",
            )

            yield Static("", id="error-banner", classes="error-banner")

            with Horizontal(classes="nav-bar"):
                yield Button("← Back", id="btn-back")
                yield Button("Next: Review & Initialize →", id="btn-next", variant="primary")
        yield Footer()

    def on_mount(self) -> None:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        if not cfg.tailscale_hostname:
            self.run_worker(self._detect_tailscale(), exclusive=True)

    async def _detect_tailscale(self) -> None:
        detected = await asyncio.to_thread(detect_tailscale_hostname)
        if not detected:
            return
        try:
            inp = self.query_one("#input-ts-host", Input)
            if not inp.value.strip():
                inp.value = detected
        except Exception:
            pass

    def on_button_pressed(self, event: Button.Pressed) -> None:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        if event.button.id == "btn-back":
            self.app.pop_screen()
            return
        if event.button.id == "btn-next":
            err_widget = self.query_one("#error-banner", Static)
            raw_dp = self.query_one("#input-daemon-port", Input).value.strip()
            raw_rp = self.query_one("#input-router-port", Input).value.strip()
            if not (raw_dp.isdigit() and 1024 <= int(raw_dp) <= 65535):
                err_widget.update("Control Plane / Web UI port must be an integer between 1024 and 65535.")
                return
            if not (raw_rp.isdigit() and 1024 <= int(raw_rp) <= 65535):
                err_widget.update("Inference Router port must be an integer between 1024 and 65535.")
                return
            dp, rp = int(raw_dp), int(raw_rp)
            if dp == rp:
                err_widget.update("Control Plane port and Inference Router port must be different.")
                return

            err_widget.update("")
            cfg.daemon_port = dp
            cfg.router_port = rp

            lan_checked = bool(self.query_one("#chk-lan", Checkbox).value)
            ts_checked = bool(self.query_one("#chk-tailscale", Checkbox).value)
            cfg.lan_enabled = lan_checked
            cfg.tailscale_enabled = ts_checked
            if ts_checked and not lan_checked:
                cfg.network_mode = "tailscale"
            elif lan_checked:
                cfg.network_mode = "lan"
            else:
                cfg.network_mode = "localhost"

            raw_hosts = self.query_one("#input-lan-hosts", Input).value.strip()
            cfg.allowed_lan_hosts = (
                [h.strip() for h in raw_hosts.split(",") if h.strip()] if lan_checked else []
            )
            raw_ts = self.query_one("#input-ts-host", Input).value.strip()
            cfg.tailscale_hostname = raw_ts if (ts_checked and raw_ts) else None
            self.app.push_screen("smoke_test")
