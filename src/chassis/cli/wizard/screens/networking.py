"""Step 7/8: Networking, Custom Bind Addresses, LAN API Keys & Tailscale Serve HTTPS."""

from __future__ import annotations

import asyncio

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Checkbox, Footer, Header, Input, Static

from chassis.cli.wizard.state import detect_local_lan_ip, detect_tailscale_hostname


class NetworkingScreen(Screen[None]):
    """Step 7/8: Configure bind addresses/ports, LAN exposure, API keys, and Tailscale Serve."""

    BINDINGS = [
        ("escape", "go_back", "Back"),
        ("ctrl+n", "go_next", "Next"),
    ]

    def compose(self) -> ComposeResult:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        lan_on = cfg.effective_lan_enabled()
        ts_on = cfg.effective_tailscale_enabled()
        req_key = (
            cfg.require_router_api_key
            if cfg.require_router_api_key is not None
            else (lan_on or ts_on)
        )

        suggested_lan = ", ".join(cfg.allowed_lan_hosts)
        if not suggested_lan:
            detected_ip = detect_local_lan_ip()
            if detected_ip:
                suggested_lan = detected_ip

        suggested_ts = cfg.tailscale_hostname or ""
        default_daemon_host = cfg.daemon_host or ("0.0.0.0" if lan_on else "127.0.0.1")
        default_router_host = cfg.router_host or ("0.0.0.0" if lan_on else "127.0.0.1")

        yield Header(show_clock=False)
        with VerticalScroll(classes="wizard-body"):
            yield Static("Step 7/8 — Networking, LAN Access & API Keys", classes="step-title")
            yield Static(
                "Default is localhost-only (127.0.0.1). Customize bind host/ports or enable LAN / Tailscale:",
                classes="help-text",
            )

            with Horizontal(classes="port-row"):
                yield Static("Web UI host:", classes="port-label")
                yield Input(value=default_daemon_host, id="input-daemon-host")
                yield Static("Port:", classes="port-label")
                yield Input(value=str(cfg.daemon_port), id="input-daemon-port")
                yield Static("Router host:", classes="port-label")
                yield Input(value=default_router_host, id="input-router-host")
                yield Static("Port:", classes="port-label")
                yield Input(value=str(cfg.router_port), id="input-router-port")

            yield Checkbox(
                "Enable Local LAN access for Web UI & Inference API (binds 0.0.0.0 + Host allowlist) [Space]",
                value=lan_on,
                id="chk-lan",
            )
            with Vertical(id="lan-details"):
                yield Static("Allowed LAN Hostnames / IPs (comma-separated):")
                yield Input(
                    value=suggested_lan,
                    placeholder="192.168.1.50, workstation.local",
                    id="input-lan-hosts",
                )

            yield Checkbox(
                "Require Bearer API key for Inference Router (:8080, hashed in auth.yaml) [Space]",
                value=req_key,
                id="chk-require-api-key",
            )
            with Vertical(id="api-key-details"), Horizontal(classes="port-row"):
                yield Static("Router API Key:", classes="port-label")
                yield Input(
                    value=cfg.custom_router_api_key or "",
                    placeholder="auto-generate if blank",
                    password=True,
                    id="input-router-api-key",
                )

            yield Checkbox(
                "Set custom Control-Plane Admin Token (CHASSIS_ADMIN_TOKEN; blank = auto-generate) [Space]",
                value=bool(cfg.enable_admin_token or cfg.custom_admin_token),
                id="chk-enable-admin-token",
            )
            with Vertical(id="admin-token-details"):
                yield Static("Custom Admin Token (blank = auto-generate):")
                yield Input(
                    value=cfg.custom_admin_token or "",
                    placeholder="auto-generate if blank",
                    password=True,
                    id="input-admin-token",
                )

            yield Checkbox(
                "Configure Tailscale Serve HTTPS remote access (:443 -> Web UI, :8443 -> Router) [Space]",
                value=ts_on,
                id="chk-tailscale",
            )
            with Vertical(id="ts-details"):
                yield Static("Tailscale MagicDNS Hostname (auto-detected if signed in):")
                yield Input(
                    value=suggested_ts,
                    placeholder="myrig.tail1234.ts.net",
                    id="input-ts-host",
                )

            yield Static("", id="error-banner", classes="error-banner")
        with Horizontal(classes="nav-bar"):
            yield Button("← Back [Esc]", id="btn-back")
            yield Button("Next: Review & Initialize [Ctrl+N] →", id="btn-next", variant="primary")
        yield Footer()

    def on_mount(self) -> None:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        self._sync_visibility()
        if not cfg.tailscale_hostname:
            self.run_worker(self._detect_tailscale(), exclusive=True)

    def _sync_visibility(self) -> None:
        lan_on = bool(self.query_one("#chk-lan", Checkbox).value)
        req_key = bool(self.query_one("#chk-require-api-key", Checkbox).value)
        ts_on = bool(self.query_one("#chk-tailscale", Checkbox).value)
        admin_token_on = bool(self.query_one("#chk-enable-admin-token", Checkbox).value)
        self.query_one("#lan-details", Vertical).display = lan_on
        self.query_one("#api-key-details", Vertical).display = lan_on or req_key
        self.query_one("#admin-token-details", Vertical).display = admin_token_on
        self.query_one("#ts-details", Vertical).display = ts_on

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

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        if event.checkbox.id == "chk-lan":
            # Auto-switch bind hosts between 127.0.0.1 and 0.0.0.0 unless user typed a custom IP
            d_host = self.query_one("#input-daemon-host", Input)
            r_host = self.query_one("#input-router-host", Input)
            if event.value:
                if d_host.value.strip() == "127.0.0.1":
                    d_host.value = "0.0.0.0"
                if r_host.value.strip() == "127.0.0.1":
                    r_host.value = "0.0.0.0"
                self.query_one("#chk-require-api-key", Checkbox).value = True
            else:
                if d_host.value.strip() == "0.0.0.0":
                    d_host.value = "127.0.0.1"
                if r_host.value.strip() == "0.0.0.0":
                    r_host.value = "127.0.0.1"
        self._sync_visibility()

    def action_go_back(self) -> None:
        self.app.pop_screen()

    def action_go_next(self) -> None:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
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

        d_host = self.query_one("#input-daemon-host", Input).value.strip()
        r_host = self.query_one("#input-router-host", Input).value.strip()
        if not d_host or not r_host:
            err_widget.update("Bind hosts cannot be empty (use 127.0.0.1 for local-only or 0.0.0.0 for LAN).")
            return

        err_widget.update("")
        cfg.daemon_host = d_host
        cfg.router_host = r_host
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

        req_key = bool(self.query_one("#chk-require-api-key", Checkbox).value)
        cfg.require_router_api_key = req_key
        raw_rk = self.query_one("#input-router-api-key", Input).value.strip()
        cfg.custom_router_api_key = raw_rk if (req_key and raw_rk) else None
        admin_token_checked = bool(self.query_one("#chk-enable-admin-token", Checkbox).value)
        cfg.enable_admin_token = admin_token_checked
        raw_adm = self.query_one("#input-admin-token", Input).value.strip()
        cfg.custom_admin_token = raw_adm if (admin_token_checked and raw_adm) else None

        raw_ts = self.query_one("#input-ts-host", Input).value.strip()
        cfg.tailscale_hostname = raw_ts if (ts_checked and raw_ts) else None
        self.app.push_screen("smoke_test")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-back":
            self.action_go_back()
        elif event.button.id == "btn-next":
            self.action_go_next()
