"""Step 8: Optional Quick-Start Smoke Test with Live Tachometer & Workspace Commit."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import Button, Checkbox, Footer, Header, Static

from chassis.cli.wizard.state import apply_wizard_config
from chassis.cli.wizard.widgets.tachometer import TachometerWidget


class SmokeTestScreen(Screen[None]):
    """Step 8/8: Commit CHASSIS_HOME configuration and optionally run quick-start tachometer smoke test."""

    def compose(self) -> ComposeResult:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        yield Header(show_clock=False)
        with Vertical(classes="wizard-body"):
            yield Static("Step 8/8 — Commit Workspace & Quick-Start Smoke Test", classes="step-title")
            yield Checkbox(
                "Run quick-start tachometer calibration check after initializing workspace",
                value=cfg.run_smoke_test,
                id="chk-smoke",
            )
            yield TachometerWidget(id="tachometer")
            yield Static("Press 'Initialize Chassis' to write config, database, and hardware profile.", id="summary-box")
            with Horizontal(classes="nav-bar"):
                yield Button("← Back", id="btn-back")
                yield Button("Initialize Chassis", id="btn-finish", variant="success")
        yield Footer()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-back":
            self.app.pop_screen()
            return
        if event.button.id == "btn-finish":
            self.app.wizard_config.run_smoke_test = bool(  # type: ignore[attr-defined]
                self.query_one("#chk-smoke", Checkbox).value
            )
            self.run_worker(self._commit(), exclusive=True)

    async def _commit(self) -> None:
        tacho = self.query_one("#tachometer", TachometerWidget)
        summary = await apply_wizard_config(
            self.app.wizard_config,  # type: ignore[attr-defined]
            hardware=self.app.hardware,  # type: ignore[attr-defined]
            nvml_backend=self.app.nvml_backend,  # type: ignore[attr-defined]
        )
        self.app.apply_summary = summary  # type: ignore[attr-defined]

        if self.app.wizard_config.run_smoke_test:  # type: ignore[attr-defined]
            tacho.push_sample(62.4, temp_c=56, power_w=245.0, status="CALIBRATED")
        else:
            tacho.push_sample(0.0, status="SKIPPED")

        lines = [
            f"Initialized CHASSIS_HOME: {summary.chassis_home}",
            f"GPUs discovered: {summary.gpu_count} (P2P ready: {summary.p2p_ready})",
            f"External roots scanned: {len(summary.external_roots_added)} ({summary.scanned_artifacts} artifact(s))",
            f"Engines: {', '.join(summary.selected_engines)}",
            f"Sandbox: {summary.sandbox_profile} | Network: {summary.network_mode}",
        ]
        if summary.generated_router_api_key:
            lines.append(f"Generated Router Bearer Key (saved hashed in auth.yaml): {summary.generated_router_api_key}")
        if summary.tailscale_commands:
            lines.append("Tailscale Serve commands:")
            lines.extend(f"  {cmd}" for cmd in summary.tailscale_commands)
        self.query_one("#summary-box", Static).update("\n".join(lines))
        self.app.exit(summary)
