"""Step 8/8: Review Configuration, Commit Workspace & Real Verification Summary."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Checkbox, Footer, Header, Static

from chassis.cli.wizard.state import WizardApplySummary, apply_wizard_config


class SmokeTestScreen(Screen[None]):
    """Step 8/8: Review choices, commit CHASSIS_HOME, run real doctor checks, and display next steps."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self._committed_summary: WizardApplySummary | None = None

    def _render_review_text(self) -> str:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        hw = self.app.hardware  # type: ignore[attr-defined]
        api_roles = [r.id for r in cfg.role_definitions if r.api_exposed]
        org_roles = [r.id for r in cfg.role_definitions if not r.api_exposed]
        lines = [
            "Configuration Review:",
            f"  Workspace     : {cfg.chassis_home or '~/.chassis'}",
            f"  External Roots: {', '.join(cfg.external_model_roots) or 'none'}",
            f"  HF Token      : {'provided (chmod 0600 secrets.env)' if cfg.hf_token else 'not set'}",
            f"  GPUs Probed   : {len(hw.gpus) if hw else 0} (P2P: {'ready' if (hw and hw.p2p_ready) else 'auto-gated/single'})",
            f"  API Roles     : {', '.join(api_roles) or 'none'}"
            + (f"  |  Org-only: {', '.join(org_roles)}" if org_roles else ""),
            f"  Engines       : {', '.join(cfg.selected_engines)}",
            f"  Starter Model : {cfg.selected_starter_model}"
            + (" (will download via EgressWatchdog on Initialize)" if cfg.selected_starter_model != "skip" else " (use existing local models)"),
            f"  Power Tuning  : {'enabled (Silent/Balanced/Max Perf)' if cfg.power_enabled else 'disabled (zero-sudo telemetry)'}"
            + (f" · PSU cap {cfg.power_psu_cap_w}W" if cfg.power_psu_cap_w else ""),
            f"  Sandbox       : {cfg.sandbox_profile}",
            f"  Ports         : Web UI :{cfg.daemon_port}  |  Router :{cfg.router_port}",
            f"  Networking    : {cfg.effective_network_label()}"
            + (f"  (LAN hosts: {', '.join(cfg.allowed_lan_hosts)})" if cfg.allowed_lan_hosts else "")
            + (f"  (Tailscale: {cfg.tailscale_hostname})" if cfg.tailscale_hostname else ""),
        ]
        return "\n".join(lines)

    def compose(self) -> ComposeResult:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        yield Header(show_clock=False)
        with VerticalScroll(classes="wizard-body"):
            yield Static("Step 8/8 — Review & Initialize Chassis", classes="step-title")
            yield Static(self._render_review_text(), id="review-box")
            yield Checkbox(
                "Run real engine doctor() verification on detected binaries during initialization",
                value=cfg.run_smoke_test,
                id="chk-smoke",
            )
            yield Static(
                "Press 'Initialize Chassis' to write configs, SQLite database, and hardware profile.",
                id="summary-box",
            )
        with Horizontal(classes="nav-bar"):
            yield Button("← Back", id="btn-back")
            yield Button("Initialize Chassis", id="btn-finish", variant="success")
            yield Button("Done / Exit", id="btn-done", variant="primary", disabled=True)
        yield Footer()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-back":
            self.app.pop_screen()
            return
        if event.button.id == "btn-finish":
            self.app.wizard_config.run_smoke_test = bool(  # type: ignore[attr-defined]
                self.query_one("#chk-smoke", Checkbox).value
            )
            self.query_one("#btn-finish", Button).disabled = True
            self.query_one("#btn-back", Button).disabled = True
            self.run_worker(self._commit(), exclusive=True)
            return
        if event.button.id == "btn-done":
            self.app.exit(self._committed_summary)

    async def _commit(self) -> None:
        summary_box = self.query_one("#summary-box", Static)

        def _on_status(msg: str) -> None:
            summary_box.update(f"Working... {msg}")

        try:
            summary = await apply_wizard_config(
                self.app.wizard_config,  # type: ignore[attr-defined]
                hardware=self.app.hardware,  # type: ignore[attr-defined]
                nvml_backend=self.app.nvml_backend,  # type: ignore[attr-defined]
                hf_client=self.app.hf_client,  # type: ignore[attr-defined]
                download_starter=self.app.download_starter,  # type: ignore[attr-defined]
                on_status=_on_status,
            )
        except Exception as exc:
            summary_box.update(
                f"✗ Initialization failed: {exc}\n"
                "Fix the issue (or go Back to adjust settings) and click 'Initialize Chassis' to retry."
            )
            self.query_one("#btn-finish", Button).disabled = False
            self.query_one("#btn-back", Button).disabled = False
            return

        self._committed_summary = summary
        self.app.apply_summary = summary  # type: ignore[attr-defined]

        lines = [
            f"✓ Initialized CHASSIS_HOME: {summary.chassis_home}",
            f"  GPUs discovered   : {summary.gpu_count} (P2P ready: {summary.p2p_ready})",
            f"  Artifacts scanned : {summary.scanned_artifacts} model(s), {summary.scanned_media_companions} mmproj/media companion(s)",
            f"  API Roles         : {', '.join(summary.api_role_ids) or 'none'}",
            f"  Engines selected  : {', '.join(summary.selected_engines)}",
            f"  Starter model     : {summary.selected_starter_model} ({summary.starter_model_status})",
            f"  Sandbox / Network : {summary.sandbox_profile} | {summary.network_mode} (UI :{summary.daemon_port}, Router :{summary.router_port})",
        ]
        if summary.starter_model_path:
            lines.append(f"  Starter downloaded: {summary.starter_model_path}")
        if summary.missing_external_roots:
            lines.append(f"  Warning (missing) : {', '.join(summary.missing_external_roots)}")
        if summary.doctor_results:
            doc_str = ", ".join(f"{k}={v}" for k, v in summary.doctor_results.items())
            lines.append(f"  Engine doctor()   : {doc_str}")
        elif self.app.wizard_config.run_smoke_test:  # type: ignore[attr-defined]
            lines.append(f"  Engine doctor()   : {summary.smoke_status}")
        if summary.power_enabled:
            lines.append(
                f"  Power Profiles    : {', '.join(summary.power_profile_names)} — run `chassis power sudoers` to install Linux helper"
            )
        if summary.generated_router_api_key:
            lines.append(f"  Router Bearer Key : {summary.generated_router_api_key} (saved hashed in auth.yaml)")
        if summary.generated_admin_token:
            lines.append(f"  LAN Admin Token   : {summary.generated_admin_token} (saved in secrets.env)")
        if summary.tailscale_commands:
            lines.append("  Tailscale Serve commands:")
            lines.extend(f"    {cmd}" for cmd in summary.tailscale_commands)
        lines.append(f"\nNext: run `chassis gui --chassis-home {summary.chassis_home}` to open the Web UI.")

        summary_box.update("\n".join(lines))
        self.query_one("#btn-done", Button).disabled = False
