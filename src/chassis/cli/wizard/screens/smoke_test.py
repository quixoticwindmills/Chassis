"""Step 8/8: Review Configuration, Install Manifest, Live Provisioning Progress & Verification."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Checkbox, Footer, Header, ProgressBar, RichLog, Static

from chassis.cli.wizard.installer import describe_component_install_action
from chassis.cli.wizard.state import WizardApplySummary, apply_wizard_config
from chassis.core.workspace import Workspace, default_chassis_home
from chassis.engines.registry import build_registry


class SmokeTestScreen(Screen[None]):
    """Step 8/8: Review config & install plan, run live provisioning with progress bar, and verify."""

    BINDINGS = [
        ("escape", "go_back", "Back"),
        ("ctrl+n", "go_init", "Install"),
        ("enter", "go_done", "Done"),
    ]

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self._committed_summary: WizardApplySummary | None = None

    def _render_review_text(self) -> str:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        hw = self.app.hardware  # type: ignore[attr-defined]
        api_roles = [r.id for r in cfg.role_definitions if r.api_exposed]
        org_roles = [r.id for r in cfg.role_definitions if not r.api_exposed]

        starters = cfg.effective_starter_models()
        customs = cfg.effective_custom_hf_urls()
        model_parts: list[str] = []
        if starters:
            mode = "download now" if cfg.download_models_now else "queue for Web UI"
            model_parts.append(f"{', '.join(starters)} ({mode})")
        if customs:
            model_parts.append(f"custom HF: {', '.join(customs)}")
        starter_desc = " | ".join(model_parts) if model_parts else "none (use existing local models)"

        prof_names = (
            ", ".join(p.label for p in cfg.power_profiles)
            if cfg.power_profiles
            else "Silent, Balanced, Max Perf"
        )
        d_host = cfg.daemon_host or ("0.0.0.0" if cfg.effective_lan_enabled() else "127.0.0.1")
        r_host = cfg.router_host or ("0.0.0.0" if cfg.effective_lan_enabled() else "127.0.0.1")

        # Install manifest preview
        reg = build_registry(Workspace(cfg.chassis_home))
        router_act = describe_component_install_action("llama-swap", cfg.local_binaries, registry=reg)
        engine_acts = [
            f"{cid} ({describe_component_install_action(cid, cfg.local_binaries, registry=reg)})"
            for cid in cfg.selected_engines
        ]

        lines = [
            "Configuration Review:",
            f"  Workspace     : {cfg.chassis_home or str(default_chassis_home())}",
            f"  External Roots: {', '.join(cfg.external_model_roots) or 'none'}",
            f"  HF Token      : {'provided (chmod 0600 secrets.env)' if cfg.hf_token else 'not set'}",
            f"  GPUs Probed   : {len(hw.gpus) if hw else 0} (P2P: {'ready' if (hw and hw.p2p_ready) else 'auto-gated/single'})",
            f"  API Roles     : {', '.join(api_roles) or 'none'}"
            + (f"  |  Org-only: {', '.join(org_roles)}" if org_roles else ""),
            f"  Models        : {starter_desc}",
            f"  Power Tuning  : {'enabled (' + prof_names + ')' if cfg.power_enabled else 'disabled (zero-sudo telemetry)'}"
            + (f" · PSU cap {cfg.power_psu_cap_w}W" if cfg.power_psu_cap_w else ""),
            f"  Sandbox       : {cfg.sandbox_profile}",
            f"  Bind / Ports  : Web UI {d_host}:{cfg.daemon_port}  |  Router {r_host}:{cfg.router_port}",
            f"  Networking    : {cfg.effective_network_label()}"
            + (f"  (LAN hosts: {', '.join(cfg.allowed_lan_hosts)})" if cfg.allowed_lan_hosts else "")
            + (f"  (Tailscale: {cfg.tailscale_hostname})" if cfg.tailscale_hostname else ""),
            "",
            "Install Manifest (confined inside CHASSIS_HOME):",
            "  • uv toolchain : verify / install if missing",
            f"  • Router       : llama-swap ({router_act})",
            f"  • Engines      : {', '.join(engine_acts)}",
        ]
        return "\n".join(lines)

    def compose(self) -> ComposeResult:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        provision_default = bool(getattr(self.app, "provision_local", True))
        yield Header(show_clock=False)
        with VerticalScroll(classes="wizard-body"):
            yield Static("Step 8/8 — Review & Install Chassis", classes="step-title")
            yield Static(
                "Review your configuration and install manifest below. Nothing has been written to disk yet — "
                "press [Esc] to edit, or [Ctrl+N] to install and initialize your rig.",
                classes="help-text",
            )
            yield Static(self._render_review_text(), id="review-box")
            yield Checkbox(
                "Install uv, clone & locally build llama-swap and selected engines [Space]",
                value=provision_default,
                id="chk-provision",
            )
            yield Checkbox(
                "Run engine doctor() health check on detected/built binaries [Space]",
                value=cfg.run_smoke_test,
                id="chk-smoke",
            )
            with Vertical(id="install-panel"):
                yield Static("Ready to install.", id="install-stage")
                yield ProgressBar(total=100, show_eta=False, id="install-progress")
                yield RichLog(id="install-log", highlight=False, markup=False, max_lines=300)
            yield Static(
                "Press 'Install & Initialize [Ctrl+N]' to set up your workspace, repos, engines, and models.",
                id="summary-box",
            )
        with Horizontal(classes="nav-bar"):
            yield Button("← Back [Esc]", id="btn-back")
            yield Button("Install & Initialize [Ctrl+N]", id="btn-finish", variant="success")
            yield Button("Done / Exit [Enter]", id="btn-done", variant="primary", disabled=True)
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#install-panel", Vertical).display = False

    def action_go_back(self) -> None:
        if not self.query_one("#btn-back", Button).disabled:
            self.app.pop_screen()

    def action_go_init(self) -> None:
        btn = self.query_one("#btn-finish", Button)
        if not btn.disabled:
            self._start_commit()

    def action_go_done(self) -> None:
        btn = self.query_one("#btn-done", Button)
        if not btn.disabled:
            self.app.exit(self._committed_summary)

    def _start_commit(self) -> None:
        self.app.wizard_config.run_smoke_test = bool(  # type: ignore[attr-defined]
            self.query_one("#chk-smoke", Checkbox).value
        )
        provision_now = bool(self.query_one("#chk-provision", Checkbox).value)
        self.query_one("#btn-finish", Button).disabled = True
        self.query_one("#btn-back", Button).disabled = True

        panel = self.query_one("#install-panel", Vertical)
        panel.display = True
        bar = self.query_one("#install-progress", ProgressBar)
        bar.update(total=100, progress=0)
        self.query_one("#install-stage", Static).update("Starting Chassis installation...")
        log_widget = self.query_one("#install-log", RichLog)
        log_widget.clear()

        self.run_worker(self._commit(provision_local=provision_now), exclusive=True)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-back":
            self.action_go_back()
        elif event.button.id == "btn-finish":
            self._start_commit()
        elif event.button.id == "btn-done":
            self.action_go_done()

    async def _commit(self, *, provision_local: bool) -> None:
        summary_box = self.query_one("#summary-box", Static)
        stage_label = self.query_one("#install-stage", Static)
        bar = self.query_one("#install-progress", ProgressBar)
        log_widget = self.query_one("#install-log", RichLog)

        def _on_status(msg: str) -> None:
            stage_label.update(msg)
            summary_box.update(f"Working... {msg}")

        def _on_progress(step: int, total: int, msg: str) -> None:
            pct = int(round((step / max(1, total)) * 100))
            bar.update(total=100, progress=min(99, pct))
            stage_label.update(f"[{step}/{total}] {msg}")

        def _on_log(line: str) -> None:
            log_widget.write(line)

        try:
            summary = await apply_wizard_config(
                self.app.wizard_config,  # type: ignore[attr-defined]
                hardware=self.app.hardware,  # type: ignore[attr-defined]
                nvml_backend=self.app.nvml_backend,  # type: ignore[attr-defined]
                hf_client=self.app.hf_client,  # type: ignore[attr-defined]
                download_starter=self.app.download_starter,  # type: ignore[attr-defined]
                provision_local=provision_local,
                on_status=_on_status,
                on_progress=_on_progress,
                on_log=_on_log,
            )
        except Exception as exc:
            stage_label.update(f"✗ Installation failed: {exc}")
            log_widget.write(f"ERROR: {exc}")
            summary_box.update(
                f"✗ Initialization failed: {exc}\n"
                "Fix the issue (or go Back to adjust settings) and click 'Install & Initialize' to retry."
            )
            self.query_one("#btn-finish", Button).disabled = False
            self.query_one("#btn-back", Button).disabled = False
            return

        self._committed_summary = summary
        self.app.apply_summary = summary  # type: ignore[attr-defined]
        bar.update(total=100, progress=100)

        has_failures = any(t.get("status") == "failed" for t in summary.provision_results)
        stage_label.update(
            "⚠ Setup finished with some build/install warnings (see details below)."
            if has_failures
            else "✓ Chassis installation & initialization complete!"
        )

        lines = [
            f"✓ Initialized CHASSIS_HOME: {summary.chassis_home}",
            f"  GPUs discovered   : {summary.gpu_count} (P2P ready: {summary.p2p_ready})",
            f"  Artifacts scanned : {summary.scanned_artifacts} model(s), {summary.scanned_media_companions} mmproj/media companion(s)",
            f"  API Roles         : {', '.join(summary.api_role_ids) or 'none'}",
            f"  Engines selected  : {', '.join(summary.selected_engines)}",
            f"  Models            : {summary.selected_starter_model} ({summary.starter_model_status})",
            f"  Sandbox / Network : {summary.sandbox_profile} | {summary.network_mode} (UI :{summary.daemon_port}, Router :{summary.router_port})",
        ]
        if summary.provision_results:
            lines.append("  Provisioning      :")
            for t in summary.provision_results:
                st = str(t.get("status", "")).upper()
                lines.append(f"    [{st}] {t.get('label')}: {t.get('detail')}")
        if summary.downloaded_model_paths:
            lines.append(f"  Downloaded models : {', '.join(summary.downloaded_model_paths)}")
        elif summary.starter_model_path:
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
        lines.append("\nNext: run `./start.sh` (or `chassis gui`) to open the Web UI!")

        summary_box.update("\n".join(lines))
        if has_failures:
            finish_btn = self.query_one("#btn-finish", Button)
            finish_btn.label = "↻ Retry Install [Ctrl+N]"
            finish_btn.disabled = False
        done_btn = self.query_one("#btn-done", Button)
        done_btn.disabled = False
        done_btn.focus()
