"""Step 2/8: CHASSIS_HOME Workspace, Zero-Copy External Model Roots & Optional HF_TOKEN."""

from __future__ import annotations

from pathlib import Path

from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Footer, Header, Input, Static

from chassis.cli.wizard.state import quick_scan_model_roots
from chassis.core.workspace import Workspace, default_chassis_home
from chassis.engines.registry import build_registry


class WorkspaceScreen(Screen[None]):
    """Step 2/8: Configure confined CHASSIS_HOME, zero-copy external weight roots, and optional HF_TOKEN."""

    BINDINGS = [
        ("escape", "go_back", "Back"),
        ("ctrl+n", "go_next", "Next"),
    ]

    def compose(self) -> ComposeResult:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        yield Header(show_clock=False)
        with VerticalScroll(classes="wizard-body"):
            yield Static("Step 2/8 — Workspace & Existing Models", classes="step-title")
            yield Static(
                "Choose where Chassis stores its configs, local engine builds, venvs, and database. "
                "Everything stays neatly confined inside this one folder.",
                classes="help-text",
            )
            yield Static("Chassis workspace folder (CHASSIS_HOME):")
            yield Input(value=cfg.chassis_home or str(default_chassis_home()), id="input-home")

            yield Static(
                "\nAlready have model files on disk? Add their folder(s) below (comma-separated). "
                "Chassis indexes them zero-copy without moving your weights:"
            )
            yield Input(
                value=", ".join(cfg.external_model_roots),
                placeholder="/mnt/models, /data/gguf (leave blank if none)",
                id="input-ext-roots",
            )
            yield Static("", id="ext-scan-hint", classes="help-text")

            yield Static(
                "\nOptional Hugging Face token — only needed for gated models (Llama/Gemma) "
                "or faster Xet transfers. Saved privately with chmod 0600:"
            )
            yield Input(
                value=cfg.hf_token or "",
                placeholder="hf_... (leave blank to skip)",
                password=True,
                id="input-hf-token",
            )

            yield Static("", id="error-banner", classes="error-banner")
        with Horizontal(classes="nav-bar"):
            yield Button("← Back [Esc]", id="btn-back")
            yield Button("Next: Engines & Router [Ctrl+N] →", id="btn-next", variant="primary")
        yield Footer()

    def on_mount(self) -> None:
        self._update_ext_scan_hint()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "input-ext-roots":
            self._update_ext_scan_hint()

    def _update_ext_scan_hint(self) -> None:
        raw = self.query_one("#input-ext-roots", Input).value.strip()
        hint = self.query_one("#ext-scan-hint", Static)
        if not raw:
            hint.update("")
            return
        roots = [r.strip() for r in raw.split(",") if r.strip()]
        valid = [r for r in roots if Path(r).expanduser().is_dir()]
        if not valid:
            hint.update("")
            return
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        home_val = self.query_one("#input-home", Input).value.strip() or cfg.chassis_home
        found = quick_scan_model_roots(valid, limit=50, registry=build_registry(Workspace(home_val)))
        if found:
            suffix = "+" if len(found) >= 50 else ""
            hint.update(f"✓ Found {len(found)}{suffix} existing model file(s) in external folder(s).")
        else:
            hint.update("• Folder exists (0 .gguf/.basalt/.strata/.ninfer files found yet).")

    def action_go_back(self) -> None:
        self.app.pop_screen()

    def action_go_next(self) -> None:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        home_val = self.query_one("#input-home", Input).value.strip()
        raw_roots = self.query_one("#input-ext-roots", Input).value.strip()
        roots = [r.strip() for r in raw_roots.split(",") if r.strip()]
        missing = [r for r in roots if not Path(r).expanduser().is_dir()]
        err_widget = self.query_one("#error-banner", Static)
        if missing:
            err_widget.update(
                f"External model directory not found: {', '.join(missing)}. "
                "Fix the path(s) or remove them to continue."
            )
            return
        err_widget.update("")
        cfg.chassis_home = home_val or None
        cfg.external_model_roots = roots
        tok = self.query_one("#input-hf-token", Input).value.strip()
        cfg.hf_token = tok or None
        self.app.push_screen("engines")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-back":
            self.action_go_back()
        elif event.button.id == "btn-next":
            self.action_go_next()
