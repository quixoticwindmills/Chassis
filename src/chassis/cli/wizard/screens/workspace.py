"""Step 2/8: CHASSIS_HOME Workspace, Zero-Copy External Model Roots & Optional HF_TOKEN."""

from __future__ import annotations

from pathlib import Path

from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Footer, Header, Input, Static


class WorkspaceScreen(Screen[None]):
    """Step 2/8: Configure confined CHASSIS_HOME, zero-copy external weight roots, and optional HF_TOKEN."""

    def compose(self) -> ComposeResult:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        yield Header(show_clock=False)
        with VerticalScroll(classes="wizard-body"):
            yield Static("Step 2/8 — Workspace, External Model Roots & Hugging Face", classes="step-title")
            yield Static("CHASSIS_HOME directory (all binaries, venvs, configs, and DB stay confined here):")
            yield Input(value=cfg.chassis_home or "~/.chassis", id="input-home")

            yield Static("Optional read-only external model directories (comma-separated, zero-copy; scans mmproj too):")
            yield Input(
                value=", ".join(cfg.external_model_roots),
                placeholder="/mnt/models, /data/gguf",
                id="input-ext-roots",
            )

            yield Static("Optional Hugging Face token (saved strictly to chmod 0600 secrets.env for gated repos & Xet):")
            yield Input(
                value=cfg.hf_token or "",
                placeholder="hf_... (leave blank to skip)",
                password=True,
                id="input-hf-token",
            )

            yield Static("", id="error-banner", classes="error-banner")

            with Horizontal(classes="nav-bar"):
                yield Button("← Back", id="btn-back")
                yield Button("Next: Engines & Router →", id="btn-next", variant="primary")
        yield Footer()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        if event.button.id == "btn-back":
            self.app.pop_screen()
            return
        if event.button.id == "btn-next":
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
