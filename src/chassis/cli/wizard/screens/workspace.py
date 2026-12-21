"""Step 2: CHASSIS_HOME Workspace & Zero-Copy External Model Roots."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import Button, Footer, Header, Input, Static


class WorkspaceScreen(Screen[None]):
    """Step 2/8: Configure confined CHASSIS_HOME and optional zero-copy external weight roots."""

    def compose(self) -> ComposeResult:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        yield Header(show_clock=False)
        with Vertical(classes="wizard-body"):
            yield Static("Step 2/8 — Confined Workspace & Zero-Copy Model Roots", classes="step-title")
            yield Static("CHASSIS_HOME directory (all binaries, venvs, configs, and DB stay confined here):")
            yield Input(value=cfg.chassis_home or "~/.chassis", id="input-home")
            yield Static("Optional read-only external model directories (comma-separated, zero-copy):")
            yield Input(
                value=", ".join(cfg.external_model_roots),
                placeholder="/mnt/models, /data/gguf",
                id="input-ext-roots",
            )
            with Horizontal(classes="nav-bar"):
                yield Button("← Back", id="btn-back")
                yield Button("Next: Engines →", id="btn-next", variant="primary")
        yield Footer()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        if event.button.id == "btn-back":
            self.app.pop_screen()
            return
        if event.button.id == "btn-next":
            home_val = self.query_one("#input-home", Input).value.strip()
            cfg.chassis_home = home_val or None
            raw_roots = self.query_one("#input-ext-roots", Input).value.strip()
            cfg.external_model_roots = [r.strip() for r in raw_roots.split(",") if r.strip()]
            self.app.push_screen("engines")
