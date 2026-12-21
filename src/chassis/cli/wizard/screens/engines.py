"""Step 3: Architecture-Filtered Engine Selection & Doctor Preview."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import Button, Footer, Header, SelectionList, Static
from textual.widgets.selection_list import Selection

from chassis.engines.registry import build_default_registry


class EnginesScreen(Screen[None]):
    """Step 3/8: Highlight engine families & variants matched to detected GPU SM architectures."""

    def compose(self) -> ComposeResult:
        hw = self.app.hardware  # type: ignore[attr-defined]
        reg = build_default_registry()
        selections: list[Selection[str]] = []
        for adapter in reg.list_all():
            cid = f"{adapter.family}:{adapter.variant}"
            matched = adapter.matches_hardware(hw) if hw else True
            badge = "MATCHED" if matched else "other arch"
            preselect = cid in ("llama.cpp:baseline", "llama.cpp:llamAmpere", "strata:basalt") and matched
            selections.append(
                Selection(
                    f"{cid:<24} [{badge}]  protocols={','.join(adapter.protocols)}  lora={adapter.lora_capability}",
                    cid,
                    preselect,
                )
            )

        yield Header(show_clock=False)
        with Vertical(classes="wizard-body"):
            yield Static("Step 3/8 — Architecture-Filtered Engine Selection", classes="step-title")
            yield Static("Engines matching your detected GPU SM generation are pre-highlighted:")
            yield SelectionList[str](*selections, id="engine-list")
            with Horizontal(classes="nav-bar"):
                yield Button("← Back", id="btn-back")
                yield Button("Next: Starter Models →", id="btn-next", variant="primary")
        yield Footer()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        if event.button.id == "btn-back":
            self.app.pop_screen()
            return
        if event.button.id == "btn-next":
            sel_list = self.query_one("#engine-list", SelectionList)
            chosen = list(sel_list.selected)
            cfg.selected_engines = chosen or ["llama.cpp:baseline"]
            self.app.push_screen("starter_models")
