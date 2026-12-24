"""Step 4/8: VRAM-Tiered Starter Models with Live Segmented Model vs. KV Cache + RAM Fit Meter."""

from __future__ import annotations

from typing import Any

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import Button, Footer, Header, OptionList, Static
from textual.widgets.option_list import Option

from chassis.cli.wizard.widgets.fit_meter import FitMeterWidget
from chassis.library.hf_downloader import load_starter_models


class StarterModelsScreen(Screen[None]):
    """Step 4/8: Pick a starter model or skip (always pinned #1) with live Model/KV/RAM fit meter."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self._entries: list[dict[str, Any]] = []

    def compose(self) -> ComposeResult:
        hw = self.app.hardware  # type: ignore[attr-defined]
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        usable_vram = sum(g.vram_usable_mib for g in hw.gpus) if (hw and hw.gpus) else 24576
        usable_ram = hw.host_memory.ram_usable_mib if hw else 32768

        skip_entry: dict[str, Any] = {
            "id": "skip",
            "name": "Skip / Use Existing Local Models",
        }
        catalog = load_starter_models(
            max_vram_mib=usable_vram,
            max_ram_mib=usable_ram,
            selected_engines=cfg.selected_engines,
            include_upcoming=False,
        )
        self._entries = [skip_entry, *catalog]

        options = [
            Option(
                f"1. {skip_entry['name']}"
                if idx == 0
                else f"{idx + 1}. [{m.get('vram_tier_gib', '?')}GB] {m.get('name')} ({m.get('quant')})",
                id=str(m["id"]),
            )
            for idx, m in enumerate(self._entries)
        ]

        yield Header(show_clock=False)
        with Vertical(classes="wizard-body"):
            yield Static("Step 4/8 — VRAM-Tiered Starter Models (Optional)", classes="step-title")
            yield Static(
                "Filtered to your rig's usable VRAM/RAM and selected engines. "
                "If chosen, download runs after Step 8 review:"
            )
            yield OptionList(*options, id="model-list")
            yield FitMeterWidget(
                usable_vram_mib=usable_vram,
                usable_ram_mib=usable_ram,
                id="fit-meter",
            )
            with Horizontal(classes="nav-bar"):
                yield Button("← Back", id="btn-back")
                yield Button("Next: Model Types & Roles →", id="btn-next", variant="primary")
        yield Footer()

    def on_mount(self) -> None:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        opt_list = self.query_one("#model-list", OptionList)
        target_idx = 0
        for idx, entry in enumerate(self._entries):
            if str(entry["id"]) == cfg.selected_starter_model:
                target_idx = idx
                break
        else:
            cfg.selected_starter_model = "skip"
        opt_list.highlighted = target_idx
        self.query_one("#fit-meter", FitMeterWidget).update_for_model(self._entries[target_idx])

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        idx = event.option_index
        if 0 <= idx < len(self._entries):
            entry = self._entries[idx]
            self.app.wizard_config.selected_starter_model = str(entry["id"])  # type: ignore[attr-defined]
            self.query_one("#fit-meter", FitMeterWidget).update_for_model(entry)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-back":
            self.app.pop_screen()
            return
        if event.button.id == "btn-next":
            self.app.push_screen("roles")
