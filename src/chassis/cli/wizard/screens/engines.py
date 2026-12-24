"""Step 3/8: Router (`llama-swap`) & Architecture-Filtered Engine Selection."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Footer, Header, Input, SelectionList, Static
from textual.widgets.selection_list import Selection

from chassis.cli.wizard.state import detect_local_binaries
from chassis.engines.registry import build_default_registry


class EnginesScreen(Screen[None]):
    """Step 3/8: Highlight engine families matched to GPU SM arch and detect local binaries."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self._detected: dict[str, str] = {}

    def compose(self) -> ComposeResult:
        hw = self.app.hardware  # type: ignore[attr-defined]
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        self._detected = detect_local_binaries()
        for k, v in cfg.local_binaries.items():
            if v:
                self._detected[k] = v

        reg = build_default_registry()
        selections: list[Selection[str]] = []
        for adapter in reg.list_all():
            cid = f"{adapter.family}:{adapter.variant}"
            matched = adapter.matches_hardware(hw) if hw else True
            badge = "MATCHED" if matched else "other arch"
            bin_tag = " · FOUND ON PATH" if cid in self._detected else ""
            preselect = (
                cid in ("llama.cpp:baseline", "llama.cpp:llamAmpere", "strata:basalt", "strata:basalt-ampere")
                and matched
            ) or cid in cfg.selected_engines
            selections.append(
                Selection(
                    f"{cid:<24} [{badge}{bin_tag}]  protocols={','.join(adapter.protocols)}",
                    cid,
                    preselect,
                )
            )

        router_found = self._detected.get("llama-swap", "")

        yield Header(show_clock=False)
        with VerticalScroll(classes="wizard-body"):
            yield Static("Step 3/8 — Router (llama-swap) & Engine Selection", classes="step-title")
            yield Static(
                "Engines matching your detected GPU SM generation are pre-selected. "
                "Local binaries found on PATH will be registered into upstream.lock.json and verified with doctor():"
            )
            yield SelectionList[str](*selections, id="engine-list")

            yield Static("Optional existing llama-swap binary path (auto-detected if on PATH; else install later in Engines tab):")
            yield Input(
                value=router_found,
                placeholder="/usr/local/bin/llama-swap (leave blank if not installed yet)",
                id="input-llama-swap",
            )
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

            bins = dict(cfg.local_binaries)
            for comp in cfg.selected_engines:
                if comp in self._detected and comp not in bins:
                    bins[comp] = self._detected[comp]
            swap_val = self.query_one("#input-llama-swap", Input).value.strip()
            if swap_val:
                bins["llama-swap"] = swap_val
            else:
                bins.pop("llama-swap", None)
            cfg.local_binaries = bins
            self.app.push_screen("starter_models")
