"""Step 3/8: Router (`llama-swap`) & Architecture-Filtered Engine Selection."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Footer, Header, Input, SelectionList, Static
from textual.widgets.selection_list import Selection

from chassis.cli.wizard.installer import describe_component_install_action
from chassis.cli.wizard.state import detect_local_binaries
from chassis.core.workspace import Workspace
from chassis.engines.registry import build_registry


class EnginesScreen(Screen[None]):
    """Step 3/8: Highlight engine families matched to GPU SM arch and show local vs. git-build status."""

    BINDINGS = [
        ("escape", "go_back", "Back"),
        ("ctrl+n", "go_next", "Next"),
    ]

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self._detected: dict[str, str] = {}

    def compose(self) -> ComposeResult:
        hw = self.app.hardware  # type: ignore[attr-defined]
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        ws = Workspace(cfg.chassis_home)
        reg = build_registry(ws)
        self._detected = (
            {}
            if getattr(cfg, "ignore_system_binaries", False)
            else detect_local_binaries(workspace=ws, registry=reg)
        )
        for k, v in cfg.local_binaries.items():
            if v:
                self._detected[k] = v

        default_ids = set(reg.default_engines_for_hardware(hw)) if hw else {"llama.cpp:baseline", "vllm:baseline", "strata:baseline"}
        selections: list[Selection[str]] = []
        for manifest in sorted(reg.list_manifests(), key=lambda m: (m.family, -m.priority, m.variant)):
            adapter = reg.get(manifest.id)
            cid = manifest.id
            matched = adapter.matches_hardware(hw) if hw else True
            badge = "MATCHED" if matched else "other GPU"
            tier_tag = f"{manifest.tier}" + (f" ← {manifest.extends}" if manifest.extends else "")
            action_tag = describe_component_install_action(cid, self._detected, registry=reg)
            fmts = ",".join(getattr(adapter, "supported_formats", ()))
            preselect = (cid in default_ids) or (cid in cfg.selected_engines)
            selections.append(
                Selection(
                    f"{cid:<24} [{badge} · {tier_tag} · {action_tag}]  formats={fmts}",
                    cid,
                    preselect,
                )
            )

        router_found = self._detected.get("llama-swap", "")
        router_status = (
            f"✓ Detected llama-swap at {router_found}"
            if router_found
            else "• Not on PATH — will clone & build locally with Go during installation (or paste path below)"
        )

        yield Header(show_clock=False)
        with VerticalScroll(classes="wizard-body"):
            yield Static("Step 3/8 — Inference Engines & Router (llama-swap)", classes="step-title")
            yield Static(
                "Engines built for your GPU are pre-selected below. Engines not already on PATH will be "
                "cloned and built locally inside CHASSIS_HOME during the final installation step (↑/↓ + Space):",
                classes="help-text",
            )
            yield SelectionList[str](*selections, id="engine-list")

            yield Static(f"\nRouter (llama-swap): {router_status}")
            yield Input(
                value=router_found,
                placeholder="/usr/local/bin/llama-swap (leave blank to clone & build locally)",
                id="input-llama-swap",
            )
        with Horizontal(classes="nav-bar"):
            yield Button("← Back [Esc]", id="btn-back")
            yield Button("Next: Model Selection [Ctrl+N] →", id="btn-next", variant="primary")
        yield Footer()

    def action_go_back(self) -> None:
        self.app.pop_screen()

    def action_go_next(self) -> None:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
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

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-back":
            self.action_go_back()
        elif event.button.id == "btn-next":
            self.action_go_next()
