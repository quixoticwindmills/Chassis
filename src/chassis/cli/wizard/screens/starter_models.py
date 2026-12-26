"""Step 4/8: Multi-Select Starter Models, Existing Local Models Banner, Custom HF Repos & Live Fit Meter."""

from __future__ import annotations

from typing import Any

from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Checkbox, Footer, Header, Input, SelectionList, Static
from textual.widgets.selection_list import Selection

from chassis.cli.wizard.state import parse_hf_link, quick_scan_model_roots
from chassis.cli.wizard.widgets.fit_meter import FitMeterWidget
from chassis.core.workspace import Workspace
from chassis.engines.registry import build_registry
from chassis.library.hf_downloader import load_starter_models


def _format_model_option(entry: dict[str, Any]) -> str:
    tier = entry.get("vram_tier_gib", "?")
    name = entry.get("name", entry.get("id", "unknown"))
    quant = entry.get("quant", "")
    fmt = str(entry.get("format", "gguf")).upper()
    weights_gib = int(entry.get("estimated_weights_mib", 0)) / 1024.0
    tags = ", ".join(str(t) for t in (entry.get("tags") or [])[:3])
    size_str = f"~{weights_gib:.1f} GB" if weights_gib > 0 else ""
    meta = " · ".join(part for part in (fmt, quant, size_str, tags) if part)
    return f"[{tier}GB] {name}  ({meta})"


class StarterModelsScreen(Screen[None]):
    """Step 4/8: Multi-select starter models, add custom Hugging Face repos, and inspect live VRAM/RAM fit."""

    BINDINGS = [
        ("escape", "go_back", "Back"),
        ("ctrl+n", "go_next", "Next"),
    ]

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self._option_entries: dict[str, dict[str, Any]] = {}
        self._custom_urls: list[str] = []

    def compose(self) -> ComposeResult:
        hw = self.app.hardware  # type: ignore[attr-defined]
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        usable_vram = sum(g.vram_usable_mib for g in hw.gpus) if (hw and hw.gpus) else 24576
        usable_ram = hw.host_memory.ram_usable_mib if hw else 32768

        # Derive allowed artifact formats directly from the user's selected engines
        reg = build_registry(Workspace(cfg.chassis_home))
        allowed_formats: set[str] = set()
        for comp in cfg.selected_engines:
            try:
                adapter = reg.get(comp)
                allowed_formats.update(getattr(adapter, "supported_formats", ()))
            except KeyError:
                pass

        raw_catalog = load_starter_models(
            max_vram_mib=usable_vram,
            max_ram_mib=usable_ram,
            selected_engines=cfg.selected_engines,
            include_upcoming=False,
        )
        catalog = (
            [m for m in raw_catalog if str(m.get("format", "gguf")).lower() in allowed_formats]
            if allowed_formats
            else raw_catalog
        )

        # Quick-scan external model roots so users with local weights see them immediately
        local_models = quick_scan_model_roots(cfg.external_model_roots, limit=50, registry=reg)
        if local_models:
            sample = ", ".join(p.name for p in local_models[:3])
            more = f" (+{len(local_models) - 3} more)" if len(local_models) > 3 else ""
            local_banner = (
                f"✓ Local Models Detected: {len(local_models)} file(s) in external roots "
                f"({sample}{more}). Leave all unchecked below to use only your existing weights."
            )
        else:
            local_banner = (
                "• No local models detected in external roots — check one or more starter models below, "
                "add a Hugging Face repo, or leave unchecked to add models later."
            )

        selected_ids = set(cfg.effective_starter_models())
        self._custom_urls = list(cfg.effective_custom_hf_urls())
        self._option_entries = {}
        selections: list[Selection[str]] = []
        for m in catalog:
            mid = str(m["id"])
            self._option_entries[mid] = m
            selections.append(Selection(_format_model_option(m), mid, mid in selected_ids))

        yield Header(show_clock=False)
        with VerticalScroll(classes="wizard-body"):
            yield Static("Step 4/8 — Model Selection (Optional · Multi-Select)", classes="step-title")
            yield Static(local_banner, id="local-models-banner", classes="help-text")
            yield Static(
                "Use ↑/↓ to inspect VRAM & RAM fit in the meter below, and [Space] to check/uncheck "
                "any number of models to include:",
                classes="help-text",
            )
            if selections:
                yield SelectionList[str](*selections, id="model-list")
            else:
                yield Static(
                    "No catalog models match your current VRAM + selected engine formats. "
                    "Add a custom Hugging Face repo below or continue.",
                    id="empty-catalog-note",
                )

            yield FitMeterWidget(
                usable_vram_mib=usable_vram,
                usable_ram_mib=usable_ram,
                id="fit-meter",
            )

            yield Static("\nAdd custom Hugging Face repo(s) or direct file URLs (optional):")
            with Horizontal(classes="port-row"):
                yield Input(
                    value="",
                    placeholder="owner/repo or https://huggingface.co/owner/repo/blob/main/model.gguf",
                    id="input-custom-hf",
                )
                yield Button("+ Add Repo", id="btn-add-hf")
            yield Static(self._render_custom_hf_list(), id="custom-hf-list", classes="help-text")

            yield Checkbox(
                "Download selected starter model(s) during the final installation step "
                "(uncheck to queue for Web UI instead) [Space]",
                value=cfg.download_models_now,
                id="chk-download-now",
            )
            yield Static("", id="error-banner", classes="error-banner")
        with Horizontal(classes="nav-bar"):
            yield Button("← Back [Esc]", id="btn-back")
            yield Button("Next: Model Roles [Ctrl+N] →", id="btn-next", variant="primary")
        yield Footer()

    def _render_custom_hf_list(self) -> str:
        if not self._custom_urls:
            return "Custom HF queue: none"
        return "Custom HF queue:\n" + "\n".join(f"  • {u}" for u in self._custom_urls)

    def on_mount(self) -> None:
        if self._option_entries:
            sel_list = self.query_one("#model-list", SelectionList)
            first_id = next(iter(self._option_entries))
            self.query_one("#fit-meter", FitMeterWidget).update_for_model(self._option_entries[first_id])
            sel_list.focus()
        else:
            self.query_one("#fit-meter", FitMeterWidget).update_for_model(None)

    def on_selection_list_selection_highlighted(
        self, event: SelectionList.SelectionHighlighted[str]
    ) -> None:
        mid = str(event.selection.value)
        entry = self._option_entries.get(mid)
        self.query_one("#fit-meter", FitMeterWidget).update_for_model(entry)

    def _add_custom_hf_from_input(self) -> bool:
        inp = self.query_one("#input-custom-hf", Input)
        err = self.query_one("#error-banner", Static)
        raw = inp.value.strip()
        if not raw:
            return True
        try:
            parse_hf_link(raw)
        except ValueError as exc:
            err.update(str(exc))
            return False
        if raw not in self._custom_urls:
            self._custom_urls.append(raw)
        inp.value = ""
        err.update("")
        self.query_one("#custom-hf-list", Static).update(self._render_custom_hf_list())
        return True

    def action_go_back(self) -> None:
        self.app.pop_screen()

    def action_go_next(self) -> None:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        if not self._add_custom_hf_from_input():
            return

        chosen_models: list[str] = []
        if self._option_entries:
            sel_list = self.query_one("#model-list", SelectionList)
            chosen_models = [str(v) for v in sel_list.selected]

        cfg.selected_starter_models = chosen_models
        cfg.custom_hf_urls = list(self._custom_urls)
        cfg.download_models_now = bool(self.query_one("#chk-download-now", Checkbox).value)

        # Keep legacy singular fields synchronized for backward compatibility
        if chosen_models:
            cfg.selected_starter_model = chosen_models[0]
            cfg.custom_hf_url = self._custom_urls[0] if self._custom_urls else None
        elif self._custom_urls:
            cfg.selected_starter_model = "custom_hf"
            cfg.custom_hf_url = self._custom_urls[0]
        else:
            cfg.selected_starter_model = "skip"
            cfg.custom_hf_url = None

        self.app.push_screen("roles")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-add-hf":
            self._add_custom_hf_from_input()
        elif event.button.id == "btn-back":
            self.action_go_back()
        elif event.button.id == "btn-next":
            self.action_go_next()
