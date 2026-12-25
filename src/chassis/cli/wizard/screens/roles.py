"""Step 5/8: Desired Model Types / Roles (Color-Coded + API Exposure)."""

from __future__ import annotations

import re

from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Footer, Header, Input, SelectionList, Static
from textual.widgets.selection_list import Selection

from chassis.core.models import RoleDefinition, _default_role_definitions

_EXTRA_COLORS = ("#38bdf8", "#f472b6", "#fb7185", "#4ade80", "#facc15", "#c084fc")


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9._-]+", "-", name.strip().lower()).strip("-")


class RolesScreen(Screen[None]):
    """Step 5/8: Choose default & custom model types/roles (API-exposed or organization-only)."""

    BINDINGS = [
        ("escape", "go_back", "Back"),
        ("ctrl+n", "go_next", "Next"),
    ]

    def _candidate_roles(self) -> tuple[list[RoleDefinition], set[str]]:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        selected_ids = {r.id for r in cfg.role_definitions}
        by_id: dict[str, RoleDefinition] = {r.id: r for r in _default_role_definitions()}
        for r in cfg.role_definitions:
            by_id[r.id] = r
        return list(by_id.values()), selected_ids

    def compose(self) -> ComposeResult:
        candidates, selected_ids = self._candidate_roles()

        selections = [
            Selection(
                f"{r.label:<14} ({r.id})  [{'API role' if r.api_exposed else 'org-only'}]  — {r.desc}",
                r.id,
                r.id in selected_ids,
            )
            for r in candidates
        ]

        yield Header(show_clock=False)
        with VerticalScroll(classes="wizard-body"):
            yield Static("Step 5/8 — Model Roles & Categories", classes="step-title")
            yield Static(
                "Roles let your apps (OpenCode, Claude Code, Canary, SillyTavern) request a stable name "
                "like 'chatting', 'coding', or 'research' instead of hardcoding a specific model file. "
                "When you swap models later, your apps keep working automatically (↑/↓ + Space to toggle):",
                classes="help-text",
            )
            yield SelectionList[str](*selections, id="roles-list")

            yield Static("\nAdd extra API-exposed roles (comma-separated, e.g. vision, agent, roleplay):")
            yield Input(placeholder="vision, roleplay (optional)", id="input-custom-api-roles")

            yield Static("\nAdd extra organization-only groups (comma-separated, for sorting cards in UI):")
            yield Input(placeholder="archive, benchmarks (optional)", id="input-custom-org-roles")

            with Horizontal(classes="nav-bar"):
                yield Button("← Back [Esc]", id="btn-back")
                yield Button("Next: Power & Sandbox [Ctrl+N] →", id="btn-next", variant="primary")
        yield Footer()

    def action_go_back(self) -> None:
        self.app.pop_screen()

    def action_go_next(self) -> None:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        sel_ids = set(self.query_one("#roles-list", SelectionList).selected)
        candidates, _ = self._candidate_roles()
        chosen: list[RoleDefinition] = [r for r in candidates if r.id in sel_ids]
        existing_ids = {r.id for r in chosen}

        color_idx = 0
        raw_api = self.query_one("#input-custom-api-roles", Input).value.strip()
        for item in [x.strip() for x in raw_api.split(",") if x.strip()]:
            rid = _slug(item)
            if rid and rid not in existing_ids:
                chosen.append(
                    RoleDefinition(
                        id=rid,
                        label=item.title(),
                        color=_EXTRA_COLORS[color_idx % len(_EXTRA_COLORS)],
                        api_exposed=True,
                        desc=f"Custom API role ({rid})",
                    )
                )
                existing_ids.add(rid)
                color_idx += 1

        raw_org = self.query_one("#input-custom-org-roles", Input).value.strip()
        for item in [x.strip() for x in raw_org.split(",") if x.strip()]:
            rid = _slug(item)
            if rid and rid not in existing_ids:
                chosen.append(
                    RoleDefinition(
                        id=rid,
                        label=item.title(),
                        color="#94a3b8",
                        api_exposed=False,
                        desc="Organization-only category",
                    )
                )
                existing_ids.add(rid)

        cfg.role_definitions = chosen or _default_role_definitions()
        self.app.push_screen("power_sandbox")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-back":
            self.action_go_back()
        elif event.button.id == "btn-next":
            self.action_go_next()
