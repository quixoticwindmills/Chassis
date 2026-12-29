"""Step 5/8: Desired API Roles (flat v2 RolesConfig)."""

from __future__ import annotations

import re

from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Footer, Header, Input, SelectionList, Static
from textual.widgets.selection_list import Selection

from chassis.core.models import ApiRole, default_api_roles

_EXTRA_COLORS = ("#38bdf8", "#f472b6", "#fb7185", "#4ade80", "#facc15", "#c084fc")


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9._-]+", "-", name.strip().lower()).strip("-")


class RolesScreen(Screen[None]):
    """Step 5/8: Choose default & custom API roles (stable launchable endpoints, unpinned initially)."""

    BINDINGS = [
        ("escape", "go_back", "Back"),
        ("ctrl+n", "go_next", "Next"),
    ]

    def _candidate_roles(self) -> tuple[list[ApiRole], set[str]]:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        selected_ids = {r.id for r in cfg.roles}
        by_id: dict[str, ApiRole] = {r.id: r for r in default_api_roles()}
        for r in cfg.roles:
            by_id[r.id] = r
        return list(by_id.values()), selected_ids

    def compose(self) -> ComposeResult:
        candidates, selected_ids = self._candidate_roles()
        selections = [
            Selection(f"{r.label:<14} ({r.id})  — {r.desc}", r.id, r.id in selected_ids)
            for r in candidates
        ]
        yield Header(show_clock=False)
        with VerticalScroll(classes="wizard-body"):
            yield Static("Step 5/8 — API Roles", classes="step-title")
            yield Static(
                "API Roles are stable names like 'chatting' or 'coding' that apps request instead of "
                "hardcoding a specific model file. They are saved unpinned in roles.yaml and can be "
                "pinned to a config later with `chassis role set` (↑/↓ + Space to toggle):",
                classes="help-text",
            )
            yield SelectionList[str](*selections, id="roles-list")
            yield Static("\nAdd extra API roles (comma-separated, e.g. vision, agent, roleplay):")
            yield Input(placeholder="vision, roleplay (optional)", id="input-custom-roles")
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
        chosen: list[ApiRole] = [r for r in candidates if r.id in sel_ids]
        existing_ids = {r.id for r in chosen}
        color_idx = 0
        raw = self.query_one("#input-custom-roles", Input).value.strip()
        for item in [x.strip() for x in raw.split(",") if x.strip()]:
            rid = _slug(item)
            if rid and rid not in existing_ids:
                chosen.append(ApiRole(id=rid, label=item.title(), color=_EXTRA_COLORS[color_idx % len(_EXTRA_COLORS)], desc=f"Custom API role ({rid})", config_id=None))
                existing_ids.add(rid)
                color_idx += 1
        cfg.roles = chosen or default_api_roles()
        self.app.push_screen("power_sandbox")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-back":
            self.action_go_back()
        elif event.button.id == "btn-next":
            self.action_go_next()
