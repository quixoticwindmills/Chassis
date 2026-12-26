"""Step 6/8: Customizable Opt-In GPU Power Profiles & Linux bwrap Worker Sandboxing."""

from __future__ import annotations

import os
import re
import shutil

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Checkbox, Footer, Header, Input, Static

from chassis.cli.wizard.state import build_default_power_profiles
from chassis.core.models import PowerProfile


def _slug(name: str, fallback: str) -> str:
    s = re.sub(r"[^a-z0-9_]+", "_", name.strip().lower()).strip("_")
    return s or fallback


class PowerSandboxScreen(Screen[None]):
    """Step 6/8: Customize opt-in GPU power profiles/limits and opt-in Linux bwrap sandboxing."""

    BINDINGS = [
        ("escape", "go_back", "Back"),
        ("ctrl+n", "go_next", "Next"),
    ]

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self._profile_rows: list[PowerProfile] = []

    def _initial_profiles(self) -> list[PowerProfile]:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        hw = self.app.hardware  # type: ignore[attr-defined]
        if cfg.power_profiles:
            return [p.model_copy(deep=True) for p in cfg.power_profiles]
        if hw and hw.gpus:
            return build_default_power_profiles(hw)
        return [
            PowerProfile(id="silent", label="Silent", limits_w={}),
            PowerProfile(id="balanced", label="Balanced", limits_w={}),
            PowerProfile(id="max_perf", label="Max Perf", limits_w={}),
        ]

    def compose(self) -> ComposeResult:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        hw = self.app.hardware  # type: ignore[attr-defined]
        gpus = hw.gpus if hw else []
        self._profile_rows = self._initial_profiles()

        bwrap_path = shutil.which("bwrap") if os.name == "posix" else None
        bwrap_available = bool(bwrap_path)
        if os.name != "posix":
            bwrap_note = "Linux-only (Windows uses Job Object containment automatically)"
        elif bwrap_path:
            bwrap_note = f"bubblewrap detected at {bwrap_path}"
        else:
            bwrap_note = "bubblewrap (bwrap) not found on PATH — install it to enable offline sandboxing"

        yield Header(show_clock=False)
        with VerticalScroll(classes="wizard-body"):
            yield Static("Step 6/8 — GPU Power Profiles & Worker Sandboxing", classes="step-title")
            yield Static(
                "Chassis always monitors GPU temperature and wattage with zero admin privileges. "
                "Optionally enable power limiting below to switch between quiet/efficient and full-power "
                "profiles (pre-filled at ~65% / ~80% / 100% of your GPUs' NVML limits — edit any name or wattage):",
                classes="help-text",
            )
            yield Checkbox(
                "Enable opt-in GPU power limiting & named Power Profiles [Space]",
                value=cfg.power_enabled,
                id="chk-power",
            )

            with Vertical(id="power-details"):
                with Vertical(id="power-preview"):
                    if gpus:
                        gpu_bounds = "  |  ".join(
                            f"{g.pool} ({g.pci_bus_id[-7:]}): "
                            f"{int(g.power_min_w or 100)}–{int(g.power_max_w or 350)}W"
                            for g in gpus
                        )
                        yield Static(f"Detected GPU wattage bounds: {gpu_bounds}")
                    for idx, prof in enumerate(self._profile_rows):
                        with Horizontal(classes="profile-row", id=f"prof-row-{idx}"):
                            yield Static(f"#{idx + 1}", classes="port-label")
                            yield Input(
                                value=prof.label,
                                placeholder="Profile name",
                                id=f"prof-name-{idx}",
                            )
                            for g_idx, gpu in enumerate(gpus):
                                cur_w = prof.limits_w.get(
                                    gpu.pci_bus_id,
                                    int(gpu.power_default_w or gpu.power_max_w or 300),
                                )
                                yield Static(f"{gpu.pool}(W):", classes="port-label")
                                yield Input(
                                    value=str(cur_w),
                                    id=f"prof-w-{idx}-{g_idx}",
                                    classes="profile-watts",
                                )
                    yield Button("+ Add Power Profile", id="btn-add-profile")

                yield Static(
                    "\nOptional combined rig PSU cap in Watts (safety ceiling across all GPUs combined):"
                )
                yield Input(
                    value=str(cfg.power_psu_cap_w) if cfg.power_psu_cap_w is not None else "",
                    placeholder="e.g. 650 (leave blank for per-GPU NVML limits only)",
                    id="input-psu-cap",
                )

            yield Static(
                f"\nLinux Worker Sandboxing ({bwrap_note}):\n"
                "When enabled, each inference engine runs inside an isolated offline sandbox with zero "
                "network access and no access to your home folder or secrets."
            )
            yield Checkbox(
                "Enable Linux bwrap --unshare-net offline worker sandboxing by default [Space]",
                value=bwrap_available and cfg.sandbox_profile == "linux_bwrap_offline",
                disabled=not bwrap_available,
                id="chk-sandbox",
            )
            yield Static("", id="error-banner", classes="error-banner")
        with Horizontal(classes="nav-bar"):
            yield Button("← Back [Esc]", id="btn-back")
            yield Button("Next: Networking & Remote Access [Ctrl+N] →", id="btn-next", variant="primary")
        yield Footer()

    def on_mount(self) -> None:
        enabled = bool(self.query_one("#chk-power", Checkbox).value)
        self.query_one("#power-details", Vertical).display = enabled

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        if event.checkbox.id == "chk-power":
            self.query_one("#power-details", Vertical).display = bool(event.value)

    async def _add_profile_row(self) -> None:
        hw = self.app.hardware  # type: ignore[attr-defined]
        gpus = hw.gpus if hw else []
        idx = len(self._profile_rows)
        default_limits = {
            g.pci_bus_id: int(round((g.power_default_w or g.power_max_w or 300.0) * 0.75))
            for g in gpus
        }
        new_prof = PowerProfile(
            id=f"custom_{idx + 1}",
            label=f"Custom {idx + 1}",
            limits_w=default_limits,
        )
        self._profile_rows.append(new_prof)

        container = self.query_one("#power-preview", Vertical)
        add_btn = self.query_one("#btn-add-profile", Button)
        row_children: list[Static | Input] = [
            Static(f"#{idx + 1}", classes="port-label"),
            Input(value=new_prof.label, placeholder="Profile name", id=f"prof-name-{idx}"),
        ]
        for g_idx, gpu in enumerate(gpus):
            row_children.append(Static(f"{gpu.pool}(W):", classes="port-label"))
            row_children.append(
                Input(
                    value=str(default_limits[gpu.pci_bus_id]),
                    id=f"prof-w-{idx}-{g_idx}",
                    classes="profile-watts",
                )
            )
        await container.mount(Horizontal(*row_children, classes="profile-row", id=f"prof-row-{idx}"), before=add_btn)

    def action_go_back(self) -> None:
        self.app.pop_screen()

    def action_go_next(self) -> None:
        cfg = self.app.wizard_config  # type: ignore[attr-defined]
        hw = self.app.hardware  # type: ignore[attr-defined]
        gpus = hw.gpus if hw else []
        err_widget = self.query_one("#error-banner", Static)
        power_enabled = bool(self.query_one("#chk-power", Checkbox).value)

        if power_enabled:
            raw_cap = self.query_one("#input-psu-cap", Input).value.strip()
            if raw_cap:
                if not raw_cap.isdigit() or int(raw_cap) < 50:
                    err_widget.update("Combined PSU cap must be a whole number of Watts (>= 50) or left blank.")
                    return
                cfg.power_psu_cap_w = int(raw_cap)
            else:
                cfg.power_psu_cap_w = None

            # Collect customized power profiles and validate each GPU limit against NVML bounds
            custom_profiles: list[PowerProfile] = []
            seen_ids: set[str] = set()
            for idx, orig in enumerate(self._profile_rows):
                name_val = self.query_one(f"#prof-name-{idx}", Input).value.strip()
                if not name_val:
                    continue
                pid = _slug(name_val, orig.id)
                if pid in seen_ids:
                    pid = f"{pid}_{idx + 1}"
                seen_ids.add(pid)
                limits: dict[str, int] = {}
                for g_idx, gpu in enumerate(gpus):
                    raw_w = self.query_one(f"#prof-w-{idx}-{g_idx}", Input).value.strip()
                    if not raw_w.isdigit():
                        err_widget.update(
                            f"Profile '{name_val}' {gpu.pool} wattage must be a whole number (got {raw_w!r})."
                        )
                        return
                    w = int(raw_w)
                    min_w = int(gpu.power_min_w) if gpu.power_min_w is not None else 50
                    max_w = int(gpu.power_max_w) if gpu.power_max_w is not None else 1000
                    if w < min_w or w > max_w:
                        err_widget.update(
                            f"Profile '{name_val}' {gpu.pool} wattage {w}W is outside GPU bounds [{min_w}W, {max_w}W]."
                        )
                        return
                    limits[gpu.pci_bus_id] = w
                custom_profiles.append(PowerProfile(id=pid, label=name_val, limits_w=limits))

            if custom_profiles:
                cfg.power_profiles = custom_profiles

        err_widget.update("")
        cfg.power_enabled = power_enabled
        chk_sandbox = self.query_one("#chk-sandbox", Checkbox)
        cfg.sandbox_profile = (
            "linux_bwrap_offline"
            if (not chk_sandbox.disabled and chk_sandbox.value)
            else "direct"
        )
        self.app.push_screen("networking")

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-add-profile":
            await self._add_profile_row()
        elif event.button.id == "btn-back":
            self.action_go_back()
        elif event.button.id == "btn-next":
            self.action_go_next()
