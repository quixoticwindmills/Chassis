"""Live segmented VRAM + Host RAM Fit Meter widget for starter model selection."""

from __future__ import annotations

from typing import Any

from textual.widgets import Static


def render_fit_meter(
    model_entry: dict[str, Any] | None,
    *,
    usable_vram_mib: int,
    usable_ram_mib: int,
) -> str:
    """Render an interactive segmented VRAM + Host RAM fit meter bar."""
    if model_entry is None or model_entry.get("id") == "skip":
        return (
            "Fit Meter: Skip starter download — existing local models will be indexed zero-copy.\n"
            f"  Rig Capacity: VRAM {usable_vram_mib / 1024:.1f} GiB | Host RAM {usable_ram_mib / 1024:.1f} GiB"
        )

    weights = int(model_entry.get("estimated_weights_mib", 0))
    offload = str(model_entry.get("offload_strategy", "vram_only"))
    if offload == "moe_ram_offload" and weights > int(usable_vram_mib * 0.85):
        vram_need = int(usable_vram_mib * 0.80)
        ram_need = max(2048, weights - vram_need + 2048)
    else:
        vram_need = weights + 1536
        ram_need = 1024

    vram_pct = min(1.0, vram_need / max(1, usable_vram_mib))
    ram_pct = min(1.0, ram_need / max(1, usable_ram_mib))
    v_fill = max(1, int(round(vram_pct * 24)))
    r_fill = max(1, int(round(ram_pct * 24)))

    v_bar = "▓" * v_fill + "░" * (24 - v_fill)
    r_bar = "▒" * r_fill + "░" * (24 - r_fill)
    fit_badge = "FITS" if (vram_need <= usable_vram_mib and ram_need <= usable_ram_mib) else "TIGHT / OFFLOAD"

    return (
        f"Fit Meter [{fit_badge}] — {model_entry.get('name')} ({offload})\n"
        f"  VRAM: [{v_bar}] {vram_need / 1024:5.1f} / {usable_vram_mib / 1024:5.1f} GiB\n"
        f"  RAM : [{r_bar}] {ram_need / 1024:5.1f} / {usable_ram_mib / 1024:5.1f} GiB"
    )


class FitMeterWidget(Static):
    """Updates live as the user arrows through candidate starter models."""

    def __init__(self, *, usable_vram_mib: int, usable_ram_mib: int, **kwargs: object) -> None:
        super().__init__(
            render_fit_meter(None, usable_vram_mib=usable_vram_mib, usable_ram_mib=usable_ram_mib),
            **kwargs,
        )
        self.usable_vram_mib = usable_vram_mib
        self.usable_ram_mib = usable_ram_mib

    def update_for_model(self, model_entry: dict[str, Any] | None) -> None:
        self.update(
            render_fit_meter(
                model_entry,
                usable_vram_mib=self.usable_vram_mib,
                usable_ram_mib=self.usable_ram_mib,
            )
        )
