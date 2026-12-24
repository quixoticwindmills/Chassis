"""Live segmented Model Weights vs. KV Cache + Host RAM Fit Meter widget for starter model selection."""

from __future__ import annotations

from typing import Any

from textual.widgets import Static


def estimate_starter_kv_mib(model_entry: dict[str, Any]) -> int:
    """Return explicit `estimated_kv_mib` or derive a realistic Q8_0 KV estimate from context & weight size."""
    explicit = model_entry.get("estimated_kv_mib")
    if explicit is not None:
        return max(256, int(explicit))
    n_ctx = int(model_entry.get("recommended_n_ctx", 32768))
    weights_mib = int(model_entry.get("estimated_weights_mib", 8192))
    # Heuristic: ~0.04 MiB per token for ~8-12B, ~0.06 MiB/tok for ~27-35B at Q8_0 KV
    mib_per_1k_ctx = 40.0 if weights_mib < 12000 else 64.0
    return max(512, int(round((n_ctx / 1024.0) * mib_per_1k_ctx)))


def render_fit_meter(
    model_entry: dict[str, Any] | None,
    *,
    usable_vram_mib: int,
    usable_ram_mib: int,
) -> str:
    """Render an interactive segmented Model Weights vs. KV Cache + Host RAM fit meter bar."""
    if model_entry is None or model_entry.get("id") == "skip":
        return (
            "Fit Meter: Skip starter download — existing local models & mmproj files will be indexed zero-copy.\n"
            f"  Rig Capacity: VRAM {usable_vram_mib / 1024:.1f} GiB | Host RAM {usable_ram_mib / 1024:.1f} GiB"
        )

    weights = int(model_entry.get("estimated_weights_mib", 0))
    kv_est = estimate_starter_kv_mib(model_entry)
    n_ctx = int(model_entry.get("recommended_n_ctx", 32768))
    offload = str(model_entry.get("offload_strategy", "vram_only"))
    if offload == "moe_ram_offload" and (weights + kv_est) > int(usable_vram_mib * 0.85):
        vram_weights = int(usable_vram_mib * 0.65)
        ram_need = max(2048, weights - vram_weights + 2048)
    else:
        vram_weights = weights
        ram_need = 1024

    vram_total_need = vram_weights + kv_est
    bar_width = 24
    w_cells = min(bar_width, max(1, int(round((vram_weights / max(1, usable_vram_mib)) * bar_width))))
    kv_cells = min(
        bar_width - w_cells,
        max(1, int(round((kv_est / max(1, usable_vram_mib)) * bar_width))),
    )
    free_cells = max(0, bar_width - w_cells - kv_cells)

    ram_pct = min(1.0, ram_need / max(1, usable_ram_mib))
    r_fill = max(1, int(round(ram_pct * bar_width)))

    v_bar = "█" * w_cells + "▓" * kv_cells + "░" * free_cells
    r_bar = "▒" * r_fill + "░" * (bar_width - r_fill)
    fit_badge = "FITS" if (vram_total_need <= usable_vram_mib and ram_need <= usable_ram_mib) else "TIGHT / OFFLOAD"

    return (
        f"Fit Meter [{fit_badge}] — {model_entry.get('name')} ({offload}, {n_ctx // 1024}K ctx)\n"
        f"  VRAM: [{v_bar}] Model {vram_weights / 1024:4.1f}G + KV {kv_est / 1024:3.1f}G / {usable_vram_mib / 1024:5.1f} GiB\n"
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
