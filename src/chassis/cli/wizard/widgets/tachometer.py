"""Live terminal tok/s tachometer, Unicode sparkline, and thermal bar for Step 8 smoke test."""

from __future__ import annotations

from textual.widgets import Static

_SPARK_CHARS = "▁▂▃▄▅▆▇█"


def render_sparkline(samples: list[float]) -> str:
    if not samples:
        return "────────"
    lo = min(samples)
    hi = max(samples)
    span = max(1e-6, hi - lo)
    out = []
    for val in samples[-24:]:
        idx = int(round(((val - lo) / span) * (len(_SPARK_CHARS) - 1)))
        out.append(_SPARK_CHARS[max(0, min(len(_SPARK_CHARS) - 1, idx))])
    return "".join(out)


def render_tachometer_text(
    *,
    tps: float,
    history: list[float],
    temp_c: int | None = None,
    power_w: float | None = None,
    status: str = "READY",
) -> str:
    gauge_fill = max(0, min(20, int(round(min(tps, 150.0) / 150.0 * 20))))
    gauge = "█" * gauge_fill + "░" * (20 - gauge_fill)
    spark = render_sparkline(history)
    temp_str = f"{temp_c}°C" if temp_c is not None else "n/a"
    pwr_str = f"{power_w:.0f}W" if power_w is not None else "n/a"
    return (
        f"Tachometer [{status}]: {tps:6.1f} tok/s  [{gauge}]\n"
        f"  Sparkline: {spark}  |  Temp: {temp_str}  |  Power: {pwr_str}"
    )


class TachometerWidget(Static):
    """Live tok/s tachometer, sparkline, and thermal readout."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(render_tachometer_text(tps=0.0, history=[], status="IDLE"), **kwargs)
        self.history: list[float] = []

    def push_sample(
        self,
        tps: float,
        *,
        temp_c: int | None = None,
        power_w: float | None = None,
        status: str = "RUNNING",
    ) -> None:
        self.history.append(tps)
        self.update(
            render_tachometer_text(
                tps=tps,
                history=self.history,
                temp_c=temp_c,
                power_w=power_w,
                status=status,
            )
        )
