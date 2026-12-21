"""Animated ASCII/braille Chassis rig-assembly boot widget running concurrently with probes."""

from __future__ import annotations

from textual.reactive import reactive
from textual.widgets import Static

_FRAMES: tuple[str, ...] = (
    (
        "  ╔══════════════════════════════════╗\n"
        "  ║  ⠋ CHASSIS RIG ASSEMBLY  [SCAN]  ║\n"
        "  ║  ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  ║\n"
        "  ╚══════════════════════════════════╝"
    ),
    (
        "  ╔══════════════════════════════════╗\n"
        "  ║  ⠹ CHASSIS RIG ASSEMBLY  [NVML]  ║\n"
        "  ║  ██████░░░░░░░░░░░░░░░░░░░░░░░░  ║\n"
        "  ╚══════════════════════════════════╝"
    ),
    (
        "  ╔══════════════════════════════════╗\n"
        "  ║  ⠼ CHASSIS RIG ASSEMBLY  [PCIe]  ║\n"
        "  ║  ████████████████░░░░░░░░░░░░░░  ║\n"
        "  ╚══════════════════════════════════╝"
    ),
    (
        "  ╔══════════════════════════════════╗\n"
        "  ║  ⠧ CHASSIS RIG ASSEMBLY  [P2P ]  ║\n"
        "  ║  █████████████████████████░░░░░  ║\n"
        "  ╚══════════════════════════════════╝"
    ),
    (
        "  ╔══════════════════════════════════╗\n"
        "  ║  ✓ CHASSIS RIG ONLINE   [READY]  ║\n"
        "  ║  ██████████████████████████████  ║\n"
        "  ╚══════════════════════════════════╝"
    ),
)


class RigAssemblyWidget(Static):
    """Displays crisp rig-assembly boot frames while hardware probes execute concurrently."""

    frame_index: reactive[int] = reactive(0)
    done: reactive[bool] = reactive(False)

    def __init__(self, *, no_anim: bool = False, **kwargs: object) -> None:
        super().__init__(_FRAMES[-1] if no_anim else _FRAMES[0], **kwargs)
        self.no_anim = no_anim
        self._timer = None

    def on_mount(self) -> None:
        if not self.no_anim and not self.done:
            self._timer = self.set_interval(0.12, self._advance_frame)

    def _advance_frame(self) -> None:
        if self.done:
            if self._timer is not None:
                self._timer.stop()
            self.update(_FRAMES[-1])
            return
        self.frame_index = (self.frame_index + 1) % (len(_FRAMES) - 1)
        self.update(_FRAMES[self.frame_index])

    def mark_complete(self) -> None:
        self.done = True
        if self._timer is not None:
            self._timer.stop()
        self.update(_FRAMES[-1])
