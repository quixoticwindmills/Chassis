"""Animated 4-second racecar-chassis title screen widget."""

from __future__ import annotations

from textual.reactive import reactive
from textual.widgets import Static

_BANNER = (
    "   ██████╗██╗  ██╗ █████╗ ███████╗███████╗██╗███████╗\n"
    "  ██╔════╝██║  ██║██╔══██╗██╔════╝██╔════╝██║██╔════╝\n"
    "  ██║     ███████║███████║███████╗███████╗██║███████╗\n"
    "  ██║     ██╔══██║██╔══██║╚════██║╚════██║██║╚════██║\n"
    "  ╚██████╗██║  ██║██║  ██║███████║███████║██║███████║\n"
    "   ╚═════╝╚═╝  ╚═╝╚═╝  ╚═╝╚══════╝╚══════╝╚═╝╚══════╝\n"
    "     Hardware-Adaptive Local LLM Serving Control Plane\n"
)

_FRAMES: tuple[str, ...] = (
    _BANNER
    + "\n"
    + "            ______/‾‾‾‾‾‾‾\\______\n"
    + "         __/  [ CHASSIS ]        \\__     ⠋ LIFTING BODYWORK...\n"
    + "        (___________________________)\n"
    + "               │             │\n"
    + "               ▼             ▼\n"
    + "          ╔═══════════════════════╗\n"
    + "      (◎)═╣  [ V12 GPU ENGINE ]   ╠═(◎)  Initializing rig bay...\n"
    + "          ╚═══════════════════════╝",
    _BANNER
    + "\n"
    + "            ______/‾‾‾‾‾‾‾\\______\n"
    + "         __/  [ CHASSIS ]        \\__     ⠙ PROBING PCIE & NVML...\n"
    + "        (___________________________)\n"
    + "               │             │\n"
    + "               ▼             ▼\n"
    + "          ╔═══════════════════════╗\n"
    + "      (◎)═╣  [ V12 GPU ENGINE ]   ╠═(◎)  Scanning NVIDIA GPUs...\n"
    + "          ╚═══════════════════════╝",
    _BANNER
    + "\n\n"
    + "            ______/‾‾‾‾‾‾‾\\______\n"
    + "         __/  [ CHASSIS ]        \\__     ⠹ LOWERING ONTO MOUNTS...\n"
    + "        (___________________________)\n"
    + "               ▼             ▼\n"
    + "          ╔═══════════════════════╗\n"
    + "      (◎)═╣  [ V12 GPU ENGINE ]   ╠═(◎)  Measuring VRAM & SM arch...\n"
    + "          ╚═══════════════════════╝",
    _BANNER
    + "\n\n"
    + "            ______/‾‾‾‾‾‾‾\\______\n"
    + "         __/  [ CHASSIS ]        \\__     ⠸ CHECKING BAR1 & REBAR...\n"
    + "        (___________________________)\n"
    + "               ▼             ▼\n"
    + "          ╔═══════════════════════╗\n"
    + "      (◎)═╣  [ V12 GPU ENGINE ]   ╠═(◎)  Inspecting P2P & kernel...\n"
    + "          ╚═══════════════════════╝",
    _BANNER
    + "\n\n\n"
    + "            ______/‾‾‾‾‾‾‾\\______\n"
    + "         __/  [ CHASSIS ]        \\__     ⠼ ALIGNING ENGINE BAY...\n"
    + "        (_______▼___________▼_______)\n"
    + "          ╔═══════════════════════╗\n"
    + "      (◎)═╣  [ V12 GPU ENGINE ]   ╠═(◎)  Checking CUDA & cuBLAS...\n"
    + "          ╚═══════════════════════╝",
    _BANNER
    + "\n\n\n"
    + "          ✦  ______/‾‾‾‾‾‾‾\\______  ✦\n"
    + "         __/  [ CHASSIS ]        \\__     ⠧ SLOTTING & LOCKING...\n"
    + "      (◎)═╩══[ V12 GPU ENGINE ]═══╩═(◎)\n"
    + "          ✧  ═══════════════════  ✧      Checking uv, git & cmake...",
    _BANNER
    + "\n\n"
    + "            ______/‾‾‾‾‾‾‾\\______\n"
    + "        ═__/  [ CHASSIS ONLINE ]  \\__═   ✓ RIG ASSEMBLED & READY\n"
    + "      (◎)═══[═══ GPU ENGINE ═══]═══(◎)   Click Start or press [Enter]",
)


class RigAssemblyWidget(Static):
    """Displays a 4-second racecar chassis drop-and-lock title animation."""

    frame_index: reactive[int] = reactive(0)
    done: reactive[bool] = reactive(False)

    def __init__(self, *, no_anim: bool = False, **kwargs: object) -> None:
        super().__init__(_FRAMES[-1] if no_anim else _FRAMES[0], **kwargs)
        self.no_anim = no_anim
        self._timer = None

    def on_mount(self) -> None:
        if not self.no_anim and not self.done:
            # 6 animated frames * ~0.65s = ~3.9s before locking on the final frame
            self._timer = self.set_interval(0.65, self._advance_frame)

    def _advance_frame(self) -> None:
        if self.done:
            if self._timer is not None:
                self._timer.stop()
            self.update(_FRAMES[-1])
            return
        next_idx = self.frame_index + 1
        if next_idx >= len(_FRAMES) - 1:
            self.mark_complete()
            return
        self.frame_index = next_idx
        self.update(_FRAMES[self.frame_index])

    def mark_complete(self) -> None:
        self.done = True
        if self._timer is not None:
            self._timer.stop()
        self.update(_FRAMES[-1])
