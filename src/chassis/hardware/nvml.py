"""Canonical NVML session context manager for lazy, leak-free pynvml lifecycle."""

from __future__ import annotations

import contextlib
from typing import Any


class NvmlSession:
    """Context manager wrapping `nvmlInit()` / `nvmlShutdown()` for real or injected fake NVML."""

    def __init__(self, nvml_backend: Any | None = None) -> None:
        self._injected = nvml_backend
        self.nvml: Any | None = None
        self._initialized = False

    def __enter__(self) -> Any | None:
        if self._injected is not None:
            self.nvml = self._injected
            self.nvml.nvmlInit()
            self._initialized = True
            return self.nvml
        try:
            import pynvml  # type: ignore[import-untyped]
        except Exception:
            return None
        pynvml.nvmlInit()
        self.nvml = pynvml
        self._initialized = True
        return self.nvml

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        if self._initialized and self.nvml is not None:
            with contextlib.suppress(Exception):
                self.nvml.nvmlShutdown()
        self._initialized = False
