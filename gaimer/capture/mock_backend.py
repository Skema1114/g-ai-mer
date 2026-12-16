"""Mock and callable-backed capture providers for deterministic testing and sim."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from gaimer.capture.base import ScreenCapture


class MockCapture(ScreenCapture):
    """Capture backend backed by a static image, sequence, or callable renderer."""

    def __init__(
        self,
        provider: Callable[[], np.ndarray] | np.ndarray | None = None,
        width: int = 320,
        height: int = 180,
    ) -> None:
        if provider is None:
            self._provider: Callable[[], np.ndarray] = lambda: np.zeros(
                (height, width, 3), dtype=np.uint8
            )
        elif isinstance(provider, np.ndarray):
            frame = provider.copy()
            self._provider = lambda: frame.copy()
        else:
            self._provider = provider

    def grab(self) -> np.ndarray:
        frame = self._provider()
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Expected RGB frame (H, W, 3), got shape {frame.shape}")
        return frame
