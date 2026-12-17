"""Cross-platform screen capture backend using mss."""

from __future__ import annotations

import numpy as np

from gaimer.capture.base import CaptureRegion, ScreenCapture


class MSSCapture(ScreenCapture):
    """Fast cross-platform capture via mss (X11/Wayland-compat/Windows)."""

    def __init__(self, monitor_index: int = 1, region: CaptureRegion | None = None) -> None:
        import mss  # lazy import so tests without display can still load module

        factory = getattr(mss, "MSS", mss.mss)
        self._sct = factory()
        self._monitor_index = monitor_index
        self._region = region

    def grab(self) -> np.ndarray:
        target = (
            self._region.as_mss_dict()
            if self._region is not None
            else self._sct.monitors[self._monitor_index]
        )
        raw = self._sct.grab(target)
        # mss returns BGRA; slice and reverse channels to RGB uint8
        bgra = np.asarray(raw, dtype=np.uint8)
        return bgra[:, :, :3][:, :, ::-1].copy()

    def close(self) -> None:
        self._sct.close()
