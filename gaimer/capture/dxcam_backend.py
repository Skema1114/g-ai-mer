"""Windows high-FPS DXGI Desktop Duplication capture via dxcam."""

from __future__ import annotations

import sys
import time

import numpy as np

from gaimer.capture.base import CaptureRegion, ScreenCapture


def find_window_region(window_title: str) -> CaptureRegion | None:
    """Resolve client bounding box of a window matching `window_title` on Windows."""
    try:
        import pygetwindow as gw  # type: ignore[import-untyped]
    except ImportError:
        return None

    matches = [w for w in gw.getWindowsWithTitle(window_title) if w.width > 0 and w.height > 0]
    if not matches:
        return None
    win = matches[0]
    return CaptureRegion(left=int(win.left), top=int(win.top), width=int(win.width), height=int(win.height))


class DXCamCapture(ScreenCapture):
    """Low-overhead DXGI screen capture optimized for Windows 11 + RTX GPUs."""

    def __init__(
        self,
        window_title: str | None = None,
        region: CaptureRegion | None = None,
        output_idx: int = 0,
    ) -> None:
        if sys.platform != "win32":
            raise RuntimeError("DXCamCapture is only supported on Windows.")

        import dxcam  # type: ignore[import-untyped]

        self._region = region or (find_window_region(window_title) if window_title else None)
        self._camera = dxcam.create(output_idx=output_idx, output_color="RGB")
        self._last_frame: np.ndarray | None = None

    def grab(self) -> np.ndarray:
        xyxy = self._region.as_xyxy() if self._region is not None else None
        # dxcam.grab returns None if screen hasn't refreshed since last poll; retry briefly or return last
        for _ in range(5):
            frame = self._camera.grab(region=xyxy)
            if frame is not None:
                self._last_frame = frame
                return frame
            time.sleep(0.002)
        if self._last_frame is not None:
            return self._last_frame
        raise RuntimeError("DXCamCapture failed to acquire an initial frame.")

    def close(self) -> None:
        if hasattr(self._camera, "release"):
            self._camera.release()
