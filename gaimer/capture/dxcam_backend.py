"""Windows high-FPS DXGI Desktop Duplication capture via dxcam."""

from __future__ import annotations

import logging
import sys
import time

import numpy as np

from gaimer.capture.base import CaptureRegion, ScreenCapture

logger = logging.getLogger(__name__)


def clamp_region(region: CaptureRegion, screen_width: int, screen_height: int) -> CaptureRegion:
    """Clamp a CaptureRegion strictly within [0, screen_width] x [0, screen_height]."""
    left = max(0, min(screen_width - 1, region.left))
    top = max(0, min(screen_height - 1, region.top))
    right = max(left + 1, min(screen_width, region.left + region.width))
    bottom = max(top + 1, min(screen_height, region.top + region.height))
    return CaptureRegion(left=left, top=top, width=right - left, height=bottom - top)


def regions_overlap(region: CaptureRegion, screen_width: int, screen_height: int) -> bool:
    """Return True if `region` intersects the monitor bounds [0, screen_width) x [0, screen_height)."""
    return (
        region.left < screen_width
        and region.left + region.width > 0
        and region.top < screen_height
        and region.top + region.height > 0
    )


def find_window_region(window_title: str) -> CaptureRegion | None:
    """Resolve client bounding box of a visible window matching `window_title` on Windows."""
    try:
        import pygetwindow as gw  # type: ignore[import-untyped]
    except ImportError:
        return None

    matches = [
        w
        for w in gw.getWindowsWithTitle(window_title)
        if not getattr(w, "isMinimized", False) and w.width >= 100 and w.height >= 100
    ]
    if not matches:
        return None
    win = matches[0]
    return CaptureRegion(
        left=int(win.left),
        top=int(win.top),
        width=int(win.width),
        height=int(win.height),
    )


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

        self._camera = dxcam.create(output_idx=output_idx, output_color="RGB")
        raw_region = region or (find_window_region(window_title) if window_title else None)
        if raw_region is not None:
            screen_w = int(getattr(self._camera, "width", raw_region.left + raw_region.width))
            screen_h = int(getattr(self._camera, "height", raw_region.top + raw_region.height))
            if regions_overlap(raw_region, screen_w, screen_h):
                self._region: CaptureRegion | None = clamp_region(raw_region, screen_w, screen_h)
            else:
                logger.warning(
                    "Window region %s is outside DXCam output %d (%dx%d); capturing full monitor.",
                    raw_region,
                    output_idx,
                    screen_w,
                    screen_h,
                )
                self._region = None
        else:
            self._region = None
        self._last_frame: np.ndarray | None = None

    def grab(self) -> np.ndarray:
        xyxy = self._region.as_xyxy() if self._region is not None else None
        # After first frame, do at most 1 quick re-poll so the live fight loop never stalls waiting
        attempts = 2 if self._last_frame is not None else 100
        for _ in range(attempts):
            frame = self._camera.grab(region=xyxy)
            if frame is not None:
                self._last_frame = frame
                return frame
            if self._last_frame is not None:
                return self._last_frame
            time.sleep(0.005)
        if self._last_frame is not None:
            return self._last_frame
        raise RuntimeError("DXCamCapture failed to acquire an initial frame.")

    def close(self) -> None:
        if hasattr(self._camera, "release"):
            self._camera.release()
