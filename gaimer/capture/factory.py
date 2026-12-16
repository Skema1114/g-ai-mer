"""Factory for selecting the appropriate screen capture backend."""

from __future__ import annotations

import sys

from gaimer.capture.base import CaptureRegion, ScreenCapture
from gaimer.capture.mock_backend import MockCapture
from gaimer.config import CaptureConfig


def create_capture(cfg: CaptureConfig, region: CaptureRegion | None = None) -> ScreenCapture:
    """Create a ScreenCapture instance from CaptureConfig."""
    backend = cfg.backend.lower()

    if backend in {"mock", "sim"}:
        return MockCapture(width=cfg.obs_width, height=cfg.obs_height)

    output_idx = max(0, cfg.monitor_index - 1)

    if backend == "auto":
        if sys.platform == "win32":
            try:
                from gaimer.capture.dxcam_backend import DXCamCapture

                return DXCamCapture(
                    window_title=cfg.window_title,
                    region=region,
                    output_idx=output_idx,
                )
            except (ImportError, RuntimeError, OSError):
                backend = "mss"
        else:
            backend = "mss"

    if backend == "dxcam":
        from gaimer.capture.dxcam_backend import DXCamCapture

        return DXCamCapture(
            window_title=cfg.window_title,
            region=region,
            output_idx=output_idx,
        )

    if backend == "mss":
        from gaimer.capture.mss_backend import MSSCapture

        return MSSCapture(monitor_index=cfg.monitor_index, region=region)

    raise ValueError(f"Unknown capture backend: {cfg.backend!r}")
