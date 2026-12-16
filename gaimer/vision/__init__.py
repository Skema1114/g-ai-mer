"""HUD vision analysis and ROI calibration utilities."""

from gaimer.vision.calibration import render_calibration_overlay, save_calibration_masks
from gaimer.vision.hud import (
    HudAnalyzer,
    HudState,
    MatchPhase,
    compute_bar_mask,
    measure_bar_ratio,
)

__all__ = [
    "HudAnalyzer",
    "HudState",
    "MatchPhase",
    "compute_bar_mask",
    "measure_bar_ratio",
    "render_calibration_overlay",
    "save_calibration_masks",
]