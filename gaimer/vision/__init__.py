"""HUD vision analysis and ROI calibration utilities."""

from gaimer.vision.calibration import render_calibration_overlay, save_calibration_masks
from gaimer.vision.hud import (
    FighterTracker,
    FighterTrackState,
    HudAnalyzer,
    HudState,
    MatchPhase,
    compute_bar_mask,
    detect_p1_facing_by_color,
    estimate_fighter_positions,
    measure_bar_ratio,
)

__all__ = [
    "FighterTrackState",
    "FighterTracker",
    "HudAnalyzer",
    "HudState",
    "MatchPhase",
    "compute_bar_mask",
    "detect_p1_facing_by_color",
    "estimate_fighter_positions",
    "measure_bar_ratio",
    "render_calibration_overlay",
    "save_calibration_masks",
]