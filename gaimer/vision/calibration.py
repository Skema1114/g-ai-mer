"""Visual ROI calibration overlay helper for tuning game profiles."""

from __future__ import annotations

import cv2
import numpy as np

from gaimer.profiles.schema import GameProfile, NormalizedROI
from gaimer.vision.hud import HudAnalyzer


def _draw_roi(
    canvas_bgr: np.ndarray,
    roi: NormalizedROI,
    label: str,
    color_bgr: tuple[int, int, int],
) -> None:
    h, w = canvas_bgr.shape[:2]
    x1, y1, x2, y2 = roi.to_pixels(w, h)
    cv2.rectangle(canvas_bgr, (x1, y1), (x2, y2), color_bgr, 2)
    cv2.putText(
        canvas_bgr,
        label,
        (x1, max(16, y1 - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color_bgr,
        2,
        cv2.LINE_AA,
    )


def render_calibration_overlay(rgb_frame: np.ndarray, profile: GameProfile) -> np.ndarray:
    """Draw profile ROI bounding boxes and live measured bar values onto an RGB copy."""
    state = HudAnalyzer(profile).analyze(rgb_frame)
    canvas = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)

    _draw_roi(canvas, profile.p1_health.roi, f"P1 HP: {state.p1_hp:.2f}", (60, 230, 60))
    _draw_roi(canvas, profile.p2_health.roi, f"P2 HP: {state.p2_hp:.2f}", (60, 230, 60))
    if profile.p1_meter:
        _draw_roi(canvas, profile.p1_meter.roi, f"P1 MTR: {state.p1_meter:.2f}", (235, 180, 40))
    if profile.p2_meter:
        _draw_roi(canvas, profile.p2_meter.roi, f"P2 MTR: {state.p2_meter:.2f}", (235, 180, 40))
    if profile.timer_roi:
        _draw_roi(canvas, profile.timer_roi, "TIMER", (255, 255, 255))
    if profile.center_banner_roi:
        _draw_roi(canvas, profile.center_banner_roi, f"PHASE: {state.match_phase.value}", (0, 200, 255))

    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
