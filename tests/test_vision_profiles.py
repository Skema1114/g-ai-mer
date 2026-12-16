"""Tests for game profile loading, HUD bar measurement, and calibration overlay."""

from __future__ import annotations

import numpy as np
import pytest

from gaimer.profiles import NormalizedROI, load_profile
from gaimer.vision import HudAnalyzer, MatchPhase, render_calibration_overlay


def _paint_roi(frame: np.ndarray, roi: NormalizedROI, fill_ratio: float, rgb: tuple[int, int, int]) -> None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = roi.to_pixels(w, h)
    filled_w = max(0, int(round((x2 - x1) * fill_ratio)))
    if filled_w > 0:
        frame[y1:y2, x1 : x1 + filled_w] = rgb


def test_load_builtin_profiles() -> None:
    mk11 = load_profile("mk11")
    sim = load_profile("sim_fighter")
    assert mk11.steam_app_id == "976310"
    assert mk11.p1_meter is not None
    assert sim.name == "sim_fighter"


def test_normalized_roi_rejects_invalid_bounds() -> None:
    with pytest.raises(ValueError, match="Invalid NormalizedROI"):
        NormalizedROI(0.5, 0.2, 0.3, 0.8)


def test_hud_analyzer_reads_partial_bars_and_phase() -> None:
    profile = load_profile("mk11")
    analyzer = HudAnalyzer(profile)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    # Gold/yellow MK11 health bar colors (RGB)
    _paint_roi(frame, profile.p1_health.roi, 0.75, (235, 195, 30))
    _paint_roi(frame, profile.p2_health.roi, 0.40, (235, 120, 25))
    state = analyzer.analyze(frame)

    assert state.p1_hp == pytest.approx(0.75, abs=0.03)
    assert state.p2_hp == pytest.approx(0.40, abs=0.03)
    assert state.match_phase == MatchPhase.FIGHTING

    # Now P2 drops to 0 HP -> ROUND_OVER
    frame_ko = np.zeros((720, 1280, 3), dtype=np.uint8)
    _paint_roi(frame_ko, profile.p1_health.roi, 0.75, (235, 195, 30))
    state_ko = analyzer.analyze(frame_ko)
    assert state_ko.p2_hp == pytest.approx(0.0, abs=0.01)
    assert state_ko.match_phase == MatchPhase.ROUND_OVER
    assert state_ko.is_ko


def test_render_calibration_overlay_returns_modified_rgb() -> None:
    profile = load_profile("sim_fighter")
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    overlay = render_calibration_overlay(frame, profile)
    assert overlay.shape == frame.shape
    assert overlay.dtype == np.uint8
    assert int(overlay.sum()) > 0
