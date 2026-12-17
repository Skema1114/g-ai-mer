"""Tests for game profile loading, HUD bar measurement, and calibration overlay."""

from __future__ import annotations

import numpy as np
import pytest

from gaimer.profiles import NormalizedROI, load_profile
from gaimer.vision import (
    HudAnalyzer,
    MatchPhase,
    detect_p1_facing_by_color,
    estimate_fighter_positions,
    render_calibration_overlay,
)


def _paint_roi(frame: np.ndarray, roi: NormalizedROI, fill_ratio: float, rgb: tuple[int, int, int]) -> None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = roi.to_pixels(w, h)
    filled_w = max(0, round((x2 - x1) * fill_ratio))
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


def test_detect_p1_facing_by_color_identifies_left_and_right() -> None:
    frame_left = np.zeros((360, 640, 3), dtype=np.uint8)
    frame_left[160:260, 120:200] = (230, 195, 25)
    assert detect_p1_facing_by_color(frame_left, "left") == "right"

    frame_right = np.zeros((360, 640, 3), dtype=np.uint8)
    frame_right[160:260, 440:520] = (230, 195, 25)
    assert detect_p1_facing_by_color(frame_right, "right") == "left"

    frame_far = np.zeros((360, 640, 3), dtype=np.uint8)
    frame_far[160:260, 120:180] = (230, 195, 25)
    frame_far[160:260, 480:540] = (40, 120, 230)
    facing, dist = estimate_fighter_positions(frame_far, "left")
    assert facing == "right"
    assert dist > 0.30


def test_hud_analyzer_debounces_transient_ko_flicker() -> None:
    profile = load_profile("mk11")
    analyzer = HudAnalyzer(profile, ko_confirm_frames=3)

    fight_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    _paint_roi(fight_frame, profile.p1_health.roi, 0.90, (235, 195, 30))
    _paint_roi(fight_frame, profile.p2_health.roi, 0.70, (235, 195, 30))

    ko_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    _paint_roi(ko_frame, profile.p1_health.roi, 0.90, (235, 195, 30))

    assert analyzer.analyze(fight_frame).match_phase == MatchPhase.FIGHTING
    # Transient 1-2 frame flicker should stay UNKNOWN and NOT mark is_ko
    f1 = analyzer.analyze(ko_frame)
    assert f1.match_phase == MatchPhase.UNKNOWN
    assert not f1.is_ko
    f2 = analyzer.analyze(ko_frame)
    assert f2.match_phase == MatchPhase.UNKNOWN
    assert not f2.is_ko
    # 3rd consecutive frame confirms ROUND_OVER
    f3 = analyzer.analyze(ko_frame)
    assert f3.match_phase == MatchPhase.ROUND_OVER
    assert f3.is_ko

    # Practice Mode 1.6% dummy sliver should remain FIGHTING under ko_hp_threshold=0.008
    practice_analyzer = HudAnalyzer(profile, ko_confirm_frames=5, ko_hp_threshold=0.008)
    practice_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    _paint_roi(practice_frame, profile.p1_health.roi, 0.50, (235, 195, 30))
    _paint_roi(practice_frame, profile.p2_health.roi, 0.016, (235, 195, 30))
    p_state = practice_analyzer.analyze(practice_frame)
    assert p_state.match_phase == MatchPhase.FIGHTING
    assert not p_state.is_ko
