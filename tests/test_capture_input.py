"""Unit tests for capture and input abstraction layers."""

from __future__ import annotations

import numpy as np
import pytest

from gaimer.capture import CaptureRegion, MockCapture, create_capture
from gaimer.config import CaptureConfig, InputConfig
from gaimer.input import (
    DryRunInputController,
    FightAction,
    create_input,
    resolve_action_sequence,
)


def test_capture_region_conversions() -> None:
    region = CaptureRegion(left=100, top=50, width=1280, height=720)
    assert region.as_mss_dict() == {"left": 100, "top": 50, "width": 1280, "height": 720}
    assert region.as_xyxy() == (100, 50, 1380, 770)


def test_mock_capture_returns_rgb_frame() -> None:
    img = np.full((90, 160, 3), 42, dtype=np.uint8)
    cap = MockCapture(img)
    grabbed = cap.grab()
    assert grabbed.shape == (90, 160, 3)
    assert grabbed.dtype == np.uint8
    assert int(grabbed[0, 0, 0]) == 42


def test_capture_factory_sim_backend() -> None:
    cap = create_capture(CaptureConfig(backend="sim", obs_width=120, obs_height=80))
    frame = cap.grab()
    assert frame.shape == (80, 120, 3)


def test_resolve_action_sequence_flips_directions() -> None:
    steps_right = resolve_action_sequence(FightAction.SPECIAL_PROJECTILE, facing="right")
    steps_left = resolve_action_sequence(FightAction.SPECIAL_PROJECTILE, facing="left")

    assert [s.buttons for s in steps_right] == [("left",), ("right", "fp")]
    assert [s.buttons for s in steps_left] == [("right",), ("left", "fp")]


def test_resolve_action_sequence_invalid_facing() -> None:
    with pytest.raises(ValueError, match="facing"):
        resolve_action_sequence(FightAction.WALK_FORWARD, facing="up")


def test_dry_run_input_records_actions_and_steps() -> None:
    ctrl = create_input(InputConfig(backend="dry_run", default_hold_ms=40))
    assert isinstance(ctrl, DryRunInputController)

    ctrl.execute(FightAction.IDLE)
    ctrl.execute(FightAction.UPPERCUT, facing="right")
    ctrl.execute(FightAction.SPECIAL_COMBO, facing="left")

    assert ctrl.actions == [
        FightAction.IDLE,
        FightAction.UPPERCUT,
        FightAction.SPECIAL_COMBO,
    ]
    assert [ev.buttons for ev in ctrl.history] == [
        ("down", "bp"),
        ("down",),
        ("left", "bp"),
    ]
    assert all(ev.duration_ms == 40 for ev in ctrl.history)


def test_dry_run_sustained_hold_avoids_flicker() -> None:
    ctrl = DryRunInputController()
    # Holding BLOCK_HIGH across two consecutive steps only triggers one press hold
    ctrl.execute(FightAction.BLOCK_HIGH)
    ctrl.execute(FightAction.BLOCK_HIGH)
    assert len(ctrl.history) == 1
    assert ctrl.history[0].kind == "hold"
    assert ctrl.history[0].buttons == ("block",)

    # Switching to WALK_FORWARD releases ("block",) then holds ("right",)
    ctrl.execute(FightAction.WALK_FORWARD, facing="right")
    assert [(ev.kind, ev.buttons) for ev in ctrl.history[1:]] == [
        ("release", ("block",)),
        ("hold", ("right",)),
    ]


def test_mk11_combo_strings_and_spear_combo_direction_flip() -> None:
    c112 = resolve_action_sequence(FightAction.COMBO_112, facing="right")
    assert [s.buttons for s in c112] == [("fp",), ("fp",), ("bp",)]
    assert c112[0].gap_ms > 0

    spear_left = resolve_action_sequence(FightAction.SPEAR_COMBO, facing="left")
    assert spear_left[0].buttons == ("right",)
    assert spear_left[1].buttons == ("left", "fp")
    assert spear_left[1].gap_ms >= 100

    sem_alma = resolve_action_sequence(FightAction.LOW_MIXUP, facing="right")
    assert [s.buttons for s in sem_alma] == [("right", "bk"), ("bp",), ("fk",)]

    assombrado = resolve_action_sequence(FightAction.COMBO_B14, facing="right")
    assert [s.buttons for s in assombrado] == [("left", "fp"), ("bk",), ("fp",)]

    spear_amp = resolve_action_sequence(FightAction.SPEAR_AMP_COMBO, facing="right")
    assert spear_amp[2].buttons == ("interact",)
