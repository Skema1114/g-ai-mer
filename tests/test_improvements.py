"""Tests for audit improvements: clamping, SafetyGuard, telemetry fusion, live recorder, and masks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from gaimer.capture import CaptureRegion, MockCapture
from gaimer.capture.dxcam_backend import clamp_region, regions_overlap
from gaimer.config import load_config
from gaimer.env.fighting_env import TELEMETRY_DIM, FightingGameEnv
from gaimer.input import FightAction
from gaimer.profiles import load_profile
from gaimer.safety import SafetyGuard, SafetyViolationError
from gaimer.sim import FighterSim
from gaimer.training import (
    DemoDataset,
    FighterActorCritic,
    buttons_to_action,
    load_checkpoint,
    record_live_session,
    save_checkpoint,
)
from gaimer.vision import save_calibration_masks


def test_clamp_region_keeps_window_inside_screen_bounds() -> None:
    raw = CaptureRegion(left=-8, top=-8, width=1936, height=1096)
    clamped = clamp_region(raw, screen_width=1920, screen_height=1080)
    assert clamped == CaptureRegion(left=0, top=0, width=1920, height=1080)


def test_regions_overlap_rejects_offscreen_monitor() -> None:
    offscreen = CaptureRegion(left=-1080, top=-867, width=1080, height=2560)
    assert not regions_overlap(offscreen, screen_width=1920, screen_height=1080)
    assert regions_overlap(CaptureRegion(left=-8, top=0, width=1936, height=1080), 1920, 1080)


def test_safety_guard_detects_forbidden_process() -> None:
    clean_guard = SafetyGuard(process_lister=lambda: ["explorer.exe", "mk11.exe", "ollama.exe"])
    assert clean_guard.find_conflicts() == []
    clean_guard.assert_safe()

    blocked_guard = SafetyGuard(process_lister=lambda: ["explorer.exe", "vgtray.exe", "cs2.exe"])
    assert blocked_guard.find_conflicts() == ["cs2.exe", "vgtray.exe"]
    with pytest.raises(SafetyViolationError, match="vgtray.exe"):
        blocked_guard.assert_safe()


def test_actor_critic_telemetry_fusion_and_checkpoint(tmp_path: Path) -> None:
    model = FighterActorCritic(in_channels=4, num_actions=len(FightAction), telemetry_dim=TELEMETRY_DIM)
    obs = np.zeros((4, 90, 160), dtype=np.uint8)
    tel = np.array([0.8, 0.4, 0.5, 0.1, 0.2, 1.0], dtype=np.float32)

    action, log_p, val = model.act(obs, device=torch.device("cpu"), telemetry=tel)
    assert 0 <= action < len(FightAction)
    assert isinstance(log_p, float) and isinstance(val, float)

    ckpt_path = save_checkpoint(tmp_path / "fused.pt", model, metadata={"stage": "test"})
    loaded, meta = load_checkpoint(ckpt_path, device="cpu")
    assert loaded.telemetry_dim == TELEMETRY_DIM
    assert meta["stage"] == "test"

    sampled = {
        loaded.act(obs, device=torch.device("cpu"), telemetry=tel, exploration_eps=1.0)[0]
        for _ in range(25)
    }
    assert len(sampled) > 1


def test_buttons_to_action_and_live_recorder(tmp_path: Path) -> None:
    assert buttons_to_action({"right", "fp"}, facing="right") == FightAction.SPECIAL_PROJECTILE
    assert buttons_to_action({"left", "fp"}, facing="left") == FightAction.SPECIAL_PROJECTILE
    assert buttons_to_action({"down", "bp"}, facing="right") == FightAction.UPPERCUT
    assert buttons_to_action({"block", "down"}, facing="right") == FightAction.BLOCK_LOW

    cfg = load_config("configs/sim_dev.yaml")
    cfg.training.recordings_dir = str(tmp_path / "rec")
    cfg.capture.target_fps = 1000
    cfg.input.action_repeat_frames = 1

    sim = FighterSim(seed=3)
    cap = MockCapture(provider=sim.render_rgb)
    files = record_live_session(
        cfg=cfg,
        capture=cap,
        max_steps=6,
        profile=sim.profile,
        button_poller=lambda: {"right", "bp"},
        log_dir=tmp_path / "logs",
    )
    assert len(files) == 1
    assert (tmp_path / "logs" / "human_session_latest.jsonl").exists()
    assert (tmp_path / "logs" / "human_study.json").exists()
    ds = DemoDataset(tmp_path / "rec")
    assert len(ds) == 6
    obs_t, tel_t, act_t = ds[0]
    assert obs_t.shape == (4, 90, 160)
    assert tel_t.shape == (TELEMETRY_DIM,)
    assert int(act_t.item()) == int(FightAction.SPECIAL_COMBO)


def test_fighting_env_wait_for_ready_polls_until_fighting() -> None:
    cfg = load_config("configs/sim_dev.yaml")
    sim = FighterSim(seed=5)
    blank = np.zeros((360, 640, 3), dtype=np.uint8)
    fight_frame = sim.render_rgb()
    frames = iter([blank, blank, fight_frame])
    nav_calls = 0

    def _on_non_fighting(_frame: np.ndarray, _hud) -> None:
        nonlocal nav_calls
        nav_calls += 1

    env = FightingGameEnv(
        cfg=cfg,
        capture=MockCapture(provider=lambda: next(frames, fight_frame)),
        profile=load_profile("sim_fighter"),
        wait_for_ready_timeout_sec=3.0,
        on_reset_non_fighting=_on_non_fighting,
    )
    _, info = env.reset()
    assert nav_calls == 2
    assert info["hud"].p1_hp > 0.9
    assert info["telemetry"].shape == (TELEMETRY_DIM,)


def test_save_calibration_masks_exports_pngs(tmp_path: Path) -> None:
    sim = FighterSim(seed=1)
    saved = save_calibration_masks(sim.render_rgb(), sim.profile, tmp_path / "masks")
    assert len(saved) == 4
    assert all(p.exists() for p in saved)
