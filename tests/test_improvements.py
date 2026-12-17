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


def test_hud_analyzer_holds_transient_hp_occlusion_and_reads_def_meter() -> None:
    from gaimer.vision import HudAnalyzer, MatchPhase

    mk11 = load_profile("mk11")
    assert mk11.p1_def_meter is not None
    assert mk11.p2_def_meter is not None

    analyzer = HudAnalyzer(mk11, ko_confirm_frames=5, ko_hp_threshold=0.008)
    h, w = 360, 640

    def _paint(p1_ratio: float, p2_ratio: float, def_ratio: float = 0.5) -> np.ndarray:
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        for spec, ratio in (
            (mk11.p1_health, p1_ratio),
            (mk11.p2_health, p2_ratio),
            (mk11.p1_def_meter, def_ratio),
        ):
            assert spec is not None
            x1, y1, x2, y2 = spec.roi.to_pixels(w, h)
            fw = max(0, round((x2 - x1) * ratio))
            if fw > 0:
                frame[y1:y2, x1 : x1 + fw] = (235, 195, 30)
        return frame

    s0 = analyzer.analyze(_paint(0.90, 0.85, 0.65))
    assert s0.match_phase == MatchPhase.FIGHTING
    assert s0.p1_def_meter > 0.55

    # Single-frame >25% occlusion (e.g. 0.85 -> 0.12) should be held at 0.85
    s1 = analyzer.analyze(_paint(0.90, 0.12, 0.65))
    assert s1.match_phase == MatchPhase.FIGHTING
    assert s1.p2_hp == pytest.approx(0.85, abs=0.05)

    # Recovery frame back to 0.82 should stay smooth with zero false heal/damage
    s2 = analyzer.analyze(_paint(0.90, 0.82, 0.65))
    assert s2.p2_hp == pytest.approx(0.82, abs=0.05)


def test_fighter_tracker_hysteresis_and_jump_crop() -> None:
    from gaimer.vision import FighterTracker

    tracker = FighterTracker(initial_facing="right", facing_confirm_frames=2)
    f1 = np.zeros((360, 640, 3), dtype=np.uint8)
    # P1 jumping high (y=90..150, i.e. 0.25..0.41) on left, P2 blue on right
    f1[90:150, 90:150] = (230, 195, 25)
    f1[160:260, 440:510] = (40, 130, 235)
    st1 = tracker.update(f1)
    assert st1.facing == "right"
    assert st1.dist > 0.35

    # 1-frame side flip noise should NOT flip facing because confirm_frames=2
    f_noise = np.zeros((360, 640, 3), dtype=np.uint8)
    f_noise[150:250, 460:530] = (230, 195, 25)
    f_noise[150:250, 100:160] = (40, 130, 235)
    st_noise = tracker.update(f_noise)
    assert st_noise.facing == "right"

    # 2nd consecutive frame confirms genuine side switch
    st_flip = tracker.update(f_noise)
    assert st_flip.facing == "left"


def test_legacy_checkpoint_upgrades_to_gru_and_14dim(tmp_path: Path) -> None:
    legacy = FighterActorCritic(
        in_channels=4, num_actions=len(FightAction), telemetry_dim=6, use_gru=False
    )
    obs = np.zeros((4, 90, 160), dtype=np.uint8)
    tel6 = np.array([0.9, 0.7, 0.5, 0.2, 0.1, 1.0], dtype=np.float32)
    with torch.no_grad():
        legacy_logits, _ = legacy.forward(
            torch.from_numpy(obs).unsqueeze(0), torch.from_numpy(tel6).unsqueeze(0)
        )

    ckpt_path = save_checkpoint(tmp_path / "legacy.pt", legacy, metadata={"rollout_reward": 40.08})
    upgraded, meta = load_checkpoint(ckpt_path, device="cpu")
    assert upgraded.use_gru is True
    assert upgraded.telemetry_dim == TELEMETRY_DIM
    assert meta["rollout_reward"] == pytest.approx(40.08)

    tel14 = np.zeros(TELEMETRY_DIM, dtype=np.float32)
    tel14[:6] = tel6
    tel14[8] = 0.25  # est_dist
    with torch.no_grad():
        up_logits, _ = upgraded.forward(
            torch.from_numpy(obs).unsqueeze(0), torch.from_numpy(tel14).unsqueeze(0)
        )
    # Upgraded policy stays close to legacy policy at step 0 before online PPO adapts GRU/new sensors
    assert torch.allclose(legacy_logits, up_logits, atol=0.35)


def test_async_input_cancel_and_reward_punish_window() -> None:
    import time

    from gaimer.env.reward import RewardCalculator
    from gaimer.input import DryRunInputController
    from gaimer.vision import HudState, MatchPhase

    ctrl = DryRunInputController(sleep=True)
    ctrl.execute_async(FightAction.SPEAR_AMP_COMBO, facing="right")
    time.sleep(0.015)
    # Interrupting with BLOCK_HIGH must cancel pending macro steps immediately
    t0 = time.monotonic()
    ctrl.execute_async(FightAction.BLOCK_HIGH, facing="right")
    elapsed = time.monotonic() - t0
    assert elapsed < 0.08
    ctrl.close()

    cfg = load_config("configs/mk11_windows.yaml")
    calc = RewardCalculator(cfg.reward)
    h1 = HudState(1.0, 1.0, 0.5, 0.0, MatchPhase.FIGHTING, 0.0)
    h_chip = HudState(0.99, 1.0, 0.5, 0.0, MatchPhase.FIGHTING, 0.1)
    h_punish = HudState(0.99, 0.85, 0.5, 0.0, MatchPhase.FIGHTING, 0.2)
    calc.compute(h1, h_chip, FightAction.BLOCK_HIGH)
    r_punish = calc.compute(h_chip, h_punish, FightAction.COMBO_112)
    calc.reset()
    r_plain = calc.compute(h_chip, h_punish, FightAction.COMBO_112)
    assert r_punish > r_plain
