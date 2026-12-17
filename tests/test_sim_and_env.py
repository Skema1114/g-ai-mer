"""Integration tests for FighterSim, FrameStacker, RewardCalculator, and FightingGameEnv."""

from __future__ import annotations

import numpy as np
import pytest

from gaimer.config import load_config
from gaimer.env import FightingGameEnv, FrameStacker, RewardCalculator
from gaimer.input import DryRunInputController, FightAction
from gaimer.sim import FighterSim
from gaimer.vision import HudAnalyzer, HudState, MatchPhase


def test_sim_renders_hud_accurately_to_vision_pipeline() -> None:
    sim = FighterSim(difficulty="easy", seed=7)
    analyzer = HudAnalyzer(sim.profile)

    frame = sim.reset(seed=7)
    hud = analyzer.analyze(frame)
    assert hud.p1_hp == pytest.approx(1.0, abs=0.02)
    assert hud.p2_hp == pytest.approx(1.0, abs=0.02)
    assert hud.match_phase == MatchPhase.FIGHTING


def test_fighting_env_runs_sim_episode_and_updates_rewards() -> None:
    cfg = load_config("configs/sim_dev.yaml")
    sim = FighterSim(difficulty="easy", max_steps=60, seed=42)
    ctrl = DryRunInputController()
    env = FightingGameEnv(cfg=cfg, controller=ctrl, sim=sim)

    obs, info = env.reset(seed=42)
    assert obs.shape == (4, 90, 160)
    assert obs.dtype == np.uint8
    assert info["facing"] == "right"

    total_reward = 0.0
    for step_idx in range(30):
        # Alternate walking forward and punching
        action = FightAction.WALK_FORWARD if step_idx % 2 == 0 else FightAction.UPPERCUT
        next_obs, reward, terminated, truncated, step_info = env.step(action)
        total_reward += reward
        assert next_obs.shape == obs.shape
        assert "hud" in step_info
        if terminated or truncated:
            break

    assert len(ctrl.actions) > 0
    assert total_reward != 0.0
    env.close()


def test_frame_stacker_maintains_temporal_shape() -> None:
    stacker = FrameStacker(width=80, height=45, num_frames=4)
    f1 = np.zeros((100, 200, 3), dtype=np.uint8)
    f2 = np.full((100, 200, 3), 200, dtype=np.uint8)

    obs1 = stacker.reset(f1)
    assert obs1.shape == (4, 45, 80)
    assert int(obs1.max()) == 0

    obs2 = stacker.push(f2)
    assert int(obs2[-1].mean()) == pytest.approx(200, abs=2)
    assert int(obs2[0].mean()) == 0


def test_reward_calculator_respects_stance_multipliers() -> None:
    cfg = load_config("configs/sim_dev.yaml")
    calc = RewardCalculator(cfg.reward)
    prev = HudState(1.0, 1.0, 0.0, 0.0, MatchPhase.FIGHTING, 0.0)
    curr = HudState(1.0, 0.8, 0.0, 0.0, MatchPhase.FIGHTING, 0.1)

    calc.set_stance("balanced")
    r_bal = calc.compute(prev, curr, FightAction.BACK_PUNCH)

    calc.set_stance("aggressive")
    r_agg = calc.compute(prev, curr, FightAction.BACK_PUNCH)
    assert r_agg > r_bal


def test_reward_calculator_rewards_attack_attempt_and_penalizes_stall() -> None:
    cfg = load_config("configs/mk11_windows.yaml")
    calc = RewardCalculator(cfg.reward)
    assert calc.stance == "aggressive"

    same_hp = HudState(1.0, 1.0, 0.0, 0.0, MatchPhase.FIGHTING, 0.0)
    r_atk = calc.compute(same_hp, same_hp, FightAction.SPECIAL_PROJECTILE)
    assert r_atk > 0.0

    r_stall = 0.0
    for _ in range(8):
        r_stall = calc.compute(same_hp, same_hp, FightAction.WALK_FORWARD)
    assert r_stall < -cfg.reward.time_step_penalty


def test_reward_calculator_penalizes_repeat_spam_and_bonuses_combo_hits() -> None:
    cfg = load_config("configs/mk11_windows.yaml")
    calc = RewardCalculator(cfg.reward)
    h1 = HudState(1.0, 1.0, 0.5, 0.0, MatchPhase.FIGHTING, 0.0)
    h2 = HudState(1.0, 0.85, 0.5, 0.0, MatchPhase.FIGHTING, 0.2)

    r_hit = calc.compute(h1, h2, FightAction.COMBO_212)
    assert r_hit > (0.15 * cfg.reward.damage_dealt_weight)

    # Repeating the exact same attack without hitting triggers repeat_spam_penalty on 3rd+ try
    calc.reset()
    r1 = calc.compute(h1, h1, FightAction.SPECIAL_COMBO)
    r2 = calc.compute(h1, h1, FightAction.SPECIAL_COMBO)
    r3 = calc.compute(h1, h1, FightAction.SPECIAL_COMBO)
    assert r3 < r2 <= r1


def test_reward_calculator_ignores_fake_damage_when_hud_vanishes_on_menu() -> None:
    cfg = load_config("configs/mk11_windows.yaml")
    calc = RewardCalculator(cfg.reward)
    losing_fight = HudState(0.01, 0.72, 0.0, 0.0, MatchPhase.ROUND_OVER, 0.0)
    menu_fade = HudState(0.0, 0.0, 0.0, 0.0, MatchPhase.MENU, 0.2)

    r_menu = calc.compute(losing_fight, menu_fade, FightAction.JUMPKICK_COMBO)
    assert r_menu < 1.0
