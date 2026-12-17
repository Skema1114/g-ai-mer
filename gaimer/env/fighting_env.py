"""Unified Gymnasium-compatible fighting-game RL environment."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, ClassVar

import numpy as np

from gaimer.capture.base import ScreenCapture
from gaimer.config import GaimerConfig
from gaimer.env.frame_stack import FrameStacker
from gaimer.env.reward import RewardCalculator
from gaimer.input.actions import FightAction
from gaimer.input.base import InputController
from gaimer.profiles import GameProfile, load_profile
from gaimer.sim.fighter_sim import FighterSim
from gaimer.vision.hud import HudAnalyzer, HudState, MatchPhase

try:
    import gymnasium as gym
    from gymnasium import spaces

    _HAS_GYM = True
except ImportError:
    gym = None  # type: ignore[assignment]
    spaces = None  # type: ignore[assignment]
    _HAS_GYM = False

_BaseEnv = gym.Env if _HAS_GYM else object
TELEMETRY_DIM = 6


def build_telemetry_vector(
    hud: HudState,
    last_action: int = 0,
    facing: str = "right",
) -> np.ndarray:
    """Pack normalized HUD state + context into a 6-float vector for the policy network."""
    max_act = max(1, len(FightAction) - 1)
    return np.array(
        [
            hud.p1_hp,
            hud.p2_hp,
            hud.p1_meter,
            hud.p2_meter,
            float(last_action) / float(max_act),
            1.0 if facing == "right" else 0.0,
        ],
        dtype=np.float32,
    )


class FightingGameEnv(_BaseEnv):  # type: ignore[misc]
    """RL environment connecting ScreenCapture + HudAnalyzer + InputController (or FighterSim)."""

    metadata: ClassVar[dict[str, list[str]]] = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        cfg: GaimerConfig,
        capture: ScreenCapture | None = None,
        controller: InputController | None = None,
        profile: GameProfile | None = None,
        sim: FighterSim | None = None,
        wait_for_ready_timeout_sec: float = 0.0,
        on_reset_non_fighting: Callable[[np.ndarray, HudState], None] | None = None,
    ) -> None:
        if _HAS_GYM:
            super().__init__()
        self.cfg = cfg
        self.sim = sim
        self.profile = profile or (sim.profile if sim else load_profile(cfg.profile))
        self.capture = capture
        self.controller = controller
        self.hud = HudAnalyzer(
            self.profile,
            min_fight_hp_sum=0.018 if sim is None else 0.04,
            ko_confirm_frames=5 if sim is None else 1,
            ko_hp_threshold=0.008 if sim is None else 0.02,
        )
        self.stacker = FrameStacker(
            width=cfg.capture.obs_width,
            height=cfg.capture.obs_height,
            num_frames=cfg.capture.frame_stack,
        )
        self.reward_calc = RewardCalculator(cfg.reward)
        self.wait_for_ready_timeout_sec = wait_for_ready_timeout_sec
        self.on_reset_non_fighting = on_reset_non_fighting
        self.num_actions = len(FightAction)
        self.obs_shape = (
            cfg.capture.frame_stack,
            cfg.capture.obs_height,
            cfg.capture.obs_width,
        )

        if _HAS_GYM:
            self.action_space = spaces.Discrete(self.num_actions)
            self.observation_space = spaces.Box(
                low=0, high=255, shape=self.obs_shape, dtype=np.uint8
            )

        self._prev_hud: HudState | None = None
        self._last_stable_fight_hud: HudState | None = None
        self._last_rgb: np.ndarray | None = None
        self._last_action: int = int(FightAction.IDLE)
        self._facing: str = cfg.input.default_facing

    def set_facing(self, facing: str) -> None:
        """Update active facing direction ('right' or 'left') for directional macros."""
        if facing in {"right", "left"}:
            self._facing = facing

    def _grab_frame(self) -> np.ndarray:
        if self.sim is not None:
            return self.sim.render_rgb()
        if self.capture is None:
            raise RuntimeError("FightingGameEnv requires either `sim` or `capture`.")
        return self.capture.grab()

    def _wait_until_round_ready(self, initial_rgb: np.ndarray) -> tuple[np.ndarray, HudState]:
        rgb = initial_rgb
        hud = self.hud.analyze(rgb)
        if self.wait_for_ready_timeout_sec <= 0.0:
            return rgb, hud

        start_ts = time.monotonic()
        saw_blank_transition = hud.match_phase in {MatchPhase.MENU, MatchPhase.ROUND_OVER}
        deadline = start_ts + self.wait_for_ready_timeout_sec
        while time.monotonic() < deadline:
            if hud.match_phase == MatchPhase.FIGHTING and (
                (hud.p1_hp > 0.85 and hud.p2_hp > 0.85)
                or (not saw_blank_transition and (time.monotonic() - start_ts) >= 0.8)
            ):
                break
            if hud.match_phase in {MatchPhase.MENU, MatchPhase.ROUND_OVER}:
                saw_blank_transition = True
            if self.on_reset_non_fighting is not None:
                self.on_reset_non_fighting(rgb, hud)
            time.sleep(0.15)
            rgb = self._grab_frame()
            self.hud.reset()
            hud = self.hud.analyze(rgb)
        return rgb, hud

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        self.hud.reset()
        self.reward_calc.reset()
        self._last_action = int(FightAction.IDLE)
        if self.controller is not None:
            self.controller.release_all()

        if self.sim is not None:
            rgb = self.sim.reset(seed=seed)
            self._facing = self.sim.p1_facing
            hud = self.hud.analyze(rgb)
        else:
            rgb = self._grab_frame()
            self._facing = self.cfg.input.default_facing
            rgb, hud = self._wait_until_round_ready(rgb)

        self._last_rgb = rgb
        self._prev_hud = hud
        self._last_stable_fight_hud = hud if hud.match_phase == MatchPhase.FIGHTING else None
        obs = self.stacker.reset(rgb)
        telemetry = build_telemetry_vector(hud, self._last_action, self._facing)
        return obs, {"hud": hud, "facing": self._facing, "telemetry": telemetry}

    def step(
        self, action: int | FightAction
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = FightAction(int(action))
        terminated = False
        truncated = False

        if self.sim is not None:
            rgb, sim_done, sim_info = self.sim.step(act)
            self._facing = str(sim_info["facing"])
            truncated = bool(sim_info["timeout"])
            terminated = sim_done and not truncated
            if self.controller is not None:
                self.controller.execute(act, facing=self._facing)
        else:
            step_start = time.monotonic()
            executed = self.controller.execute(act, facing=self._facing) if self.controller is not None else []
            step_budget = self.cfg.input.action_repeat_frames / max(1, self.cfg.capture.target_fps)
            remaining = step_budget - (time.monotonic() - step_start)
            if remaining > 0.0:
                time.sleep(remaining)
            if len(executed) > 1 or act in {
                FightAction.SWEEP,
                FightAction.OVERHEAD_STRIKE,
                FightAction.UPPERCUT,
                FightAction.THROW,
            }:
                # Let MK11 multi-hit/heavy moves finish active frames before reading HP & queuing next input
                time.sleep(0.14)
            rgb = self._grab_frame()

        curr_hud = self.hud.analyze(rgb)
        assert self._prev_hud is not None
        prev_for_reward = (
            self._last_stable_fight_hud
            if self.sim is None
            and self._last_stable_fight_hud is not None
            and curr_hud.match_phase in {MatchPhase.FIGHTING, MatchPhase.ROUND_OVER}
            else self._prev_hud
        )
        reward = self.reward_calc.compute(prev_for_reward, curr_hud, act)
        if curr_hud.match_phase == MatchPhase.FIGHTING:
            self._last_stable_fight_hud = curr_hud
        if self.sim is None and curr_hud.is_ko:
            terminated = True

        self._prev_hud = curr_hud
        self._last_rgb = rgb
        self._last_action = int(act)
        obs = self.stacker.push(rgb)
        telemetry = build_telemetry_vector(curr_hud, self._last_action, self._facing)

        info: dict[str, Any] = {
            "hud": curr_hud,
            "facing": self._facing,
            "action_name": act.name,
            "telemetry": telemetry,
        }
        return obs, reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        return self._last_rgb

    def close(self) -> None:
        if self.controller is not None:
            self.controller.close()
        if self.capture is not None:
            self.capture.close()
