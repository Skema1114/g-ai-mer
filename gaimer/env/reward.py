"""Reward shaping from HUD telemetry and optional tactical coach stance."""

from __future__ import annotations

from gaimer.config import RewardConfig
from gaimer.input.actions import FightAction
from gaimer.vision.hud import HudState


class RewardCalculator:
    """Computes dense + terminal RL rewards from consecutive `HudState` snapshots."""

    def __init__(self, cfg: RewardConfig) -> None:
        self.cfg = cfg
        self.stance: str = "balanced"  # balanced | aggressive | defensive | zoner

    def set_stance(self, stance: str) -> None:
        if stance in {"balanced", "aggressive", "defensive", "zoner"}:
            self.stance = stance

    def compute(
        self,
        prev_hud: HudState,
        curr_hud: HudState,
        action: FightAction,
    ) -> float:
        damage_dealt = max(0.0, prev_hud.p2_hp - curr_hud.p2_hp)
        damage_taken = max(0.0, prev_hud.p1_hp - curr_hud.p1_hp)

        dealt_mult = 1.25 if self.stance == "aggressive" else 1.0
        taken_mult = 1.30 if self.stance == "defensive" else 1.0

        reward = (
            damage_dealt * self.cfg.damage_dealt_weight * dealt_mult
            - damage_taken * self.cfg.damage_taken_weight * taken_mult
            - self.cfg.time_step_penalty
        )

        # Reward active defense when taking chip damage instead of full hit
        if action in {FightAction.BLOCK_HIGH, FightAction.BLOCK_LOW} and 0.0 < damage_taken < 0.03:
            reward += self.cfg.block_success_bonus

        if self.stance == "zoner" and action == FightAction.SPECIAL_PROJECTILE and damage_dealt > 0:
            reward += 0.3

        if curr_hud.p2_hp <= 0.01 and prev_hud.p2_hp > 0.01:
            reward += self.cfg.round_win_bonus
        elif curr_hud.p1_hp <= 0.01 and prev_hud.p1_hp > 0.01:
            reward -= self.cfg.round_loss_penalty

        return float(reward)
