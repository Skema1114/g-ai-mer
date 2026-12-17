"""Reward shaping from HUD telemetry, post-block punish windows, and tactical coach stance."""

from __future__ import annotations

from gaimer.config import RewardConfig
from gaimer.input.actions import FightAction
from gaimer.vision.hud import HudState, MatchPhase

OFFENSIVE_ACTIONS: frozenset[FightAction] = frozenset(
    {
        FightAction.FRONT_PUNCH,
        FightAction.BACK_PUNCH,
        FightAction.FRONT_KICK,
        FightAction.BACK_KICK,
        FightAction.UPPERCUT,
        FightAction.SWEEP,
        FightAction.THROW,
        FightAction.SPECIAL_PROJECTILE,
        FightAction.SPECIAL_COMBO,
        FightAction.FATAL_BLOW,
        FightAction.COMBO_112,
        FightAction.COMBO_212,
        FightAction.COMBO_F34,
        FightAction.COMBO_B14,
        FightAction.LOW_MIXUP,
        FightAction.OVERHEAD_STRIKE,
        FightAction.TELEPORT_STRIKE,
        FightAction.SPEAR_COMBO,
        FightAction.SPEAR_AMP_COMBO,
        FightAction.JUMPKICK_COMBO,
        FightAction.HELLPORT_AMP_COMBO,
    }
)

COMBO_STRING_ACTIONS: frozenset[FightAction] = frozenset(
    {
        FightAction.COMBO_112,
        FightAction.COMBO_212,
        FightAction.COMBO_F34,
        FightAction.COMBO_B14,
        FightAction.LOW_MIXUP,
        FightAction.SPEAR_COMBO,
        FightAction.SPEAR_AMP_COMBO,
        FightAction.JUMPKICK_COMBO,
        FightAction.HELLPORT_AMP_COMBO,
        FightAction.SPECIAL_COMBO,
    }
)

PASSIVE_ACTIONS: frozenset[FightAction] = frozenset(
    {
        FightAction.IDLE,
        FightAction.WALK_FORWARD,
        FightAction.WALK_BACK,
        FightAction.CROUCH,
    }
)

VALID_STANCES: frozenset[str] = frozenset(
    {
        "balanced",
        "aggressive",
        "rushdown",
        "mixup_throw",
        "combo_punish",
        "defensive",
        "zoner",
        "finish_him",
    }
)


class RewardCalculator:
    """Computes dense + terminal RL rewards with occlusion filtering and punish shaping."""

    def __init__(self, cfg: RewardConfig) -> None:
        self.cfg = cfg
        self.stance: str = "balanced"
        self.set_stance(cfg.initial_stance)
        self._passive_streak: int = 0
        self._last_action: FightAction | None = None
        self._repeat_streak: int = 0
        self._combo_hits: int = 0
        self._episode_steps: int = 0
        self._post_block_window: int = 0
        self._block_streak: int = 0

    def reset(self) -> None:
        """Reset per-episode tracking state."""
        self._passive_streak = 0
        self._last_action = None
        self._repeat_streak = 0
        self._combo_hits = 0
        self._episode_steps = 0
        self._post_block_window = 0
        self._block_streak = 0

    def set_stance(self, stance: str) -> None:
        if stance in VALID_STANCES:
            self.stance = stance

    def compute(
        self,
        prev_hud: HudState,
        curr_hud: HudState,
        action: FightAction,
    ) -> float:
        self._episode_steps += 1
        # Guard against fake damage/KO rewards when HUD disappears on menu/cinematic transitions
        hud_vanished = (
            curr_hud.match_phase in {MatchPhase.MENU, MatchPhase.UNKNOWN}
            or prev_hud.match_phase in {MatchPhase.MENU, MatchPhase.UNKNOWN}
            or (curr_hud.p1_hp <= 0.01 and curr_hud.p2_hp <= 0.01)
        )
        raw_dealt = 0.0 if hud_vanished else max(0.0, prev_hud.p2_hp - curr_hud.p2_hp)
        raw_taken = 0.0 if hud_vanished else max(0.0, prev_hud.p1_hp - curr_hud.p1_hp)

        # Reject impossible single-step >45% non-KO HUD occlusions
        damage_dealt = (
            0.0 if (raw_dealt > 0.45 and curr_hud.p2_hp > 0.03) else raw_dealt
        )
        damage_taken = (
            0.0 if (raw_taken > 0.45 and curr_hud.p1_hp > 0.03) else raw_taken
        )

        dealt_mult = (
            1.35
            if self.stance in {"aggressive", "rushdown", "mixup_throw", "combo_punish", "finish_him"}
            else 1.0
        )
        taken_mult = 1.30 if self.stance == "defensive" else 1.0

        reward = (
            damage_dealt * self.cfg.damage_dealt_weight * dealt_mult
            - damage_taken * self.cfg.damage_taken_weight * taken_mult
            - self.cfg.time_step_penalty
        )

        if action == self._last_action:
            self._repeat_streak += 1
        else:
            self._repeat_streak = 1
        self._last_action = action

        if action in {FightAction.BLOCK_HIGH, FightAction.BLOCK_LOW}:
            self._block_streak += 1
        else:
            self._block_streak = 0

        if damage_dealt > 0.0:
            self._passive_streak = 0
            self._combo_hits += 1
            if self.cfg.combo_hit_bonus > 0.0:
                combo_scale = min(4, self._combo_hits)
                string_boost = 1.5 if action in COMBO_STRING_ACTIONS else 1.0
                reward += self.cfg.combo_hit_bonus * combo_scale * string_boost
            # Bonus for punishing right after holding guard against opponent pressure
            if self._post_block_window > 0 and damage_dealt >= 0.01:
                reward += 0.35
                self._post_block_window = 0
        else:
            self._combo_hits = 0
            if action in OFFENSIVE_ACTIONS:
                self._passive_streak = 0
            elif action in PASSIVE_ACTIONS:
                self._passive_streak += 1

        if self._post_block_window > 0:
            self._post_block_window -= 1

        if action in OFFENSIVE_ACTIONS and self.cfg.attack_attempt_bonus > 0.0 and self._repeat_streak <= 2:
            atk_mult = 1.4 if self.stance in {"aggressive", "rushdown", "finish_him"} else 1.0
            reward += self.cfg.attack_attempt_bonus * atk_mult

        # Penalize spamming the exact same attack without landing hits
        if (
            action in OFFENSIVE_ACTIONS
            and self._repeat_streak > 2
            and damage_dealt == 0.0
            and self.cfg.repeat_spam_penalty > 0.0
        ):
            reward -= self.cfg.repeat_spam_penalty * float(self._repeat_streak - 2)

        if self._passive_streak > 4 and self.cfg.stall_penalty > 0.0:
            reward -= self.cfg.stall_penalty

        # Reward active defense when blocking chip without passive turtling
        if action in {FightAction.BLOCK_HIGH, FightAction.BLOCK_LOW} and damage_taken < 0.03:
            if 0.0 < damage_taken:
                reward += self.cfg.block_success_bonus
                self._post_block_window = 3
            elif self._block_streak <= 2:
                self._post_block_window = max(self._post_block_window, 2)

        if self.stance == "zoner" and action in {FightAction.SPECIAL_PROJECTILE, FightAction.SPEAR_COMBO} and damage_dealt > 0:
            reward += 0.3

        if not hud_vanished and curr_hud.p2_hp <= 0.01 and prev_hud.p2_hp > 0.01:
            speed_factor = max(0.25, 1.0 - (self._episode_steps / 250.0))
            reward += self.cfg.round_win_bonus + (self.cfg.fast_ko_bonus * speed_factor)
        elif not hud_vanished and curr_hud.p1_hp <= 0.01 and prev_hud.p1_hp > 0.01:
            reward -= self.cfg.round_loss_penalty

        return float(reward)
