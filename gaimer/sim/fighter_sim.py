"""Built-in 2D visual fighting game simulator matching the `sim_fighter` HUD profile."""

from __future__ import annotations

import random
from dataclasses import dataclass

import cv2
import numpy as np

from gaimer.input.actions import FightAction
from gaimer.profiles import GameProfile, load_profile


@dataclass
class _FighterState:
    x: float
    hp: float = 1.0
    meter: float = 0.0
    y_offset: float = 0.0  # > 0 means airborne
    vy: float = 0.0
    crouching: bool = False
    blocking: bool = False
    attack_timer: int = 0
    attack_kind: FightAction = FightAction.IDLE
    hitstun: int = 0
    projectile_x: float | None = None
    projectile_dir: float = 1.0


class FighterSim:
    """Self-contained 2D fighting simulator rendered to RGB frames for dev and CI."""

    def __init__(
        self,
        width: int = 640,
        height: int = 360,
        difficulty: str = "easy",
        max_steps: int = 450,
        seed: int | None = None,
    ) -> None:
        self.width = width
        self.height = height
        self.difficulty = difficulty
        self.max_steps = max_steps
        self._rng = random.Random(seed)
        self.profile: GameProfile = load_profile("sim_fighter")
        self.step_count = 0
        self.p1 = _FighterState(x=0.30)
        self.p2 = _FighterState(x=0.70)
        self._last_frame: np.ndarray | None = None
        self.reset()

    @property
    def p1_facing(self) -> str:
        return "right" if self.p1.x <= self.p2.x else "left"

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self._rng.seed(seed)
        self.step_count = 0
        self.p1 = _FighterState(x=0.30)
        self.p2 = _FighterState(x=0.70)
        self._last_frame = self.render_rgb()
        return self._last_frame

    def step(self, action: FightAction | int) -> tuple[np.ndarray, bool, dict[str, float | bool | str]]:
        """Advance simulation by one decision step given P1's action."""
        act = FightAction(action)
        self.step_count += 1

        opp_act = self._choose_opponent_action()
        self._apply_fighter_action(self.p1, self.p2, act)
        self._apply_fighter_action(self.p2, self.p1, opp_act)

        self._resolve_attacks(self.p1, self.p2)
        self._resolve_attacks(self.p2, self.p1)
        self._advance_physics(self.p1)
        self._advance_physics(self.p2)
        self._keep_separation()

        done = self.p1.hp <= 0.0 or self.p2.hp <= 0.0 or self.step_count >= self.max_steps
        self._last_frame = self.render_rgb()
        info: dict[str, float | bool | str] = {
            "p1_hp": self.p1.hp,
            "p2_hp": self.p2.hp,
            "facing": self.p1_facing,
            "timeout": self.step_count >= self.max_steps and self.p1.hp > 0 and self.p2.hp > 0,
        }
        return self._last_frame, done, info

    def _choose_opponent_action(self) -> FightAction:
        dist = abs(self.p1.x - self.p2.x)
        aggression = {"easy": 0.25, "medium": 0.50, "hard": 0.78}.get(self.difficulty, 0.35)
        block_prob = {"easy": 0.10, "medium": 0.30, "hard": 0.55}.get(self.difficulty, 0.20)

        if self.p1.attack_timer > 0 and dist < 0.20 and self._rng.random() < block_prob:
            return FightAction.BLOCK_HIGH

        if dist > 0.24:
            if self._rng.random() < aggression * 0.35 and self.p2.projectile_x is None:
                return FightAction.SPECIAL_PROJECTILE
            return FightAction.WALK_FORWARD if self._rng.random() < 0.75 else FightAction.IDLE

        if self._rng.random() < aggression:
            return self._rng.choice(
                [
                    FightAction.FRONT_PUNCH,
                    FightAction.BACK_PUNCH,
                    FightAction.FRONT_KICK,
                    FightAction.UPPERCUT,
                    FightAction.SWEEP,
                ]
            )
        return self._rng.choice([FightAction.IDLE, FightAction.WALK_BACK, FightAction.BLOCK_LOW])

    @staticmethod
    def _apply_fighter_action(actor: _FighterState, target: _FighterState, act: FightAction) -> None:
        if actor.hitstun > 0:
            actor.hitstun -= 1
            return

        facing_dir = 1.0 if actor.x <= target.x else -1.0
        actor.crouching = act in {FightAction.CROUCH, FightAction.BLOCK_LOW, FightAction.SWEEP}
        actor.blocking = act in {FightAction.BLOCK_HIGH, FightAction.BLOCK_LOW}

        if act == FightAction.WALK_FORWARD:
            actor.x += 0.025 * facing_dir
        elif act == FightAction.WALK_BACK:
            actor.x -= 0.020 * facing_dir
        elif act == FightAction.JUMP_FORWARD and actor.y_offset == 0.0:
            actor.vy = 0.08
            actor.x += 0.04 * facing_dir
        elif act == FightAction.JUMP_BACK and actor.y_offset == 0.0:
            actor.vy = 0.08
            actor.x -= 0.04 * facing_dir
        elif act in {
            FightAction.FRONT_PUNCH,
            FightAction.BACK_PUNCH,
            FightAction.FRONT_KICK,
            FightAction.BACK_KICK,
            FightAction.UPPERCUT,
            FightAction.SWEEP,
            FightAction.THROW,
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
        }:
            if actor.attack_timer == 0:
                actor.attack_timer = 2
                actor.attack_kind = act
                if act in {FightAction.TELEPORT_STRIKE, FightAction.HELLPORT_AMP_COMBO}:
                    side = 1.0 if actor.x <= target.x else -1.0
                    actor.x = max(0.06, min(0.94, target.x + 0.08 * side))
        elif act == FightAction.ROLL_ESCAPE:
            actor.x += 0.07 * facing_dir
        elif act == FightAction.DASH_FORWARD:
            actor.x += 0.055 * facing_dir
        elif act == FightAction.SPECIAL_PROJECTILE and actor.projectile_x is None:
            actor.projectile_x = actor.x + 0.05 * facing_dir
            actor.projectile_dir = facing_dir
            actor.meter = min(1.0, actor.meter + 0.05)

    def _resolve_attacks(self, attacker: _FighterState, defender: _FighterState) -> None:
        dist = abs(attacker.x - defender.x)
        # Melee check on active frame (timer == 2)
        if attacker.attack_timer == 2:
            reach, dmg = self._attack_stats(attacker.attack_kind, attacker.meter)
            if dist <= reach and abs(attacker.y_offset - defender.y_offset) < 0.12:
                blocked = defender.blocking and attacker.attack_kind != FightAction.THROW
                dealt = dmg * (0.2 if blocked else 1.0)
                defender.hp = max(0.0, defender.hp - dealt)
                attacker.meter = min(1.0, attacker.meter + 0.10)
                defender.meter = min(1.0, defender.meter + 0.06)
                if not blocked:
                    defender.hitstun = 1
                    push = 0.03 * (1.0 if defender.x >= attacker.x else -1.0)
                    defender.x += push

        # Projectile travel & collision
        if attacker.projectile_x is not None:
            attacker.projectile_x += 0.06 * attacker.projectile_dir
            if abs(attacker.projectile_x - defender.x) < 0.05 and defender.y_offset < 0.08:
                dealt = 0.02 if defender.blocking else 0.07
                defender.hp = max(0.0, defender.hp - dealt)
                attacker.projectile_x = None
            elif not (0.0 <= attacker.projectile_x <= 1.0):
                attacker.projectile_x = None

    @staticmethod
    def _attack_stats(kind: FightAction, meter: float) -> tuple[float, float]:
        stats: dict[FightAction, tuple[float, float]] = {
            FightAction.FRONT_PUNCH: (0.14, 0.06),
            FightAction.BACK_PUNCH: (0.15, 0.08),
            FightAction.FRONT_KICK: (0.17, 0.07),
            FightAction.BACK_KICK: (0.18, 0.09),
            FightAction.UPPERCUT: (0.15, 0.13),
            FightAction.SWEEP: (0.19, 0.09),
            FightAction.THROW: (0.12, 0.11),
            FightAction.SPECIAL_COMBO: (0.21, 0.14),
            FightAction.FATAL_BLOW: (0.22, 0.24 if meter >= 0.5 else 0.08),
            FightAction.COMBO_112: (0.16, 0.15),
            FightAction.COMBO_212: (0.17, 0.18),
            FightAction.COMBO_F34: (0.22, 0.16),
            FightAction.COMBO_B14: (0.20, 0.15),
            FightAction.LOW_MIXUP: (0.18, 0.10),
            FightAction.OVERHEAD_STRIKE: (0.19, 0.12),
            FightAction.TELEPORT_STRIKE: (0.18, 0.14),
            FightAction.SPEAR_COMBO: (0.34, 0.22),
            FightAction.SPEAR_AMP_COMBO: (0.36, 0.28 if meter >= 0.3 else 0.16),
            FightAction.JUMPKICK_COMBO: (0.24, 0.20),
            FightAction.HELLPORT_AMP_COMBO: (0.22, 0.24 if meter >= 0.3 else 0.12),
        }
        return stats.get(kind, (0.0, 0.0))

    @staticmethod
    def _advance_physics(f: _FighterState) -> None:
        if f.attack_timer > 0:
            f.attack_timer -= 1
            if f.attack_timer == 0:
                f.attack_kind = FightAction.IDLE
        if f.y_offset > 0.0 or f.vy != 0.0:
            f.y_offset += f.vy
            f.vy -= 0.025
            if f.y_offset <= 0.0:
                f.y_offset = 0.0
                f.vy = 0.0
        f.x = max(0.06, min(0.94, f.x))

    def _keep_separation(self) -> None:
        min_gap = 0.065
        if abs(self.p1.x - self.p2.x) < min_gap:
            mid = 0.5 * (self.p1.x + self.p2.x)
            if self.p1.x <= self.p2.x:
                self.p1.x = max(0.06, mid - min_gap * 0.5)
                self.p2.x = min(0.94, mid + min_gap * 0.5)
            else:
                self.p2.x = max(0.06, mid - min_gap * 0.5)
                self.p1.x = min(0.94, mid + min_gap * 0.5)

    def render_rgb(self) -> np.ndarray:
        """Render the current arena state into an RGB frame compatible with `sim_fighter` HUD."""
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        # Arena background & floor
        frame[:] = (18, 20, 28)
        floor_y = int(self.height * 0.78)
        frame[floor_y:, :] = (38, 40, 52)
        cv2.line(frame, (0, floor_y), (self.width, floor_y), (90, 95, 115), 2)

        # Draw fighters
        self._draw_fighter(frame, self.p1, body_rgb=(50, 175, 245), floor_y=floor_y)
        self._draw_fighter(frame, self.p2, body_rgb=(235, 85, 70), floor_y=floor_y)

        # Draw HUD bars matching sim_fighter.yaml ROIs
        self._draw_bar(frame, self.profile.p1_health.roi, self.p1.hp, self._hp_color(self.p1.hp))
        self._draw_bar(frame, self.profile.p2_health.roi, self.p2.hp, self._hp_color(self.p2.hp))
        if self.profile.p1_meter:
            self._draw_bar(frame, self.profile.p1_meter.roi, self.p1.meter, (45, 145, 245))
        if self.profile.p2_meter:
            self._draw_bar(frame, self.profile.p2_meter.roi, self.p2.meter, (45, 145, 245))

        return frame

    def _draw_fighter(
        self,
        frame: np.ndarray,
        f: _FighterState,
        body_rgb: tuple[int, int, int],
        floor_y: int,
    ) -> None:
        cx = int(f.x * self.width)
        half_w = int(self.width * 0.032)
        char_h = int(self.height * (0.20 if f.crouching else 0.32))
        y_bottom = floor_y - int(f.y_offset * self.height)
        y_top = max(0, y_bottom - char_h)
        color = (240, 240, 120) if f.hitstun > 0 else body_rgb
        cv2.rectangle(frame, (cx - half_w, y_top), (cx + half_w, y_bottom), color, -1)

        if f.blocking:
            cv2.rectangle(frame, (cx - half_w - 4, y_top - 4), (cx + half_w + 4, y_bottom), (220, 220, 255), 2)

        if f.attack_timer > 0:
            reach_px = int(self.width * 0.08)
            dir_sign = 1 if (f is self.p1 and self.p1_facing == "right") or (f is self.p2 and self.p1_facing == "left") else -1
            arm_x = cx + dir_sign * (half_w + reach_px)
            arm_y = y_top + char_h // 3
            cv2.line(frame, (cx, arm_y), (arm_x, arm_y), (255, 240, 150), 6)

        if f.projectile_x is not None:
            px = int(f.projectile_x * self.width)
            py = floor_y - int(self.height * 0.16)
            cv2.circle(frame, (px, py), 8, (255, 220, 60), -1)

    def _draw_bar(self, frame: np.ndarray, roi, ratio: float, rgb: tuple[int, int, int]) -> None:
        x1, y1, x2, y2 = roi.to_pixels(self.width, self.height)
        frame[y1:y2, x1:x2] = (45, 45, 55)
        filled_w = round((x2 - x1) * max(0.0, min(1.0, ratio)))
        if filled_w > 0:
            frame[y1:y2, x1 : x1 + filled_w] = rgb
        cv2.rectangle(frame, (x1, y1), (x2, y2), (180, 180, 195), 1)

    @staticmethod
    def _hp_color(hp: float) -> tuple[int, int, int]:
        if hp > 0.5:
            return (60, 220, 75)  # green in RGB
        if hp > 0.25:
            return (235, 190, 40)  # yellow/amber in RGB
        return (235, 55, 45)  # red in RGB
