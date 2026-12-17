"""Non-blocking Ollama tactical coach and curriculum difficulty manager."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass

import httpx
import numpy as np

from gaimer.config import OllamaConfig
from gaimer.input.actions import FightAction
from gaimer.orchestrator.ollama_client import OllamaClient
from gaimer.vision.hud import HudState

VALID_STANCES = (
    "balanced",
    "aggressive",
    "rushdown",
    "mixup_throw",
    "combo_punish",
    "defensive",
    "zoner",
    "finish_him",
)

# Logit bias applied during live play to align neural policy with the active AI strategy.
STRATEGY_ACTION_BIAS: dict[str, dict[FightAction, float]] = {
    "rushdown": {
        FightAction.COMBO_112: 2.3,
        FightAction.LOW_MIXUP: 1.5,
        FightAction.JUMPKICK_COMBO: 1.6,
        FightAction.COMBO_212: -0.2,
        FightAction.THROW: -0.4,
        FightAction.BLOCK_HIGH: 0.0,
        FightAction.BLOCK_LOW: -0.3,
        FightAction.OVERHEAD_STRIKE: -1.4,
        FightAction.FRONT_PUNCH: -2.0,
        FightAction.ROLL_ESCAPE: -1.6,
        FightAction.HELLPORT_AMP_COMBO: -1.6,
        FightAction.BACK_KICK: -2.0,
        FightAction.FRONT_KICK: -1.6,
        FightAction.UPPERCUT: -2.4,
        FightAction.JUMP_FORWARD: -1.4,
        FightAction.COMBO_F34: -3.4,
        FightAction.COMBO_B14: -3.4,
        FightAction.BACK_PUNCH: -2.6,
        FightAction.SPECIAL_PROJECTILE: -3.0,
        FightAction.DASH_FORWARD: -2.8,
        FightAction.WALK_FORWARD: -3.0,
        FightAction.SWEEP: -2.4,
        FightAction.WALK_BACK: -3.2,
        FightAction.SPECIAL_COMBO: -3.5,
        FightAction.JUMP_BACK: -3.2,
        FightAction.TELEPORT_STRIKE: -2.6,
        FightAction.SPEAR_AMP_COMBO: -3.4,
        FightAction.SPEAR_COMBO: -2.4,
    },
    "mixup_throw": {
        FightAction.COMBO_112: 2.2,
        FightAction.LOW_MIXUP: 1.6,
        FightAction.THROW: 0.4,
        FightAction.JUMPKICK_COMBO: 1.6,
        FightAction.COMBO_212: -0.2,
        FightAction.BLOCK_HIGH: 0.0,
        FightAction.BLOCK_LOW: -0.3,
        FightAction.OVERHEAD_STRIKE: -1.3,
        FightAction.FRONT_PUNCH: -2.0,
        FightAction.ROLL_ESCAPE: -1.6,
        FightAction.HELLPORT_AMP_COMBO: -1.6,
        FightAction.BACK_KICK: -2.0,
        FightAction.FRONT_KICK: -1.6,
        FightAction.UPPERCUT: -2.4,
        FightAction.JUMP_FORWARD: -1.4,
        FightAction.COMBO_F34: -3.4,
        FightAction.COMBO_B14: -3.4,
        FightAction.BACK_PUNCH: -2.6,
        FightAction.SPECIAL_PROJECTILE: -3.0,
        FightAction.DASH_FORWARD: -2.8,
        FightAction.WALK_FORWARD: -3.0,
        FightAction.SWEEP: -2.4,
        FightAction.WALK_BACK: -3.2,
        FightAction.SPECIAL_COMBO: -3.5,
        FightAction.JUMP_BACK: -3.2,
        FightAction.TELEPORT_STRIKE: -2.6,
        FightAction.SPEAR_AMP_COMBO: -3.4,
        FightAction.SPEAR_COMBO: -2.4,
    },
    "combo_punish": {
        FightAction.COMBO_112: 2.5,
        FightAction.LOW_MIXUP: 1.5,
        FightAction.JUMPKICK_COMBO: 1.6,
        FightAction.COMBO_212: 0.4,
        FightAction.THROW: -0.4,
        FightAction.BLOCK_HIGH: 0.0,
        FightAction.BLOCK_LOW: -0.3,
        FightAction.OVERHEAD_STRIKE: -1.4,
        FightAction.FRONT_PUNCH: -2.0,
        FightAction.ROLL_ESCAPE: -1.6,
        FightAction.HELLPORT_AMP_COMBO: -1.2,
        FightAction.BACK_KICK: -2.0,
        FightAction.FRONT_KICK: -1.6,
        FightAction.UPPERCUT: -2.2,
        FightAction.JUMP_FORWARD: -1.4,
        FightAction.COMBO_F34: -3.4,
        FightAction.COMBO_B14: -3.4,
        FightAction.BACK_PUNCH: -2.6,
        FightAction.SPEAR_AMP_COMBO: -3.0,
        FightAction.SPECIAL_PROJECTILE: -3.0,
        FightAction.DASH_FORWARD: -2.8,
        FightAction.WALK_FORWARD: -3.0,
        FightAction.SWEEP: -2.4,
        FightAction.WALK_BACK: -3.2,
        FightAction.SPECIAL_COMBO: -3.5,
        FightAction.JUMP_BACK: -3.2,
        FightAction.TELEPORT_STRIKE: -2.6,
        FightAction.SPEAR_COMBO: -2.4,
    },
    "aggressive": {
        FightAction.COMBO_112: 2.3,
        FightAction.LOW_MIXUP: 1.5,
        FightAction.JUMPKICK_COMBO: 1.7,
        FightAction.THROW: -0.4,
        FightAction.COMBO_212: -0.2,
        FightAction.BLOCK_HIGH: -0.1,
        FightAction.BLOCK_LOW: -0.4,
        FightAction.OVERHEAD_STRIKE: -1.4,
        FightAction.FRONT_PUNCH: -2.0,
        FightAction.ROLL_ESCAPE: -1.6,
        FightAction.HELLPORT_AMP_COMBO: -1.4,
        FightAction.BACK_KICK: -2.0,
        FightAction.FRONT_KICK: -1.6,
        FightAction.UPPERCUT: -2.4,
        FightAction.JUMP_FORWARD: -1.4,
        FightAction.COMBO_F34: -3.4,
        FightAction.COMBO_B14: -3.4,
        FightAction.BACK_PUNCH: -2.6,
        FightAction.SPECIAL_PROJECTILE: -3.0,
        FightAction.DASH_FORWARD: -2.8,
        FightAction.WALK_FORWARD: -3.0,
        FightAction.SWEEP: -2.4,
        FightAction.WALK_BACK: -3.2,
        FightAction.SPECIAL_COMBO: -3.5,
        FightAction.JUMP_BACK: -3.2,
        FightAction.TELEPORT_STRIKE: -2.6,
        FightAction.SPEAR_AMP_COMBO: -3.4,
        FightAction.SPEAR_COMBO: -2.4,
    },
    "zoner": {
        FightAction.JUMPKICK_COMBO: 2.1,
        FightAction.HELLPORT_AMP_COMBO: -0.4,
        FightAction.LOW_MIXUP: 1.3,
        FightAction.COMBO_112: 1.9,
        FightAction.BLOCK_HIGH: 0.2,
        FightAction.BLOCK_LOW: -0.1,
        FightAction.OVERHEAD_STRIKE: -1.4,
        FightAction.FRONT_PUNCH: -2.0,
        FightAction.ROLL_ESCAPE: -1.6,
        FightAction.BACK_KICK: -1.8,
        FightAction.FRONT_KICK: -1.6,
        FightAction.COMBO_212: -0.5,
        FightAction.UPPERCUT: -2.4,
        FightAction.JUMP_FORWARD: -1.0,
        FightAction.COMBO_F34: -3.4,
        FightAction.COMBO_B14: -3.4,
        FightAction.BACK_PUNCH: -2.6,
        FightAction.SPECIAL_PROJECTILE: -1.8,
        FightAction.DASH_FORWARD: -2.8,
        FightAction.WALK_FORWARD: -2.6,
        FightAction.SPEAR_AMP_COMBO: -2.8,
        FightAction.SPEAR_COMBO: -2.0,
        FightAction.SWEEP: -2.4,
        FightAction.WALK_BACK: -3.2,
        FightAction.SPECIAL_COMBO: -3.5,
        FightAction.JUMP_BACK: -3.2,
        FightAction.TELEPORT_STRIKE: -2.6,
    },
    "defensive": {
        FightAction.BLOCK_HIGH: 1.3,
        FightAction.BLOCK_LOW: 0.8,
        FightAction.COMBO_112: 2.3,
        FightAction.LOW_MIXUP: 1.4,
        FightAction.OVERHEAD_STRIKE: -1.4,
        FightAction.FRONT_PUNCH: -1.8,
        FightAction.THROW: -0.4,
        FightAction.COMBO_212: -0.2,
        FightAction.ROLL_ESCAPE: -1.2,
        FightAction.BACK_KICK: -1.8,
        FightAction.FRONT_KICK: -1.4,
        FightAction.UPPERCUT: -2.2,
        FightAction.JUMP_FORWARD: -1.6,
        FightAction.JUMPKICK_COMBO: 0.2,
        FightAction.DASH_FORWARD: -2.8,
        FightAction.WALK_FORWARD: -3.0,
        FightAction.COMBO_F34: -3.4,
        FightAction.COMBO_B14: -3.4,
        FightAction.BACK_PUNCH: -2.6,
        FightAction.SPECIAL_PROJECTILE: -3.0,
        FightAction.SWEEP: -2.4,
        FightAction.WALK_BACK: -3.2,
        FightAction.SPECIAL_COMBO: -3.5,
        FightAction.HELLPORT_AMP_COMBO: -1.8,
        FightAction.JUMP_BACK: -3.2,
        FightAction.TELEPORT_STRIKE: -2.6,
        FightAction.SPEAR_COMBO: -2.4,
    },
    "finish_him": {
        FightAction.FATAL_BLOW: 2.8,
        FightAction.COMBO_112: 2.4,
        FightAction.LOW_MIXUP: 1.5,
        FightAction.JUMPKICK_COMBO: 1.6,
        FightAction.OVERHEAD_STRIKE: -1.4,
        FightAction.FRONT_PUNCH: -2.0,
        FightAction.THROW: 0.0,
        FightAction.HELLPORT_AMP_COMBO: -1.0,
        FightAction.SPEAR_AMP_COMBO: -0.4,
        FightAction.BLOCK_HIGH: 0.0,
        FightAction.BLOCK_LOW: -0.3,
        FightAction.ROLL_ESCAPE: -1.6,
        FightAction.BACK_KICK: -2.0,
        FightAction.FRONT_KICK: -1.6,
        FightAction.COMBO_212: 0.0,
        FightAction.UPPERCUT: -2.4,
        FightAction.JUMP_FORWARD: -1.4,
        FightAction.COMBO_F34: -3.4,
        FightAction.COMBO_B14: -3.4,
        FightAction.BACK_PUNCH: -2.6,
        FightAction.SPECIAL_PROJECTILE: -3.0,
        FightAction.DASH_FORWARD: -2.8,
        FightAction.WALK_FORWARD: -3.0,
        FightAction.SWEEP: -2.4,
        FightAction.WALK_BACK: -3.2,
        FightAction.SPECIAL_COMBO: -3.5,
        FightAction.JUMP_BACK: -3.2,
        FightAction.TELEPORT_STRIKE: -2.6,
        FightAction.SPEAR_COMBO: -2.4,
    },
}


def get_strategy_bias_vector(
    stance: str,
    num_actions: int,
    p1_hp: float = 1.0,
    p1_meter: float = 0.0,
    p1_def_meter: float = 0.0,
) -> np.ndarray:
    """Build an additive logit bias vector aligned with strategy, Fatal Blow, and meters."""
    bias = np.zeros(num_actions, dtype=np.float32)
    mapping = STRATEGY_ACTION_BIAS.get(stance)
    if mapping:
        for act, val in mapping.items():
            idx = int(act)
            if 0 <= idx < num_actions:
                bias[idx] = val
    # MK11 Fatal Blow unlocks only when P1 HP <= 30%
    if p1_hp <= 0.30 and int(FightAction.FATAL_BLOW) < num_actions:
        bias[int(FightAction.FATAL_BLOW)] = max(bias[int(FightAction.FATAL_BLOW)], 2.6)
    elif int(FightAction.FATAL_BLOW) < num_actions:
        bias[int(FightAction.FATAL_BLOW)] = -1.5
    # Boost Hell Port Amp / Spear Amp when offensive meter >= 0.45
    if p1_meter >= 0.45:
        for amp_act, boost in (
            (FightAction.HELLPORT_AMP_COMBO, 1.4),
            (FightAction.SPEAR_AMP_COMBO, 0.5),
        ):
            if int(amp_act) < num_actions:
                bias[int(amp_act)] += boost
    # Boost defensive Roll Escape only when horizontal defensive bar >= 0.40
    if int(FightAction.ROLL_ESCAPE) < num_actions:
        if p1_def_meter >= 0.40:
            bias[int(FightAction.ROLL_ESCAPE)] += 0.8
        else:
            bias[int(FightAction.ROLL_ESCAPE)] -= 2.0
    return bias


@dataclass(frozen=True)
class CoachAdvice:
    stance: str
    reason: str
    timestamp: float
    p1_side: str | None = None  # "left" | "right" when observed visually


class CurriculumManager:
    """Automatically scales opponent difficulty when rolling win rate exceeds threshold."""

    LEVELS = ("easy", "medium", "hard")

    def __init__(self, initial: str = "easy", window: int = 12, promote_win_rate: float = 0.72) -> None:
        if initial not in self.LEVELS:
            raise ValueError(f"Invalid difficulty {initial!r}")
        self.current_index = self.LEVELS.index(initial)
        self._window = window
        self._promote_win_rate = promote_win_rate
        self._outcomes: deque[float] = deque(maxlen=window)

    @property
    def difficulty(self) -> str:
        return self.LEVELS[self.current_index]

    @property
    def win_rate(self) -> float:
        return sum(self._outcomes) / len(self._outcomes) if self._outcomes else 0.0

    def record_match(self, won: bool) -> str | None:
        """Record a match outcome and return the new difficulty if promoted."""
        self._outcomes.append(1.0 if won else 0.0)
        if (
            len(self._outcomes) == self._window
            and self.win_rate >= self._promote_win_rate
            and self.current_index < len(self.LEVELS) - 1
        ):
            self.current_index += 1
            self._outcomes.clear()
            return self.difficulty
        return None


class OllamaTacticalCoach:
    """Queries Ollama for high-level fighting stances without blocking the RL loop."""

    _SYSTEM_PROMPT = (
        "You are an expert Mortal Kombat 11 Scorpion tactical coach vs Very Hard CPU. "
        "P1 is Scorpion (yellow ninja). Look at the frame to identify which side of the screen P1 is on "
        "('left' or 'right'), and rely strictly on the exact Telemetry P1_HP and P2_HP percentages (never invent 0% HP). "
        "If opponent blocks often, pick 'mixup_throw'. If taking heavy damage, pick 'defensive'. "
        "Only pick 'finish_him' when P2_HP <= 25%. "
        "Choose ONE strategy from: rushdown, mixup_throw, combo_punish, zoner, defensive, finish_him, aggressive. "
        'Reply strictly in JSON: {"p1_side": "<left|right>", "stance": "<choice>", "reason": "<short 1-sentence reason>"}.'
    )

    def __init__(self, cfg: OllamaConfig, client: OllamaClient | None = None) -> None:
        self.cfg = cfg
        self.client = client or OllamaClient(base_url=cfg.base_url, timeout_sec=cfg.timeout_sec)
        self._lock = threading.Lock()
        self._latest = CoachAdvice(stance="aggressive", reason="initial default", timestamp=0.0)
        self._inflight = False

    @property
    def latest_advice(self) -> CoachAdvice:
        with self._lock:
            return self._latest

    def evaluate_sync(
        self,
        hud: HudState,
        win_rate: float,
        rgb_frame: np.ndarray | None = None,
        recent_summary: str = "",
    ) -> CoachAdvice:
        """Synchronously ask Ollama for a tactical stance update."""
        if not self.cfg.enabled:
            return self.latest_advice

        model = self.cfg.vision_model if rgb_frame is not None else self.cfg.text_model
        extra = f", {recent_summary}" if recent_summary else ""
        prompt = (
            f"Telemetry: P1_HP={hud.p1_hp * 100:.0f}%, P2_HP={hud.p2_hp * 100:.0f}%, "
            f"P1_OffMeter={hud.p1_meter * 100:.0f}%, P1_DefMeter={hud.p1_def_meter * 100:.0f}%, "
            f"Phase={hud.match_phase.value}, Recent WinRate={win_rate:.0%}{extra}. "
            "Which Scorpion strategy should P1 adopt next to counter opponent habits and maximize damage?"
        )
        try:
            try:
                data = self.client.chat_json(
                    model=model,
                    prompt=prompt,
                    system=self._SYSTEM_PROMPT,
                    rgb_image=rgb_frame,
                )
            except (httpx.HTTPError, ValueError):
                if rgb_frame is None or model == self.cfg.text_model:
                    raise
                data = self.client.chat_json(
                    model=self.cfg.text_model,
                    prompt=prompt,
                    system=self._SYSTEM_PROMPT,
                    rgb_image=None,
                )
            stance = str(data.get("stance", "rushdown")).lower().strip()
            if stance not in VALID_STANCES:
                stance = "rushdown"
            if stance == "finish_him" and hud.p2_hp > 0.30:
                stance = "mixup_throw"
            raw_side = str(data.get("p1_side", "")).lower().strip()
            p1_side = raw_side if raw_side in {"left", "right"} else None
            reason = str(data.get("reason", "tactical adjustment"))
            advice = CoachAdvice(
                stance=stance,
                reason=reason,
                timestamp=time.monotonic(),
                p1_side=p1_side,
            )
        except (httpx.HTTPError, ValueError) as exc:
            advice = CoachAdvice(
                stance=self.latest_advice.stance,
                reason=f"coach fallback ({type(exc).__name__})",
                timestamp=time.monotonic(),
                p1_side=self.latest_advice.p1_side,
            )

        with self._lock:
            self._latest = advice
        return advice

    def request_async(
        self,
        hud: HudState,
        win_rate: float,
        rgb_frame: np.ndarray | None = None,
        recent_summary: str = "",
    ) -> bool:
        """Trigger a background coach evaluation if none is running and cooldown elapsed."""
        if not self.cfg.enabled:
            return False
        now = time.monotonic()
        with self._lock:
            if self._inflight or (now - self._latest.timestamp) < self.cfg.coach_interval_sec:
                return False
            self._inflight = True

        frame_copy = rgb_frame.copy() if rgb_frame is not None else None

        def _worker() -> None:
            try:
                self.evaluate_sync(
                    hud=hud,
                    win_rate=win_rate,
                    rgb_frame=frame_copy,
                    recent_summary=recent_summary,
                )
            finally:
                with self._lock:
                    self._inflight = False

        threading.Thread(target=_worker, daemon=True, name="gaimer-ollama-coach").start()
        return True
