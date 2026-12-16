"""Non-blocking Ollama tactical coach and curriculum difficulty manager."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass

import httpx
import numpy as np

from gaimer.config import OllamaConfig
from gaimer.orchestrator.ollama_client import OllamaClient
from gaimer.vision.hud import HudState

VALID_STANCES = ("balanced", "aggressive", "defensive", "zoner")


@dataclass(frozen=True)
class CoachAdvice:
    stance: str
    reason: str
    timestamp: float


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
        "You are an expert fighting-game tactical coach (Mortal Kombat 11). "
        "Given match telemetry and optional frame, choose ONE tactical stance from: "
        "balanced, aggressive, defensive, zoner. "
        'Reply strictly in JSON: {"stance": "<choice>", "reason": "<short 1-sentence reason>"}.'
    )

    def __init__(self, cfg: OllamaConfig, client: OllamaClient | None = None) -> None:
        self.cfg = cfg
        self.client = client or OllamaClient(base_url=cfg.base_url, timeout_sec=cfg.timeout_sec)
        self._lock = threading.Lock()
        self._latest = CoachAdvice(stance="balanced", reason="initial default", timestamp=0.0)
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
    ) -> CoachAdvice:
        """Synchronously ask Ollama for a tactical stance update."""
        if not self.cfg.enabled:
            return self.latest_advice

        model = self.cfg.vision_model if rgb_frame is not None else self.cfg.text_model
        prompt = (
            f"Telemetry: P1 HP={hud.p1_hp:.2f}, P2 HP={hud.p2_hp:.2f}, "
            f"P1 Meter={hud.p1_meter:.2f}, P2 Meter={hud.p2_meter:.2f}, "
            f"Phase={hud.match_phase.value}, Recent WinRate={win_rate:.0%}. "
            "What stance should P1 adopt next?"
        )
        try:
            data = self.client.chat_json(
                model=model,
                prompt=prompt,
                system=self._SYSTEM_PROMPT,
                rgb_image=rgb_frame,
            )
            stance = str(data.get("stance", "balanced")).lower().strip()
            if stance not in VALID_STANCES:
                stance = "balanced"
            reason = str(data.get("reason", "tactical adjustment"))
            advice = CoachAdvice(stance=stance, reason=reason, timestamp=time.monotonic())
        except (httpx.HTTPError, ValueError) as exc:
            advice = CoachAdvice(
                stance=self.latest_advice.stance,
                reason=f"coach fallback ({type(exc).__name__})",
                timestamp=time.monotonic(),
            )

        with self._lock:
            self._latest = advice
        return advice

    def request_async(
        self,
        hud: HudState,
        win_rate: float,
        rgb_frame: np.ndarray | None = None,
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
                self.evaluate_sync(hud=hud, win_rate=win_rate, rgb_frame=frame_copy)
            finally:
                with self._lock:
                    self._inflight = False

        threading.Thread(target=_worker, daemon=True, name="gaimer-ollama-coach").start()
        return True
