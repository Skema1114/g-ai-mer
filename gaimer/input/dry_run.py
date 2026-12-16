"""Dry-run controller for testing, simulation, and safe inspection."""

from __future__ import annotations

from dataclasses import dataclass, field
import time

from gaimer.input.actions import FightAction, MacroStep
from gaimer.input.base import InputController


@dataclass
class RecordedInputEvent:
    timestamp: float
    buttons: tuple[str, ...]
    duration_ms: int


class DryRunInputController(InputController):
    """Records inputs without injecting real OS events."""

    def __init__(self, default_hold_ms: int | None = None, sleep: bool = False) -> None:
        super().__init__(default_hold_ms=default_hold_ms)
        self._sleep = sleep
        self.history: list[RecordedInputEvent] = []
        self.actions: list[FightAction] = []

    def execute(self, action: FightAction | int, facing: str = "right") -> list[MacroStep]:
        act = FightAction(action)
        self.actions.append(act)
        return super().execute(act, facing=facing)

    def press_raw(self, buttons: tuple[str, ...], duration_ms: int) -> None:
        self.history.append(
            RecordedInputEvent(timestamp=time.monotonic(), buttons=buttons, duration_ms=duration_ms)
        )
        if self._sleep:
            self._sleep_ms(duration_ms)

    def release_all(self) -> None:
        return None
