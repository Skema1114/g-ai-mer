"""Dry-run controller for testing, simulation, and safe inspection."""

from __future__ import annotations

import time
from dataclasses import dataclass

from gaimer.input.actions import FightAction, MacroStep
from gaimer.input.base import InputController


@dataclass
class RecordedInputEvent:
    timestamp: float
    buttons: tuple[str, ...]
    duration_ms: int
    kind: str = "press"  # press | hold | release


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

    def execute_async(self, action: FightAction | int, facing: str = "right") -> list[MacroStep]:
        act = FightAction(action)
        self.actions.append(act)
        if not self._sleep:
            return super().execute(act, facing=facing)
        return super().execute_async(act, facing=facing)

    def _set_buttons(self, buttons: tuple[str, ...], pressed: bool) -> None:
        self.history.append(
            RecordedInputEvent(
                timestamp=time.monotonic(),
                buttons=buttons,
                duration_ms=0,
                kind="hold" if pressed else "release",
            )
        )

    def press_raw(self, buttons: tuple[str, ...], duration_ms: int) -> None:
        self.set_held(())
        self.history.append(
            RecordedInputEvent(
                timestamp=time.monotonic(),
                buttons=buttons,
                duration_ms=duration_ms,
                kind="press",
            )
        )
        if self._sleep:
            self._sleep_ms(duration_ms)

    def _sleep_gap_ms(self, gap_ms: int) -> None:
        if self._sleep:
            self._sleep_ms(gap_ms)

    def release_all(self) -> None:
        super().release_all()
