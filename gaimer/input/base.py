"""Abstract controller interface for executing fighting-game actions."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Self

from gaimer.input.actions import FightAction, MacroStep, resolve_action_sequence


class InputController(ABC):
    """Base interface for virtual gamepad and keyboard controllers."""

    def __init__(self, default_hold_ms: int | None = None) -> None:
        self._default_hold_ms = default_hold_ms

    def execute(self, action: FightAction | int, facing: str = "right") -> list[MacroStep]:
        """Execute a semantic FightAction using the controller backend."""
        steps = resolve_action_sequence(action, facing=facing, hold_ms=self._default_hold_ms)
        if not steps:
            self.release_all()
            return []
        for step in steps:
            self.press_raw(step.buttons, step.duration_ms)
        return steps

    @abstractmethod
    def press_raw(self, buttons: tuple[str, ...], duration_ms: int) -> None:
        """Hold the given logical buttons simultaneously for `duration_ms`, then release."""

    @abstractmethod
    def release_all(self) -> None:
        """Release all held buttons immediately (safety reset)."""

    def close(self) -> None:
        """Clean up virtual device handles."""
        self.release_all()

    @staticmethod
    def _sleep_ms(duration_ms: int) -> None:
        if duration_ms > 0:
            time.sleep(duration_ms / 1000.0)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
