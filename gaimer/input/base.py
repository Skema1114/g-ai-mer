"""Abstract controller interface for executing fighting-game actions."""

from __future__ import annotations

import sys
import time
from abc import ABC, abstractmethod

if sys.version_info >= (3, 11):
    from typing import Self
else:
    from typing_extensions import Self

from gaimer.input.actions import (
    SUSTAINED_ACTIONS,
    FightAction,
    MacroStep,
    resolve_action_sequence,
)


class InputController(ABC):
    """Base interface for virtual gamepad and keyboard controllers."""

    def __init__(self, default_hold_ms: int | None = None) -> None:
        self._default_hold_ms = default_hold_ms
        self._active_hold: tuple[str, ...] = ()

    def execute(self, action: FightAction | int, facing: str = "right") -> list[MacroStep]:
        """Execute a semantic FightAction using sustained holds or timed macro steps."""
        act = FightAction(action)
        steps = resolve_action_sequence(act, facing=facing, hold_ms=self._default_hold_ms)
        if not steps:
            self.set_held(())
            return []

        if act in SUSTAINED_ACTIONS and len(steps) == 1:
            self.set_held(steps[0].buttons)
            return steps

        self.set_held(())
        for step in steps:
            self.press_raw(step.buttons, step.duration_ms)
            if step.gap_ms > 0:
                self._sleep_gap_ms(step.gap_ms)
        return steps

    def set_held(self, buttons: tuple[str, ...]) -> None:
        """Hold `buttons` continuously across steps without flicker, releasing prior holds."""
        normalized = tuple(dict.fromkeys(buttons))
        if normalized == self._active_hold:
            return
        if self._active_hold:
            self._set_buttons(self._active_hold, pressed=False)
        if normalized:
            self._set_buttons(normalized, pressed=True)
        self._active_hold = normalized

    def press_raw(self, buttons: tuple[str, ...], duration_ms: int) -> None:
        """Hold the given logical buttons simultaneously for `duration_ms`, then release."""
        self.set_held(())
        self._set_buttons(buttons, pressed=True)
        self._sleep_ms(duration_ms)
        self._set_buttons(buttons, pressed=False)

    @abstractmethod
    def _set_buttons(self, buttons: tuple[str, ...], pressed: bool) -> None:
        """Apply press/release state for the given logical buttons."""

    def release_all(self) -> None:
        """Release all held buttons immediately (safety reset)."""
        self._active_hold = ()

    def close(self) -> None:
        """Clean up virtual device handles."""
        self.release_all()

    def _sleep_gap_ms(self, gap_ms: int) -> None:
        self._sleep_ms(gap_ms)

    @staticmethod
    def _sleep_ms(duration_ms: int) -> None:
        if duration_ms > 0:
            time.sleep(duration_ms / 1000.0)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
