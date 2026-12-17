"""Abstract controller interface for executing fighting-game actions."""

from __future__ import annotations

import sys
import threading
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
        self._io_lock = threading.RLock()
        self._async_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._seq_id = 0

    def execute(self, action: FightAction | int, facing: str = "right") -> list[MacroStep]:
        """Execute a semantic FightAction synchronously using holds or timed macro steps."""
        self.cancel_pending()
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

    def execute_async(self, action: FightAction | int, facing: str = "right") -> list[MacroStep]:
        """Dispatch a FightAction without blocking the vision loop; cancels any prior macro."""
        act = FightAction(action)
        steps = resolve_action_sequence(act, facing=facing, hold_ms=self._default_hold_ms)
        self.cancel_pending()

        if not steps:
            self.set_held(())
            return []

        # Sustained actions (guard, walk, crouch) take effect immediately (<1ms)
        if act in SUSTAINED_ACTIONS and len(steps) == 1:
            self.set_held(steps[0].buttons)
            return steps

        self.set_held(())
        with self._async_lock:
            self._seq_id += 1
            my_seq = self._seq_id
            cancel_ev = threading.Event()
            self._cancel_event = cancel_ev

            def _runner() -> None:
                for step in steps:
                    if cancel_ev.is_set():
                        return
                    with self._io_lock:
                        if cancel_ev.is_set():
                            return
                        self._set_buttons(step.buttons, pressed=True)
                    aborted = cancel_ev.wait(max(0.0, step.duration_ms / 1000.0))
                    with self._io_lock:
                        self._set_buttons(step.buttons, pressed=False)
                    if aborted or cancel_ev.is_set():
                        return
                    if step.gap_ms > 0 and cancel_ev.wait(step.gap_ms / 1000.0):
                        return
                with self._async_lock:
                    if self._seq_id == my_seq:
                        self._worker = None

            worker = threading.Thread(target=_runner, daemon=True, name="gaimer-input-worker")
            self._worker = worker
            worker.start()
        return steps

    def cancel_pending(self) -> None:
        """Abort any in-flight async macro immediately without stalling the caller."""
        with self._async_lock:
            self._cancel_event.set()
            worker = self._worker
            self._worker = None
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=0.05)

    def set_held(self, buttons: tuple[str, ...]) -> None:
        """Hold `buttons` continuously across steps without flicker, releasing prior holds."""
        normalized = tuple(dict.fromkeys(buttons))
        with self._io_lock:
            if normalized == self._active_hold:
                return
            if self._active_hold:
                self._set_buttons(self._active_hold, pressed=False)
            if normalized:
                self._set_buttons(normalized, pressed=True)
            self._active_hold = normalized

    def press_raw(self, buttons: tuple[str, ...], duration_ms: int) -> None:
        """Hold the given logical buttons simultaneously for `duration_ms`, then release."""
        self.cancel_pending()
        self.set_held(())
        with self._io_lock:
            self._set_buttons(buttons, pressed=True)
        self._sleep_ms(duration_ms)
        with self._io_lock:
            self._set_buttons(buttons, pressed=False)

    @abstractmethod
    def _set_buttons(self, buttons: tuple[str, ...], pressed: bool) -> None:
        """Apply press/release state for the given logical buttons."""

    def release_all(self) -> None:
        """Release all held buttons immediately (safety reset)."""
        self.cancel_pending()
        with self._io_lock:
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
