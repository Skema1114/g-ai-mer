"""Linux virtual gamepad/keyboard controller via evdev UInput."""

from __future__ import annotations

import sys

from gaimer.input.base import InputController


class LinuxUInputController(InputController):
    """Virtual Xbox-style controller on Linux using /dev/uinput (requires uinput permissions)."""

    def __init__(self, default_hold_ms: int | None = None) -> None:
        super().__init__(default_hold_ms=default_hold_ms)
        if not sys.platform.startswith("linux"):
            raise RuntimeError("LinuxUInputController is only supported on Linux.")

        from evdev import UInput, ecodes  # type: ignore[import-untyped]

        self._ecodes = ecodes
        self._button_map = {
            "up": ecodes.BTN_DPAD_UP,
            "down": ecodes.BTN_DPAD_DOWN,
            "left": ecodes.BTN_DPAD_LEFT,
            "right": ecodes.BTN_DPAD_RIGHT,
            "fp": ecodes.BTN_WEST,
            "bp": ecodes.BTN_NORTH,
            "fk": ecodes.BTN_SOUTH,
            "bk": ecodes.BTN_EAST,
            "block": ecodes.BTN_TR2,
            "throw": ecodes.BTN_TL,
            "stance": ecodes.BTN_TL2,
            "start": ecodes.BTN_START,
        }
        self._ui = UInput(
            {ecodes.EV_KEY: list(self._button_map.values())},
            name="gAImer-Virtual-Gamepad",
        )
        self._held: set[int] = set()

    def press_raw(self, buttons: tuple[str, ...], duration_ms: int) -> None:
        codes = [self._button_map[b] for b in buttons if b in self._button_map]
        for code in codes:
            self._ui.write(self._ecodes.EV_KEY, code, 1)
            self._held.add(code)
        self._ui.syn()
        self._sleep_ms(duration_ms)
        for code in codes:
            self._ui.write(self._ecodes.EV_KEY, code, 0)
            self._held.discard(code)
        self._ui.syn()

    def release_all(self) -> None:
        if not self._held:
            return
        for code in list(self._held):
            self._ui.write(self._ecodes.EV_KEY, code, 0)
        self._held.clear()
        self._ui.syn()

    def close(self) -> None:
        super().close()
        self._ui.close()
