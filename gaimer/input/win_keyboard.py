"""Windows DirectInput keyboard controller using pydirectinput."""

from __future__ import annotations

import sys

from gaimer.input.base import InputController

DEFAULT_MK11_KEYMAP: dict[str, str] = {
    "up": "w",
    "down": "s",
    "left": "a",
    "right": "d",
    "fp": "j",
    "bp": "i",
    "fk": "k",
    "bk": "l",
    "block": "o",
    "throw": "u",
    "stance": "space",
    "start": "enter",
}


class WinKeyboardController(InputController):
    """Keyboard fallback for Windows 11 games and menu navigation."""

    def __init__(
        self,
        keymap: dict[str, str] | None = None,
        default_hold_ms: int | None = None,
    ) -> None:
        super().__init__(default_hold_ms=default_hold_ms)
        if sys.platform != "win32":
            raise RuntimeError("WinKeyboardController is only supported on Windows.")

        import pydirectinput  # type: ignore[import-untyped]

        pydirectinput.PAUSE = 0.0
        self._pdi = pydirectinput
        self._keymap = {**DEFAULT_MK11_KEYMAP, **(keymap or {})}
        self._held: set[str] = set()

    def _set_buttons(self, buttons: tuple[str, ...], pressed: bool) -> None:
        keys = [self._keymap[b] for b in buttons if b in self._keymap]
        if pressed:
            for key in keys:
                self._pdi.keyDown(key)
                self._held.add(key)
        else:
            for key in reversed(keys):
                self._pdi.keyUp(key)
                self._held.discard(key)

    def release_all(self) -> None:
        super().release_all()
        for key in list(self._held):
            self._pdi.keyUp(key)
        self._held.clear()
