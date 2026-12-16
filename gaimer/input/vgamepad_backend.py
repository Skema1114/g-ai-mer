"""Windows virtual Xbox 360 gamepad controller backed by ViGEmBus (vgamepad)."""

from __future__ import annotations

import sys

from gaimer.input.base import InputController


class ViGEmGamepadController(InputController):
    """Emulates an Xbox 360 controller on Windows 11 for Mortal Kombat 11."""

    def __init__(self, default_hold_ms: int | None = None) -> None:
        super().__init__(default_hold_ms=default_hold_ms)
        if sys.platform != "win32":
            raise RuntimeError("ViGEmGamepadController requires Windows + ViGEmBus driver.")

        import vgamepad as vg  # type: ignore[import-untyped]

        self._vg = vg
        self._pad = vg.VX360Gamepad()
        self._button_map = {
            "up": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_UP,
            "down": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_DOWN,
            "left": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_LEFT,
            "right": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_RIGHT,
            "fp": vg.XUSB_BUTTON.XUSB_GAMEPAD_X,       # Square / 1
            "bp": vg.XUSB_BUTTON.XUSB_GAMEPAD_Y,       # Triangle / 2
            "fk": vg.XUSB_BUTTON.XUSB_GAMEPAD_A,       # Cross / 3
            "bk": vg.XUSB_BUTTON.XUSB_GAMEPAD_B,       # Circle / 4
            "throw": vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_SHOULDER,
            "interact": vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_SHOULDER,
            "start": vg.XUSB_BUTTON.XUSB_GAMEPAD_START,
            "back_btn": vg.XUSB_BUTTON.XUSB_GAMEPAD_BACK,
        }

    def _apply_buttons(self, buttons: tuple[str, ...], pressed: bool) -> None:
        for btn in buttons:
            if btn == "block":
                self._pad.right_trigger_float(1.0 if pressed else 0.0)
            elif btn == "stance":
                self._pad.left_trigger_float(1.0 if pressed else 0.0)
            elif btn in self._button_map:
                if pressed:
                    self._pad.press_button(button=self._button_map[btn])
                else:
                    self._pad.release_button(button=self._button_map[btn])
        self._pad.update()

    def press_raw(self, buttons: tuple[str, ...], duration_ms: int) -> None:
        self._apply_buttons(buttons, pressed=True)
        self._sleep_ms(duration_ms)
        self._apply_buttons(buttons, pressed=False)

    def release_all(self) -> None:
        self._pad.reset()
        self._pad.update()
