"""Factory for selecting the appropriate input controller backend."""

from __future__ import annotations

import sys

from gaimer.config import InputConfig
from gaimer.input.base import InputController
from gaimer.input.dry_run import DryRunInputController


def create_input(cfg: InputConfig) -> InputController:
    """Create an InputController instance from InputConfig."""
    backend = cfg.backend.lower()

    if backend == "auto":
        if sys.platform == "win32":
            try:
                from gaimer.input.vgamepad_backend import ViGEmGamepadController

                return ViGEmGamepadController(default_hold_ms=cfg.default_hold_ms)
            except (ImportError, RuntimeError, OSError):
                backend = "win_keyboard"
        else:
            backend = "dry_run"

    if backend == "dry_run":
        return DryRunInputController(default_hold_ms=cfg.default_hold_ms)

    if backend == "vgamepad":
        from gaimer.input.vgamepad_backend import ViGEmGamepadController

        return ViGEmGamepadController(default_hold_ms=cfg.default_hold_ms)

    if backend == "win_keyboard":
        from gaimer.input.win_keyboard import WinKeyboardController

        return WinKeyboardController(default_hold_ms=cfg.default_hold_ms)

    if backend == "linux_uinput":
        from gaimer.input.linux_uinput import LinuxUInputController

        return LinuxUInputController(default_hold_ms=cfg.default_hold_ms)

    raise ValueError(f"Unknown input backend: {cfg.backend!r}")
