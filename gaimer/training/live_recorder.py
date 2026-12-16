"""Live human gameplay recorder for Behavioral Cloning datasets."""

from __future__ import annotations

import ctypes
import sys
import time
from collections.abc import Callable
from pathlib import Path

from gaimer.capture.base import ScreenCapture
from gaimer.config import GaimerConfig
from gaimer.env.fighting_env import build_telemetry_vector
from gaimer.env.frame_stack import FrameStacker
from gaimer.env.reward import RewardCalculator
from gaimer.input.actions import FightAction
from gaimer.input.win_keyboard import DEFAULT_MK11_KEYMAP
from gaimer.profiles import GameProfile, load_profile
from gaimer.training.recorder import EpisodeRecorder
from gaimer.vision.hud import HudAnalyzer

_WIN_VK_CODES: dict[str, int] = {
    "w": 0x57,
    "a": 0x41,
    "s": 0x53,
    "d": 0x44,
    "i": 0x49,
    "j": 0x4A,
    "k": 0x4B,
    "l": 0x4C,
    "o": 0x4F,
    "u": 0x55,
    "space": 0x20,
    "enter": 0x0D,
    "up": 0x26,
    "down": 0x28,
    "left": 0x25,
    "right": 0x27,
}


def buttons_to_action(buttons: set[str], facing: str = "right") -> FightAction:
    """Map currently held logical buttons into the closest `FightAction`."""
    fwd = "right" if facing == "right" else "left"
    back = "left" if facing == "right" else "right"

    if "block" in buttons and "stance" in buttons:
        return FightAction.FATAL_BLOW
    if "throw" in buttons:
        return FightAction.THROW
    if "down" in buttons and "bp" in buttons:
        return FightAction.UPPERCUT
    if back in buttons and "bk" in buttons:
        return FightAction.SWEEP
    if fwd in buttons and "fp" in buttons:
        return FightAction.SPECIAL_PROJECTILE
    if fwd in buttons and "bp" in buttons:
        return FightAction.SPECIAL_COMBO
    if "fp" in buttons:
        return FightAction.FRONT_PUNCH
    if "bp" in buttons:
        return FightAction.BACK_PUNCH
    if "fk" in buttons:
        return FightAction.FRONT_KICK
    if "bk" in buttons:
        return FightAction.BACK_KICK
    if "block" in buttons and "down" in buttons:
        return FightAction.BLOCK_LOW
    if "block" in buttons:
        return FightAction.BLOCK_HIGH
    if "up" in buttons and fwd in buttons:
        return FightAction.JUMP_FORWARD
    if "up" in buttons and back in buttons:
        return FightAction.JUMP_BACK
    if "down" in buttons:
        return FightAction.CROUCH
    if fwd in buttons:
        return FightAction.WALK_FORWARD
    if back in buttons:
        return FightAction.WALK_BACK
    return FightAction.IDLE


def poll_windows_keys(keymap: dict[str, str] | None = None) -> set[str]:
    """Read pressed logical buttons on Windows via Win32 `GetAsyncKeyState`."""
    if sys.platform != "win32":
        return set()
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    km = {**DEFAULT_MK11_KEYMAP, **(keymap or {})}
    pressed: set[str] = set()
    for logical, key_name in km.items():
        vk = _WIN_VK_CODES.get(key_name.lower())
        if vk is not None and (user32.GetAsyncKeyState(vk) & 0x8000):
            pressed.add(logical)
    return pressed


def record_live_session(
    cfg: GaimerConfig,
    capture: ScreenCapture,
    max_steps: int = 1800,
    profile: GameProfile | None = None,
    button_poller: Callable[[], set[str]] = poll_windows_keys,
) -> list[Path]:
    """Capture live game frames and human inputs into `.npz` Behavioral Cloning files."""
    prof = profile or load_profile(cfg.profile)
    hud_analyzer = HudAnalyzer(prof)
    stacker = FrameStacker(
        width=cfg.capture.obs_width,
        height=cfg.capture.obs_height,
        num_frames=cfg.capture.frame_stack,
    )
    reward_calc = RewardCalculator(cfg.reward)
    recorder = EpisodeRecorder(cfg.training.recordings_dir)
    saved_files: list[Path] = []

    step_dt = cfg.input.action_repeat_frames / max(1, cfg.capture.target_fps)
    rgb = capture.grab()
    prev_hud = hud_analyzer.analyze(rgb)
    obs = stacker.reset(rgb)
    last_action = int(FightAction.IDLE)

    try:
        for _ in range(max_steps):
            t0 = time.monotonic()
            buttons = button_poller()
            action = buttons_to_action(buttons, facing=cfg.input.default_facing)
            telemetry = build_telemetry_vector(prev_hud, last_action, cfg.input.default_facing)

            elapsed = time.monotonic() - t0
            if step_dt - elapsed > 0:
                time.sleep(step_dt - elapsed)

            rgb = capture.grab()
            curr_hud = hud_analyzer.analyze(rgb)
            reward = reward_calc.compute(prev_hud, curr_hud, action)
            done = curr_hud.is_ko
            recorder.add_step(obs, int(action), reward, done, telemetry=telemetry)

            obs = stacker.push(rgb)
            prev_hud = curr_hud
            last_action = int(action)

            if done and len(recorder) > 0:
                path = recorder.flush(tag="live_demo")
                if path is not None:
                    saved_files.append(path)
                hud_analyzer.reset()
    finally:
        if len(recorder) > 0:
            path = recorder.flush(tag="live_demo")
            if path is not None:
                saved_files.append(path)

    return saved_files
