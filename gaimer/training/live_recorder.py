"""Live human gameplay recorder for Behavioral Cloning datasets."""

from __future__ import annotations

import ctypes
import json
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
from gaimer.orchestrator.opponent import OpponentTracker
from gaimer.profiles import GameProfile, load_profile
from gaimer.training.recorder import EpisodeRecorder
from gaimer.vision.hud import (
    FighterTracker,
    HudAnalyzer,
    MatchPhase,
)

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


class _XInputGamepad(ctypes.Structure):
    _fields_ = [
        ("wButtons", ctypes.c_ushort),
        ("bLeftTrigger", ctypes.c_ubyte),
        ("bRightTrigger", ctypes.c_ubyte),
        ("sThumbLX", ctypes.c_short),
        ("sThumbLY", ctypes.c_short),
        ("sThumbRX", ctypes.c_short),
        ("sThumbRY", ctypes.c_short),
    ]


class _XInputState(ctypes.Structure):
    _fields_ = [
        ("dwPacketNumber", ctypes.c_ulong),
        ("Gamepad", _XInputGamepad),
    ]


_XINPUT_LIB: ctypes.WinDLL | None = None
_XINPUT_CHECKED = False


def _get_xinput() -> ctypes.WinDLL | None:
    global _XINPUT_LIB, _XINPUT_CHECKED
    if sys.platform != "win32":
        return None
    if not _XINPUT_CHECKED:
        _XINPUT_CHECKED = True
        for dll in ("xinput1_4", "xinput1_3", "xinput9_1_0"):
            try:
                _XINPUT_LIB = ctypes.windll.LoadLibrary(dll)  # type: ignore[attr-defined]
                break
            except OSError:
                continue
    return _XINPUT_LIB


def poll_xinput_buttons() -> set[str]:
    """Read pressed logical MK11 buttons from connected Xbox/XInput controllers (slots 0..3)."""
    xi = _get_xinput()
    if xi is None:
        return set()
    pressed: set[str] = set()
    btn_map = (
        (0x0001, "up"),
        (0x0002, "down"),
        (0x0004, "left"),
        (0x0008, "right"),
        (0x0010, "start"),
        (0x0100, "throw"),
        (0x0200, "interact"),
        (0x1000, "fk"),
        (0x2000, "bk"),
        (0x4000, "fp"),
        (0x8000, "bp"),
    )
    state = _XInputState()
    for slot in range(4):
        if xi.XInputGetState(slot, ctypes.byref(state)) != 0:
            continue
        gp = state.Gamepad
        for mask, name in btn_map:
            if gp.wButtons & mask:
                pressed.add(name)
        if gp.bRightTrigger > 80:
            pressed.add("block")
        if gp.bLeftTrigger > 80:
            pressed.add("stance")
        if gp.sThumbLX > 16000:
            pressed.add("right")
        elif gp.sThumbLX < -16000:
            pressed.add("left")
        if gp.sThumbLY > 16000:
            pressed.add("up")
        elif gp.sThumbLY < -16000:
            pressed.add("down")
    return pressed


def buttons_to_action(buttons: set[str], facing: str = "right") -> FightAction:
    """Map currently held logical buttons into the closest `FightAction`."""
    fwd = "right" if facing == "right" else "left"
    back = "left" if facing == "right" else "right"

    if "block" in buttons and "stance" in buttons:
        return FightAction.FATAL_BLOW
    if "throw" in buttons:
        return FightAction.THROW
    if fwd in buttons and "stance" in buttons:
        return FightAction.ROLL_ESCAPE
    if "down" in buttons and "bp" in buttons:
        return FightAction.UPPERCUT
    if back in buttons and "bk" in buttons:
        return FightAction.SWEEP
    if fwd in buttons and "fk" in buttons:
        return FightAction.COMBO_F34
    if fwd in buttons and "bk" in buttons:
        return FightAction.LOW_MIXUP
    if back in buttons and "fp" in buttons:
        return FightAction.COMBO_B14
    if back in buttons and "bp" in buttons:
        return FightAction.OVERHEAD_STRIKE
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


def poll_windows_inputs(keymap: dict[str, str] | None = None) -> set[str]:
    """Read pressed logical buttons from both Windows keyboard and XInput controllers."""
    return poll_windows_keys(keymap=keymap) | poll_xinput_buttons()


def record_live_session(
    cfg: GaimerConfig,
    capture: ScreenCapture,
    max_steps: int = 1800,
    profile: GameProfile | None = None,
    button_poller: Callable[[], set[str]] = poll_windows_inputs,
    log_dir: str | Path = "logs",
) -> list[Path]:
    """Capture live game frames and human inputs into `.npz` demos and study logs."""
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

    log_root = Path(log_dir)
    log_root.mkdir(parents=True, exist_ok=True)
    history_dir = log_root / "history"
    history_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    jsonl_path = log_root / "human_session_latest.jsonl"
    archive_path = history_dir / f"human_{stamp}.jsonl"
    study_path = log_root / "human_study.json"

    tracker = OpponentTracker(num_actions=len(FightAction))
    fighter_tracker = FighterTracker(initial_facing=cfg.input.default_facing)
    step_dt = cfg.input.action_repeat_frames / max(1, cfg.capture.target_fps)
    rgb = capture.grab()
    prev_hud = hud_analyzer.analyze(rgb)
    obs = stacker.reset(rgb)
    last_action = int(FightAction.IDLE)
    track = fighter_tracker.update(rgb)
    facing = track.facing
    est_dist = track.dist
    recorded_steps = 0

    with jsonl_path.open("w", encoding="utf-8") as log_fh, archive_path.open(
        "w", encoding="utf-8"
    ) as arc_fh:
        try:
            for _ in range(max_steps):
                t0 = time.monotonic()
                buttons = button_poller()
                if prev_hud.match_phase == MatchPhase.FIGHTING:
                    track = fighter_tracker.update(rgb)
                    facing = track.facing
                    est_dist = track.dist
                action = buttons_to_action(buttons, facing=facing)
                telemetry = build_telemetry_vector(
                    prev_hud,
                    last_action,
                    facing,
                    est_dist=track.dist,
                    delta_dist=track.delta_dist,
                    in_corner=track.in_corner,
                )

                elapsed = time.monotonic() - t0
                if step_dt - elapsed > 0:
                    time.sleep(step_dt - elapsed)

                rgb = capture.grab()
                curr_hud = hud_analyzer.analyze(rgb)
                reward = reward_calc.compute(prev_hud, curr_hud, action)
                done = curr_hud.is_ko

                in_fight = (
                    (prev_hud.match_phase == MatchPhase.FIGHTING or curr_hud.match_phase == MatchPhase.FIGHTING)
                    and not prev_hud.is_ko
                )
                if in_fight:
                    recorder.add_step(obs, int(action), reward, done, telemetry=telemetry)
                    recorded_steps += 1
                    dmg_dealt = (
                        max(0.0, float(prev_hud.p2_hp) - float(curr_hud.p2_hp))
                        if curr_hud.match_phase == MatchPhase.FIGHTING
                        else 0.0
                    )
                    dmg_taken = (
                        max(0.0, float(prev_hud.p1_hp) - float(curr_hud.p1_hp))
                        if curr_hud.match_phase == MatchPhase.FIGHTING
                        else 0.0
                    )
                    tracker.record(int(action), dmg_dealt, dmg_taken)
                    line = (
                        json.dumps(
                            {
                                "step": recorded_steps,
                                "phase": curr_hud.match_phase.value,
                                "facing": facing,
                                "dist": round(est_dist, 3),
                                "p1_hp": round(float(curr_hud.p1_hp), 3),
                                "p2_hp": round(float(curr_hud.p2_hp), 3),
                                "p1_mtr": round(float(curr_hud.p1_meter), 3),
                                "buttons": sorted(buttons),
                                "action": action.name,
                                "dmg_dealt": round(dmg_dealt, 3),
                                "dmg_taken": round(dmg_taken, 3),
                            }
                        )
                        + "\n"
                    )
                    log_fh.write(line)
                    arc_fh.write(line)
                    if recorded_steps % 15 == 0:
                        log_fh.flush()
                        arc_fh.flush()
                        tracker.save_report(study_path)
                    if dmg_dealt >= 0.02:
                        print(
                            f"  [HUMAN HIT] {action.name} ({sorted(buttons)}) -> "
                            f"-{dmg_dealt * 100:.1f}% (P2={curr_hud.p2_hp * 100:.0f}%)",
                            flush=True,
                        )

                obs = stacker.push(rgb)
                prev_hud = curr_hud
                last_action = int(action)

                if done and not prev_hud.is_ko and len(recorder) >= 15:
                    path = recorder.flush(tag="live_demo")
                    if path is not None:
                        saved_files.append(path)
                    tracker.save_report(study_path)
                    reward_calc.reset()
                    hud_analyzer.reset()
                    print(
                        f"[Round Gravado] steps={recorded_steps} | {path} | "
                        f"hit_rate={tracker.hit_rate:.0%}",
                        flush=True,
                    )
                elif done:
                    hud_analyzer.reset()
        finally:
            tracker.save_report(study_path)
            if len(recorder) > 0:
                path = recorder.flush(tag="live_demo")
                if path is not None:
                    saved_files.append(path)

    return saved_files
