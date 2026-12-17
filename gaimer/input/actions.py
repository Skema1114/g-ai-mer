"""Fighting-game semantic action space and direction-aware macro resolution."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class FightAction(IntEnum):
    """High-level discrete fighting-game actions used by RL and Behavioral Cloning."""

    IDLE = 0
    WALK_FORWARD = 1
    WALK_BACK = 2
    CROUCH = 3
    JUMP_FORWARD = 4
    JUMP_BACK = 5
    BLOCK_HIGH = 6
    BLOCK_LOW = 7
    FRONT_PUNCH = 8
    BACK_PUNCH = 9
    FRONT_KICK = 10
    BACK_KICK = 11
    UPPERCUT = 12
    SWEEP = 13
    THROW = 14
    SPECIAL_PROJECTILE = 15
    SPECIAL_COMBO = 16
    FATAL_BLOW = 17
    COMBO_112 = 18
    COMBO_212 = 19
    COMBO_F34 = 20
    COMBO_B14 = 21
    LOW_MIXUP = 22
    OVERHEAD_STRIKE = 23
    TELEPORT_STRIKE = 24
    SPEAR_COMBO = 25
    SPEAR_AMP_COMBO = 26
    JUMPKICK_COMBO = 27
    HELLPORT_AMP_COMBO = 28
    ROLL_ESCAPE = 29
    DASH_FORWARD = 30


SUSTAINED_ACTIONS: frozenset[FightAction] = frozenset(
    {
        FightAction.WALK_FORWARD,
        FightAction.WALK_BACK,
        FightAction.CROUCH,
        FightAction.BLOCK_HIGH,
        FightAction.BLOCK_LOW,
    }
)


@dataclass(frozen=True)
class MacroStep:
    """Single chord of logical controller buttons held for `duration_ms`."""

    buttons: tuple[str, ...]
    duration_ms: int = 60
    gap_ms: int = 0


# Logical button templates using relative directions ("fwd", "back", "up", "down").
# Each step is (buttons, duration_ms, gap_ms).
_ACTION_TEMPLATES: dict[FightAction, list[tuple[tuple[str, ...], int, int]]] = {
    FightAction.IDLE: [],
    FightAction.WALK_FORWARD: [(("fwd",), 80, 0)],
    FightAction.WALK_BACK: [(("back",), 80, 0)],
    FightAction.CROUCH: [(("down",), 80, 0)],
    FightAction.JUMP_FORWARD: [(("up", "fwd"), 90, 0)],
    FightAction.JUMP_BACK: [(("up", "back"), 90, 0)],
    FightAction.BLOCK_HIGH: [(("block",), 120, 0)],
    FightAction.BLOCK_LOW: [(("down", "block"), 120, 0)],
    FightAction.FRONT_PUNCH: [(("fp",), 55, 0)],
    FightAction.BACK_PUNCH: [(("bp",), 60, 0)],
    FightAction.FRONT_KICK: [(("fk",), 55, 0)],
    FightAction.BACK_KICK: [(("bk",), 65, 0)],
    FightAction.UPPERCUT: [(("down", "bp"), 70, 0)],
    FightAction.SWEEP: [(("back", "bk"), 70, 0)],
    FightAction.THROW: [(("throw",), 70, 0)],
    # Classic MK directional specials: Back, Forward + FP (Spear) / Down, Forward + BP
    FightAction.SPECIAL_PROJECTILE: [(("back",), 45, 20), (("fwd", "fp"), 65, 0)],
    FightAction.SPECIAL_COMBO: [(("down",), 45, 20), (("fwd", "bp"), 65, 0)],
    FightAction.FATAL_BLOW: [(("block", "stance"), 100, 0)],
    # Official MK11 Scorpion strings, mixups, specials, and amplified combos
    FightAction.COMBO_112: [(("fp",), 45, 35), (("fp",), 45, 35), (("bp",), 60, 0)],
    FightAction.COMBO_212: [(("bp",), 45, 35), (("fp",), 45, 35), (("bp",), 60, 0)],
    FightAction.COMBO_F34: [(("fwd", "fk"), 55, 45), (("bk",), 60, 0)],
    FightAction.COMBO_B14: [(("back", "fp"), 50, 40), (("bk",), 50, 40), (("fp",), 60, 0)],
    FightAction.LOW_MIXUP: [(("fwd", "bk"), 50, 40), (("bp",), 50, 40), (("fk",), 60, 0)],
    FightAction.OVERHEAD_STRIKE: [(("back", "bp"), 65, 0)],
    FightAction.TELEPORT_STRIKE: [(("down",), 45, 20), (("back", "fk"), 65, 0)],
    FightAction.SPEAR_COMBO: [
        (("back",), 45, 20),
        (("fwd", "fp"), 65, 200),
    ],
    FightAction.SPEAR_AMP_COMBO: [
        (("back",), 45, 20),
        (("fwd", "fp"), 60, 250),
        (("interact",), 65, 0),
    ],
    FightAction.JUMPKICK_COMBO: [
        (("up", "fwd"), 80, 120),
        (("fk",), 55, 0),
    ],
    FightAction.HELLPORT_AMP_COMBO: [
        (("down",), 45, 20),
        (("back", "fk"), 60, 230),
        (("interact",), 65, 0),
    ],
    FightAction.ROLL_ESCAPE: [(("fwd", "stance"), 80, 0)],
    FightAction.DASH_FORWARD: [(("fwd",), 35, 25), (("fwd",), 55, 0)],
}


def resolve_action_sequence(
    action: FightAction | int,
    facing: str = "right",
    hold_ms: int | None = None,
) -> list[MacroStep]:
    """Convert a `FightAction` into concrete directional `MacroStep`s for the active facing side."""
    act = FightAction(action)
    if facing not in {"right", "left"}:
        raise ValueError(f"facing must be 'right' or 'left', got {facing!r}")

    fwd_btn = "right" if facing == "right" else "left"
    back_btn = "left" if facing == "right" else "right"
    dir_map = {"fwd": fwd_btn, "back": back_btn}

    steps: list[MacroStep] = []
    for raw_buttons, default_ms, gap_ms in _ACTION_TEMPLATES[act]:
        mapped = tuple(dir_map.get(btn, btn) for btn in raw_buttons)
        steps.append(
            MacroStep(buttons=mapped, duration_ms=hold_ms or default_ms, gap_ms=gap_ms)
        )
    return steps
