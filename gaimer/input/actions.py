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


# Logical button templates using relative directions ("fwd", "back", "up", "down").
_ACTION_TEMPLATES: dict[FightAction, list[tuple[tuple[str, ...], int]]] = {
    FightAction.IDLE: [],
    FightAction.WALK_FORWARD: [(("fwd",), 80)],
    FightAction.WALK_BACK: [(("back",), 80)],
    FightAction.CROUCH: [(("down",), 80)],
    FightAction.JUMP_FORWARD: [(("up", "fwd"), 90)],
    FightAction.JUMP_BACK: [(("up", "back"), 90)],
    FightAction.BLOCK_HIGH: [(("block",), 120)],
    FightAction.BLOCK_LOW: [(("down", "block"), 120)],
    FightAction.FRONT_PUNCH: [(("fp",), 55)],
    FightAction.BACK_PUNCH: [(("bp",), 60)],
    FightAction.FRONT_KICK: [(("fk",), 55)],
    FightAction.BACK_KICK: [(("bk",), 65)],
    FightAction.UPPERCUT: [(("down", "bp"), 70)],
    FightAction.SWEEP: [(("back", "bk"), 70)],
    FightAction.THROW: [(("throw",), 70)],
    # Classic MK directional specials: Back, Forward + FP / Down, Forward + BP
    FightAction.SPECIAL_PROJECTILE: [(("back",), 45), (("fwd", "fp"), 65)],
    FightAction.SPECIAL_COMBO: [(("down",), 45), (("fwd", "bp"), 65)],
    FightAction.FATAL_BLOW: [(("block", "stance"), 100)],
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
    for raw_buttons, default_ms in _ACTION_TEMPLATES[act]:
        mapped = tuple(dir_map.get(btn, btn) for btn in raw_buttons)
        steps.append(MacroStep(buttons=mapped, duration_ms=hold_ms or default_ms))
    return steps
