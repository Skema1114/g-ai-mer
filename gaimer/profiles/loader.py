"""YAML loader for built-in and custom GameProfile definitions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from gaimer.profiles.schema import BarSpec, GameProfile, NormalizedROI

_PROFILES_DIR = Path(__file__).resolve().parent


def _parse_roi(values: list[float] | tuple[float, ...]) -> NormalizedROI:
    if len(values) != 4:
        raise ValueError(f"ROI must have 4 floats [x1, y1, x2, y2], got {values}")
    return NormalizedROI(float(values[0]), float(values[1]), float(values[2]), float(values[3]))


def _parse_bar(data: dict[str, Any]) -> BarSpec:
    alt_lower = data.get("hsv_lower_alt")
    alt_upper = data.get("hsv_upper_alt")
    return BarSpec(
        roi=_parse_roi(data["roi"]),
        hsv_lower=tuple(int(v) for v in data["hsv_lower"]),  # type: ignore[arg-type]
        hsv_upper=tuple(int(v) for v in data["hsv_upper"]),  # type: ignore[arg-type]
        hsv_lower_alt=tuple(int(v) for v in alt_lower) if alt_lower else None,  # type: ignore[arg-type]
        hsv_upper_alt=tuple(int(v) for v in alt_upper) if alt_upper else None,  # type: ignore[arg-type]
        fill_mode=data.get("fill_mode", "columns"),
        column_threshold=float(data.get("column_threshold", 0.35)),
    )


def load_profile(name_or_path: str | Path) -> GameProfile:
    """Load a GameProfile by built-in profile name (e.g. 'mk11') or YAML file path."""
    candidate = Path(name_or_path)
    if not candidate.exists():
        candidate = _PROFILES_DIR / f"{name_or_path}.yaml"
    if not candidate.exists():
        raise FileNotFoundError(f"Game profile not found: {name_or_path!r}")

    raw = yaml.safe_load(candidate.read_text(encoding="utf-8"))
    return GameProfile(
        name=str(raw["name"]),
        display_name=str(raw.get("display_name", raw["name"])),
        window_title=str(raw.get("window_title", "")),
        steam_app_id=str(raw.get("steam_app_id", "")),
        p1_health=_parse_bar(raw["p1_health"]),
        p2_health=_parse_bar(raw["p2_health"]),
        p1_meter=_parse_bar(raw["p1_meter"]) if raw.get("p1_meter") else None,
        p2_meter=_parse_bar(raw["p2_meter"]) if raw.get("p2_meter") else None,
        p1_def_meter=_parse_bar(raw["p1_def_meter"]) if raw.get("p1_def_meter") else None,
        p2_def_meter=_parse_bar(raw["p2_def_meter"]) if raw.get("p2_def_meter") else None,
        timer_roi=_parse_roi(raw["timer_roi"]) if raw.get("timer_roi") else None,
        center_banner_roi=_parse_roi(raw["center_banner_roi"])
        if raw.get("center_banner_roi")
        else None,
    )
