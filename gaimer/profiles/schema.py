"""Schema definitions for resolution-independent game HUD profiles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class NormalizedROI:
    """Normalized [0.0, 1.0] region of interest (x1, y1, x2, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if not (0.0 <= self.x1 < self.x2 <= 1.0 and 0.0 <= self.y1 < self.y2 <= 1.0):
            raise ValueError(f"Invalid NormalizedROI bounds: {self}")

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        px1 = max(0, min(width - 1, round(self.x1 * width)))
        py1 = max(0, min(height - 1, round(self.y1 * height)))
        px2 = max(px1 + 1, min(width, round(self.x2 * width)))
        py2 = max(py1 + 1, min(height, round(self.y2 * height)))
        return (px1, py1, px2, py2)

    def crop(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = self.to_pixels(w, h)
        return frame[y1:y2, x1:x2]


@dataclass(frozen=True)
class BarSpec:
    """Visual specification for reading a health or resource bar from pixels."""

    roi: NormalizedROI
    # HSV ranges in OpenCV convention: H in [0, 179], S in [0, 255], V in [0, 255]
    hsv_lower: tuple[int, int, int]
    hsv_upper: tuple[int, int, int]
    # Secondary range supports wrap-around hues (e.g., red near 0 and 179) or multi-color bars
    hsv_lower_alt: tuple[int, int, int] | None = None
    hsv_upper_alt: tuple[int, int, int] | None = None
    fill_mode: Literal["columns", "area"] = "columns"
    column_threshold: float = 0.35


@dataclass(frozen=True)
class GameProfile:
    """Complete HUD and launch specification for a fighting game."""

    name: str
    display_name: str
    window_title: str
    steam_app_id: str
    p1_health: BarSpec
    p2_health: BarSpec
    p1_meter: BarSpec | None = None
    p2_meter: BarSpec | None = None
    p1_def_meter: BarSpec | None = None
    p2_def_meter: BarSpec | None = None
    timer_roi: NormalizedROI | None = None
    center_banner_roi: NormalizedROI | None = None
