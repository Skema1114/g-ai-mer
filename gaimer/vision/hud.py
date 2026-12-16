"""Fast OpenCV HUD parser for health bars, meter gauges, and match phase."""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np

from gaimer.profiles.schema import BarSpec, GameProfile


class MatchPhase(str, Enum):
    """Coarse match lifecycle inferred from HUD visibility and bar states."""

    UNKNOWN = "unknown"
    MENU = "menu"
    FIGHTING = "fighting"
    ROUND_OVER = "round_over"


@dataclass(frozen=True)
class HudState:
    """Structured telemetry extracted from a single game frame."""

    p1_hp: float
    p2_hp: float
    p1_meter: float
    p2_meter: float
    match_phase: MatchPhase
    timestamp: float

    @property
    def is_ko(self) -> bool:
        return self.p1_hp <= 0.01 or self.p2_hp <= 0.01


def compute_bar_mask(rgb_frame: np.ndarray, spec: BarSpec) -> np.ndarray:
    """Compute binary uint8 HSV mask for a HUD bar ROI."""
    patch = spec.roi.crop(rgb_frame)
    if patch.size == 0:
        return np.zeros((0, 0), dtype=np.uint8)

    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    lower = np.array(spec.hsv_lower, dtype=np.uint8)
    upper = np.array(spec.hsv_upper, dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    if spec.hsv_lower_alt is not None and spec.hsv_upper_alt is not None:
        lower_alt = np.array(spec.hsv_lower_alt, dtype=np.uint8)
        upper_alt = np.array(spec.hsv_upper_alt, dtype=np.uint8)
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower_alt, upper_alt))
    return mask


def measure_bar_ratio(rgb_frame: np.ndarray, spec: BarSpec) -> float:
    """Measure fill ratio [0.0, 1.0] of a colored HUD bar inside an RGB frame."""
    mask = compute_bar_mask(rgb_frame, spec)
    if mask.size == 0:
        return 0.0

    if spec.fill_mode == "area":
        return float(np.count_nonzero(mask)) / float(mask.size)

    # Column-wise fill handles vertical slashes/borders cleanly
    col_fill = (mask > 0).mean(axis=0)
    filled_cols = (col_fill >= spec.column_threshold).sum()
    return float(filled_cols) / float(mask.shape[1])


class HudAnalyzer:
    """Extracts `HudState` from RGB frames according to a `GameProfile`."""

    def __init__(self, profile: GameProfile, min_fight_hp_sum: float = 0.04) -> None:
        self.profile = profile
        self._min_fight_hp_sum = min_fight_hp_sum
        self._saw_active_bars = False

    def reset(self) -> None:
        self._saw_active_bars = False

    def analyze(self, rgb_frame: np.ndarray) -> HudState:
        p1_hp = measure_bar_ratio(rgb_frame, self.profile.p1_health)
        p2_hp = measure_bar_ratio(rgb_frame, self.profile.p2_health)
        p1_meter = (
            measure_bar_ratio(rgb_frame, self.profile.p1_meter)
            if self.profile.p1_meter
            else 0.0
        )
        p2_meter = (
            measure_bar_ratio(rgb_frame, self.profile.p2_meter)
            if self.profile.p2_meter
            else 0.0
        )

        phase = self._infer_phase(p1_hp, p2_hp)
        return HudState(
            p1_hp=p1_hp,
            p2_hp=p2_hp,
            p1_meter=p1_meter,
            p2_meter=p2_meter,
            match_phase=phase,
            timestamp=time.monotonic(),
        )

    def _infer_phase(self, p1_hp: float, p2_hp: float) -> MatchPhase:
        if p1_hp > 0.05 and p2_hp > 0.05:
            self._saw_active_bars = True
            return MatchPhase.FIGHTING
        if self._saw_active_bars and (p1_hp <= 0.02 or p2_hp <= 0.02):
            return MatchPhase.ROUND_OVER
        if (p1_hp + p2_hp) < self._min_fight_hp_sum:
            return MatchPhase.MENU
        return MatchPhase.UNKNOWN
