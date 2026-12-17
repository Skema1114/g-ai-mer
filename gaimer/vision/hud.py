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
        return self.match_phase == MatchPhase.ROUND_OVER and (
            self.p1_hp <= 0.02 or self.p2_hp <= 0.02
        )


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

    def __init__(
        self,
        profile: GameProfile,
        min_fight_hp_sum: float = 0.04,
        ko_confirm_frames: int = 1,
        ko_hp_threshold: float = 0.02,
    ) -> None:
        self.profile = profile
        self._min_fight_hp_sum = min_fight_hp_sum
        self._ko_confirm_frames = max(1, ko_confirm_frames)
        self._ko_hp_threshold = ko_hp_threshold
        self._saw_active_bars = False
        self._ko_streak = 0

    def reset(self) -> None:
        self._saw_active_bars = False
        self._ko_streak = 0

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
        active_min = max(0.01, self._ko_hp_threshold + 0.004)
        if p1_hp > active_min and p2_hp > active_min:
            self._saw_active_bars = True
            self._ko_streak = 0
            return MatchPhase.FIGHTING
        if (self._saw_active_bars and (p1_hp <= self._ko_hp_threshold or p2_hp <= self._ko_hp_threshold)) or (
            max(p1_hp, p2_hp) > 0.10 and min(p1_hp, p2_hp) <= (self._ko_hp_threshold + 0.005)
        ):
            self._ko_streak += 1
            if self._ko_streak >= self._ko_confirm_frames:
                return MatchPhase.ROUND_OVER
            # Debounce transient 1-3 frame HUD flickers (Krushing Blow, Throw, camera cut)
            return MatchPhase.UNKNOWN
        self._ko_streak = 0
        if (p1_hp + p2_hp) < self._min_fight_hp_sum:
            return MatchPhase.MENU
        return MatchPhase.UNKNOWN


def estimate_fighter_positions(
    rgb_frame: np.ndarray,
    current_facing: str = "right",
    default_dist: float = 0.28,
) -> tuple[str, float]:
    """Estimate `(facing, normalized_distance)` in <1ms from arena pixels."""
    h, w = rgb_frame.shape[:2]
    if h < 40 or w < 40:
        return current_facing, default_dist
    crop = rgb_frame[int(h * 0.42) : int(h * 0.72), int(w * 0.04) : int(w * 0.96)]
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    # Torso crop avoids bottom-stage candles while capturing Scorpion's darker gold trims
    yellow = (
        (hsv[:, :, 0] >= 12)
        & (hsv[:, :, 0] <= 32)
        & (hsv[:, :, 1] >= 75)
        & (hsv[:, :, 2] >= 65)
    )
    cw = yellow.shape[1]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    edges = np.abs(np.diff(gray, axis=1)).mean(axis=0)
    kernel = np.ones(45, dtype=np.float32) / 45.0
    smooth_full = np.convolve(edges, kernel, mode="same")
    mask_radius = max(1, int(0.14 * cw))

    total = int(yellow.sum())
    col_sum = yellow.sum(axis=0)
    xs = np.where(col_sum > 4)[0]
    if total >= 200 and len(xs) > 0:
        left_y = int(yellow[:, : cw // 2].sum())
        right_y = int(yellow[:, cw // 2 :].sum())
        p1_rel = float(xs.mean() / cw)
        facing = current_facing
        if left_y >= right_y * 1.9 and p1_rel < 0.45:
            facing = "right"
        elif right_y >= left_y * 1.9 and p1_rel > 0.55:
            facing = "left"

        p1_col = int(p1_rel * max(1, cw - 1))
        edges_masked = edges.copy()
        edges_masked[max(0, p1_col - mask_radius) : min(len(edges_masked), p1_col + mask_radius)] = 0.0
        smooth_other = np.convolve(edges_masked, kernel, mode="same")
        p2_rel = float(np.argmax(smooth_other)) / float(max(1, cw - 1))
        dist = abs(p1_rel - p2_rel)
        return facing, float(max(0.05, min(0.85, dist)))

    # Edge-silhouette fallback: keep real two-fighter spacing even if gold armor is briefly occluded
    peak1_col = int(np.argmax(smooth_full))
    peak1_val = float(smooth_full[peak1_col]) if len(smooth_full) else 0.0
    if peak1_val <= 1.0:
        return current_facing, default_dist
    edges_masked = edges.copy()
    edges_masked[max(0, peak1_col - mask_radius) : min(len(edges_masked), peak1_col + mask_radius)] = 0.0
    smooth2 = np.convolve(edges_masked, kernel, mode="same")
    peak2_col = int(np.argmax(smooth2))
    peak2_val = float(smooth2[peak2_col]) if len(smooth2) else 0.0
    if peak2_val < 0.35 * peak1_val:
        return current_facing, default_dist
    dist = abs(peak1_col - peak2_col) / float(max(1, cw - 1))
    return current_facing, float(max(0.05, min(0.85, dist)))


def detect_p1_facing_by_color(
    rgb_frame: np.ndarray,
    current_facing: str = "right",
) -> str:
    """Estimate P1 Scorpion facing direction ('right' if on left, 'left' if on right) in <1ms."""
    facing, _ = estimate_fighter_positions(rgb_frame, current_facing=current_facing)
    return facing
