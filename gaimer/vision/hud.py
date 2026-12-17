"""Fast OpenCV HUD parser for health bars, meter gauges, fighter tracking, and match phase."""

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
    p1_def_meter: float = 0.0
    p2_def_meter: float = 0.0

    @property
    def is_ko(self) -> bool:
        return self.match_phase == MatchPhase.ROUND_OVER and (
            self.p1_hp <= 0.02 or self.p2_hp <= 0.02
        )


@dataclass(frozen=True)
class FighterTrackState:
    """Real-time fighter spacing, velocity, facing, and corner telemetry."""

    facing: str
    dist: float
    delta_dist: float
    p1_x: float
    p2_x: float
    in_corner: bool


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
    """Extracts `HudState` from RGB frames with anti-occlusion and KO debouncing."""

    def __init__(
        self,
        profile: GameProfile,
        min_fight_hp_sum: float = 0.04,
        ko_confirm_frames: int = 1,
        ko_hp_threshold: float = 0.02,
        occlusion_drop_threshold: float = 0.25,
        occlusion_hold_frames: int = 2,
    ) -> None:
        self.profile = profile
        self._min_fight_hp_sum = min_fight_hp_sum
        self._ko_confirm_frames = max(1, ko_confirm_frames)
        self._ko_hp_threshold = ko_hp_threshold
        self._occlusion_drop_threshold = occlusion_drop_threshold
        self._occlusion_hold_frames = max(0, occlusion_hold_frames)
        self._saw_active_bars = False
        self._ko_streak = 0
        self._last_good_p1_hp: float | None = None
        self._last_good_p2_hp: float | None = None
        self._p1_occl_streak = 0
        self._p2_occl_streak = 0

    def reset(self) -> None:
        self._saw_active_bars = False
        self._ko_streak = 0
        self._last_good_p1_hp = None
        self._last_good_p2_hp = None
        self._p1_occl_streak = 0
        self._p2_occl_streak = 0

    def _filter_hp_occlusion(
        self,
        raw_hp: float,
        last_good: float | None,
        streak: int,
    ) -> tuple[float, float | None, int]:
        """Hold stable HP across 1-2 frame cinematic/particle occlusions without hiding KOs."""
        if (
            self._saw_active_bars
            and self._occlusion_hold_frames > 0
            and last_good is not None
            and raw_hp > self._ko_hp_threshold
            and (last_good - raw_hp) > self._occlusion_drop_threshold
            and streak < self._occlusion_hold_frames
        ):
            return last_good, last_good, streak + 1
        return raw_hp, raw_hp, 0

    def analyze(self, rgb_frame: np.ndarray) -> HudState:
        raw_p1_hp = measure_bar_ratio(rgb_frame, self.profile.p1_health)
        raw_p2_hp = measure_bar_ratio(rgb_frame, self.profile.p2_health)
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
        p1_def_meter = (
            measure_bar_ratio(rgb_frame, self.profile.p1_def_meter)
            if self.profile.p1_def_meter
            else 0.0
        )
        p2_def_meter = (
            measure_bar_ratio(rgb_frame, self.profile.p2_def_meter)
            if self.profile.p2_def_meter
            else 0.0
        )

        p1_hp, self._last_good_p1_hp, self._p1_occl_streak = self._filter_hp_occlusion(
            raw_p1_hp, self._last_good_p1_hp, self._p1_occl_streak
        )
        p2_hp, self._last_good_p2_hp, self._p2_occl_streak = self._filter_hp_occlusion(
            raw_p2_hp, self._last_good_p2_hp, self._p2_occl_streak
        )

        phase = self._infer_phase(p1_hp, p2_hp)
        if phase == MatchPhase.FIGHTING:
            self._last_good_p1_hp = p1_hp
            self._last_good_p2_hp = p2_hp
        elif phase == MatchPhase.MENU:
            self._last_good_p1_hp = None
            self._last_good_p2_hp = None
            self._p1_occl_streak = 0
            self._p2_occl_streak = 0

        return HudState(
            p1_hp=p1_hp,
            p2_hp=p2_hp,
            p1_meter=p1_meter,
            p2_meter=p2_meter,
            match_phase=phase,
            timestamp=time.monotonic(),
            p1_def_meter=p1_def_meter,
            p2_def_meter=p2_def_meter,
        )

    def _infer_phase(self, p1_hp: float, p2_hp: float) -> MatchPhase:
        active_min = max(0.01, self._ko_hp_threshold + 0.004)
        if p1_hp > active_min and p2_hp > active_min:
            self._saw_active_bars = True
            self._ko_streak = 0
            return MatchPhase.FIGHTING
        if (
            self._saw_active_bars
            and (p1_hp <= self._ko_hp_threshold or p2_hp <= self._ko_hp_threshold)
        ) or (
            max(p1_hp, p2_hp) > 0.10
            and min(p1_hp, p2_hp) <= (self._ko_hp_threshold + 0.005)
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


class FighterTracker:
    """Stateful <1ms visual tracker combining motion, fighter colors, and facing hysteresis."""

    def __init__(
        self,
        initial_facing: str = "right",
        default_dist: float = 0.28,
        facing_confirm_frames: int = 2,
    ) -> None:
        self.facing: str = initial_facing if initial_facing in {"right", "left"} else "right"
        self.dist: float = default_dist
        self._default_dist = default_dist
        self._facing_confirm_frames = max(1, facing_confirm_frames)
        self._pending_facing: str | None = None
        self._pending_streak: int = 0
        self._prev_gray: np.ndarray | None = None
        self.p1_x: float = 0.35
        self.p2_x: float = 0.65

    def reset(self, facing: str | None = None) -> None:
        if facing in {"right", "left"}:
            self.facing = facing
        self.dist = self._default_dist
        self._pending_facing = None
        self._pending_streak = 0
        self._prev_gray = None
        self.p1_x = 0.35
        self.p2_x = 0.65

    def set_facing(self, facing: str) -> None:
        if facing in {"right", "left"}:
            self.facing = facing
            self._pending_facing = None
            self._pending_streak = 0

    def update(self, rgb_frame: np.ndarray) -> FighterTrackState:
        h, w = rgb_frame.shape[:2]
        if h < 40 or w < 40:
            return FighterTrackState(
                facing=self.facing,
                dist=self.dist,
                delta_dist=0.0,
                p1_x=self.p1_x,
                p2_x=self.p2_x,
                in_corner=self.p1_x < 0.14 or self.p1_x > 0.86,
            )

        # Wide fighter band (0.24..0.80) captures jumping fighters while skipping top HUD & bottom meters
        crop = rgb_frame[int(h * 0.24) : int(h * 0.80), int(w * 0.04) : int(w * 0.96)]
        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
        cw = crop.shape[1]

        yellow = (
            (hsv[:, :, 0] >= 12)
            & (hsv[:, :, 0] <= 32)
            & (hsv[:, :, 1] >= 75)
            & (hsv[:, :, 2] >= 65)
        )
        blue = (
            (hsv[:, :, 0] >= 92)
            & (hsv[:, :, 0] <= 128)
            & (hsv[:, :, 1] >= 60)
            & (hsv[:, :, 2] >= 55)
        )

        # Temporal motion energy suppresses static ropes, candles, and pillars on stages
        motion_col: np.ndarray | None = None
        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            diff = np.abs(gray - self._prev_gray)
            motion_col = np.where(diff > 10.0, 1.0, 0.0).mean(axis=0).astype(np.float32)
        self._prev_gray = gray

        edges = np.abs(np.diff(gray, axis=1)).mean(axis=0)
        kernel = np.ones(45, dtype=np.float32) / 45.0
        smooth_edges = np.convolve(edges, kernel, mode="same")
        mask_radius = max(1, int(0.13 * cw))

        # Prefer moving yellow pixels when frame motion exists; fallback to yellow alone when still
        yellow_col = yellow.sum(axis=0).astype(np.float32)
        if motion_col is not None and float(motion_col.max()) > 0.03:
            active_yellow = yellow_col * (0.35 + 3.0 * motion_col)
        else:
            active_yellow = yellow_col

        p1_rel: float | None = None
        p2_rel: float | None = None
        desired_facing = self.facing

        total_yellow = int(yellow.sum())
        xs = np.where(yellow_col > 4)[0]
        if total_yellow >= 180 and len(xs) > 0:
            weights = active_yellow[xs]
            if float(weights.sum()) > 0.0:
                p1_rel = float(np.average(xs, weights=weights) / max(1, cw - 1))
            else:
                p1_rel = float(xs.mean() / max(1, cw - 1))

            left_y = int(yellow[:, : cw // 2].sum())
            right_y = int(yellow[:, cw // 2 :].sum())
            if left_y >= right_y * 1.9 and p1_rel < 0.45:
                desired_facing = "right"
            elif right_y >= left_y * 1.9 and p1_rel > 0.55:
                desired_facing = "left"

            # Locate P2 using Sub-Zero blue signature first if clear, else motion/edge peak away from P1
            blue_col = blue.sum(axis=0).astype(np.float32)
            p1_col = int(p1_rel * max(1, cw - 1))
            blue_col[max(0, p1_col - mask_radius) : min(cw, p1_col + mask_radius)] = 0.0
            if int(blue_col.sum()) >= 180:
                bxs = np.where(blue_col > 4)[0]
                if len(bxs) > 0:
                    p2_rel = float(np.average(bxs, weights=blue_col[bxs]) / max(1, cw - 1))

            if p2_rel is None:
                search_signal = (
                    (motion_col[:-1] * 25.0 + edges * 0.4)
                    if (motion_col is not None and float(motion_col.max()) > 0.03)
                    else edges
                ).copy()
                search_signal[
                    max(0, p1_col - mask_radius) : min(len(search_signal), p1_col + mask_radius)
                ] = 0.0
                smooth_other = np.convolve(search_signal, kernel, mode="same")
                if len(smooth_other) > 0 and float(smooth_other.max()) > 0.5:
                    p2_rel = float(np.argmax(smooth_other)) / float(max(1, cw - 1))

            if p2_rel is not None and abs(p1_rel - p2_rel) >= 0.10:
                desired_facing = "right" if p1_rel < p2_rel else "left"
        else:
            # Dual-silhouette fallback (motion-weighted when moving, edges when static)
            sig = (
                (motion_col[:-1] * 25.0 + smooth_edges * 0.4)
                if (motion_col is not None and float(motion_col.max()) > 0.04)
                else smooth_edges
            )
            if len(sig) > 0:
                peak1_col = int(np.argmax(sig))
                peak1_val = float(sig[peak1_col])
                if peak1_val > 1.0:
                    masked = sig.copy()
                    masked[
                        max(0, peak1_col - mask_radius) : min(len(masked), peak1_col + mask_radius)
                    ] = 0.0
                    smooth2 = np.convolve(masked, kernel, mode="same")
                    peak2_col = int(np.argmax(smooth2))
                    peak2_val = float(smooth2[peak2_col]) if len(smooth2) else 0.0
                    if peak2_val >= 0.35 * peak1_val:
                        c1 = peak1_col / float(max(1, cw - 1))
                        c2 = peak2_col / float(max(1, cw - 1))
                        p1_rel, p2_rel = (c1, c2) if abs(c1 - self.p1_x) <= abs(c2 - self.p1_x) else (c2, c1)

        # Hysteresis prevents 1-frame facing ping-pongs from background flashes
        if desired_facing != self.facing:
            if self._pending_facing == desired_facing:
                self._pending_streak += 1
            else:
                self._pending_facing = desired_facing
                self._pending_streak = 1
            if self._pending_streak >= self._facing_confirm_frames:
                self.facing = desired_facing
                self._pending_facing = None
                self._pending_streak = 0
        else:
            self._pending_facing = None
            self._pending_streak = 0

        prev_dist = self.dist
        if p1_rel is not None and p2_rel is not None:
            raw_dist = float(max(0.05, min(0.85, abs(p1_rel - p2_rel))))
            # Smooth noisy jumps while tracking fast dashes cleanly
            self.dist = round(0.70 * raw_dist + 0.30 * prev_dist, 4)
            self.p1_x = p1_rel
            self.p2_x = p2_rel
        delta_dist = self.dist - prev_dist

        return FighterTrackState(
            facing=self.facing,
            dist=float(self.dist),
            delta_dist=float(delta_dist),
            p1_x=float(self.p1_x),
            p2_x=float(self.p2_x),
            in_corner=self.p1_x < 0.14 or self.p1_x > 0.86,
        )


def estimate_fighter_positions(
    rgb_frame: np.ndarray,
    current_facing: str = "right",
    default_dist: float = 0.28,
) -> tuple[str, float]:
    """Stateless single-frame `(facing, normalized_distance)` estimator in <1ms."""
    tracker = FighterTracker(
        initial_facing=current_facing,
        default_dist=default_dist,
        facing_confirm_frames=1,
    )
    state = tracker.update(rgb_frame)
    return state.facing, state.dist


def detect_p1_facing_by_color(
    rgb_frame: np.ndarray,
    current_facing: str = "right",
) -> str:
    """Estimate P1 Scorpion facing direction ('right' if on left, 'left' if on right) in <1ms."""
    facing, _ = estimate_fighter_positions(rgb_frame, current_facing=current_facing)
    return facing
