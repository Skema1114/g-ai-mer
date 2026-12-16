"""Frame preprocessing and temporal frame stacking for RL observations."""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np


class FrameStacker:
    """Resizes RGB frames to grayscale and maintains a rolling stack of `num_frames`."""

    def __init__(self, width: int = 160, height: int = 90, num_frames: int = 4) -> None:
        self.width = width
        self.height = height
        self.num_frames = num_frames
        self._frames: deque[np.ndarray] = deque(maxlen=num_frames)

    def _preprocess(self, rgb_frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return resized.astype(np.uint8)

    def reset(self, initial_rgb_frame: np.ndarray) -> np.ndarray:
        processed = self._preprocess(initial_rgb_frame)
        self._frames.clear()
        for _ in range(self.num_frames):
            self._frames.append(processed)
        return self.observation()

    def push(self, rgb_frame: np.ndarray) -> np.ndarray:
        processed = self._preprocess(rgb_frame)
        if not self._frames:
            return self.reset(rgb_frame)
        self._frames.append(processed)
        return self.observation()

    def observation(self) -> np.ndarray:
        """Return stacked observation array of shape (num_frames, height, width), uint8."""
        return np.stack(self._frames, axis=0)
