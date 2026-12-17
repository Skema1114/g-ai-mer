"""Abstract screen capture protocol and shared region types."""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass

if sys.version_info >= (3, 11):
    from typing import Self
else:
    from typing_extensions import Self

import numpy as np


@dataclass(frozen=True)
class CaptureRegion:
    """Pixel bounding box on screen."""

    left: int
    top: int
    width: int
    height: int

    def as_mss_dict(self) -> dict[str, int]:
        return {
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
        }

    def as_xyxy(self) -> tuple[int, int, int, int]:
        return (self.left, self.top, self.left + self.width, self.top + self.height)


class ScreenCapture(ABC):
    """Base interface for screen/window frame providers returning RGB uint8 arrays."""

    @abstractmethod
    def grab(self) -> np.ndarray:
        """Capture and return an RGB uint8 frame of shape (H, W, 3)."""

    def close(self) -> None:
        """Release any underlying OS capture handles."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
