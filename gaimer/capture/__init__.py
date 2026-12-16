"""Screen capture backends."""

from gaimer.capture.base import CaptureRegion, ScreenCapture
from gaimer.capture.factory import create_capture
from gaimer.capture.mock_backend import MockCapture

__all__ = ["CaptureRegion", "MockCapture", "ScreenCapture", "create_capture"]
