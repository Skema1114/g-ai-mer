"""Ollama tactical coach, curriculum manager, and Steam launcher."""

from gaimer.orchestrator.coach import (
    CoachAdvice,
    CurriculumManager,
    OllamaTacticalCoach,
)
from gaimer.orchestrator.ollama_client import OllamaClient, encode_rgb_png_base64
from gaimer.orchestrator.opponent import OpponentTracker
from gaimer.orchestrator.steam_launcher import MenuNavigator, launch_steam_game

__all__ = [
    "CoachAdvice",
    "CurriculumManager",
    "MenuNavigator",
    "OllamaClient",
    "OllamaTacticalCoach",
    "OpponentTracker",
    "encode_rgb_png_base64",
    "launch_steam_game",
]