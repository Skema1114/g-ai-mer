"""Steam game launcher and Ollama-assisted menu navigation helpers."""

from __future__ import annotations

import subprocess
import sys

import numpy as np

from gaimer.input.base import InputController
from gaimer.orchestrator.ollama_client import OllamaClient


def launch_steam_game(app_id: str) -> None:
    """Launch a Steam game by App ID via OS URI handler (MK11 = 976310)."""
    if not app_id:
        raise ValueError("steam_app_id cannot be empty.")
    uri = f"steam://rungameid/{app_id}"
    if sys.platform == "win32":
        import os

        os.startfile(uri)  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["xdg-open", uri], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


class MenuNavigator:
    """Uses an Ollama vision model to inspect non-fight screens and press menu keys."""

    _SYSTEM = (
        "You inspect a Mortal Kombat 11 screenshot (English or Portuguese menus like "
        "REPETIR/CONTINUAR or PAUSADO/RETOMAR/LISTA DE GOLPES) and decide ONE menu navigation action. "
        'Reply strictly in JSON: {"screen": "<fight|paused|rematch|character_select|main_menu|loading>", '
        '"button": "<none|fk|bk|up|down|left|right|start>"}. '
        "Use 'start' to unpause PAUSADO/RETOMAR, 'bk' (B/Circle) to exit submenus like LISTA DE GOLPES, "
        "'fk' (A/X) to confirm REPETIR/CONTINUAR, 'none' if already fighting or loading."
    )

    def __init__(self, client: OllamaClient, vision_model: str, controller: InputController) -> None:
        self.client = client
        self.vision_model = vision_model
        self.controller = controller

    def step_menu(self, rgb_frame: np.ndarray) -> str:
        """Analyze the screen and execute at most one menu button press. Returns screen type."""
        data = self.client.chat_json(
            model=self.vision_model,
            prompt="What screen is shown and which menu button should be pressed?",
            system=self._SYSTEM,
            rgb_image=rgb_frame,
        )
        screen = str(data.get("screen", "loading")).lower().strip()
        button = str(data.get("button", "none")).lower().strip()
        if button in {"fk", "bk", "up", "down", "left", "right", "start"}:
            self.controller.press_raw((button,), duration_ms=90)
        return screen
