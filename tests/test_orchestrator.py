"""Tests for OllamaClient, OllamaTacticalCoach, CurriculumManager, and MenuNavigator."""

from __future__ import annotations

import json

import httpx
import numpy as np

from gaimer.config import OllamaConfig
from gaimer.input import DryRunInputController
from gaimer.orchestrator import (
    CurriculumManager,
    MenuNavigator,
    OllamaClient,
    OllamaTacticalCoach,
)
from gaimer.vision import HudState, MatchPhase


def _mock_ollama_transport(response_json: dict) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5vl:7b"}]})
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={"message": {"role": "assistant", "content": json.dumps(response_json)}},
            )
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def test_ollama_client_lists_models_and_parses_json() -> None:
    transport = _mock_ollama_transport({"stance": "aggressive", "reason": "P2 is low on HP"})
    client = OllamaClient(transport=transport)

    assert client.is_available()
    assert client.list_models() == ["qwen2.5vl:7b"]

    frame = np.zeros((120, 200, 3), dtype=np.uint8)
    data = client.chat_json(model="qwen2.5vl:7b", prompt="analyze", rgb_image=frame)
    assert data["stance"] == "aggressive"


def test_tactical_coach_updates_stance_from_mocked_ollama() -> None:
    transport = _mock_ollama_transport({"stance": "defensive", "reason": "low health"})
    client = OllamaClient(transport=transport)
    cfg = OllamaConfig(enabled=True, coach_interval_sec=0.0)
    coach = OllamaTacticalCoach(cfg=cfg, client=client)

    hud = HudState(0.20, 0.85, 0.5, 0.2, MatchPhase.FIGHTING, 1.0)
    advice = coach.evaluate_sync(hud=hud, win_rate=0.35)
    assert advice.stance == "defensive"
    assert "low health" in advice.reason


def test_menu_navigator_presses_confirm_button() -> None:
    transport = _mock_ollama_transport({"screen": "rematch", "button": "fk"})
    client = OllamaClient(transport=transport)
    ctrl = DryRunInputController()
    nav = MenuNavigator(client=client, vision_model="qwen2.5vl:7b", controller=ctrl)

    screen = nav.step_menu(np.zeros((100, 160, 3), dtype=np.uint8))
    assert screen == "rematch"
    assert [ev.buttons for ev in ctrl.history] == [("fk",)]


def test_curriculum_manager_promotes_difficulty_on_high_win_rate() -> None:
    cm = CurriculumManager(initial="easy", window=4, promote_win_rate=0.75)
    assert cm.difficulty == "easy"

    for _ in range(3):
        assert cm.record_match(True) is None
    promoted = cm.record_match(True)
    assert promoted == "medium"
    assert cm.difficulty == "medium"
