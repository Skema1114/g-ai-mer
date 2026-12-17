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
    transport = _mock_ollama_transport(
        {"p1_side": "right", "stance": "defensive", "reason": "low health"}
    )
    client = OllamaClient(transport=transport)
    cfg = OllamaConfig(enabled=True, coach_interval_sec=0.0)
    coach = OllamaTacticalCoach(cfg=cfg, client=client)

    hud = HudState(0.20, 0.85, 0.5, 0.2, MatchPhase.FIGHTING, 1.0)
    advice = coach.evaluate_sync(hud=hud, win_rate=0.35)
    assert advice.stance == "defensive"
    assert advice.p1_side == "right"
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


def test_ollama_client_retries_without_think_on_400() -> None:
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        if "think" in payload:
            return httpx.Response(400, json={"error": "unknown field think"})
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": '{"stance": "zoner", "reason": "ok"}'}},
        )

    client = OllamaClient(transport=httpx.MockTransport(handler))
    res = client.chat_json(model="qwen2.5:7b", prompt="test")
    assert res["stance"] == "zoner"
    assert len(seen_payloads) == 2
    assert "think" in seen_payloads[0]
    assert "think" not in seen_payloads[1]


def test_coach_falls_back_to_text_model_when_vision_model_fails() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        if payload["model"] == "missing-vision":
            return httpx.Response(404, json={"error": "model not found"})
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": '{"stance": "defensive", "reason": "text fallback"}',
                }
            },
        )

    client = OllamaClient(transport=httpx.MockTransport(handler))
    cfg = OllamaConfig(
        enabled=True,
        vision_model="missing-vision",
        text_model="qwen2.5:7b",
        coach_interval_sec=0.0,
    )
    coach = OllamaTacticalCoach(cfg=cfg, client=client)
    hud = HudState(0.30, 0.80, 0.5, 0.2, MatchPhase.FIGHTING, 1.0)
    advice = coach.evaluate_sync(
        hud=hud,
        win_rate=0.40,
        rgb_frame=np.zeros((60, 80, 3), dtype=np.uint8),
    )
    assert advice.stance == "defensive"
    assert advice.reason == "text fallback"


def test_strategy_bias_vector_favors_finishers_in_finish_him() -> None:
    from gaimer.input import FightAction
    from gaimer.orchestrator.coach import get_strategy_bias_vector

    bias_low = get_strategy_bias_vector("finish_him", len(FightAction), p1_hp=0.25, p1_meter=0.5)
    assert bias_low.shape == (len(FightAction),)
    assert bias_low[int(FightAction.FATAL_BLOW)] > bias_low[int(FightAction.IDLE)]
    assert bias_low[int(FightAction.SPEAR_AMP_COMBO)] > 0.0

    bias_high_hp = get_strategy_bias_vector("rushdown", len(FightAction), p1_hp=0.90, p1_meter=0.0)
    assert bias_high_hp[int(FightAction.FATAL_BLOW)] < 0.0


def test_opponent_tracker_diagnoses_blocking_and_punished_moves(tmp_path) -> None:
    from gaimer.input import FightAction
    from gaimer.orchestrator import OpponentTracker

    tracker = OpponentTracker(num_actions=len(FightAction))
    # Opponent anti-airs JUMPKICK_COMBO and blocks COMBO_F34, while THROW and LOW_MIXUP connect
    for _ in range(4):
        tracker.record(int(FightAction.JUMPKICK_COMBO), dmg_dealt=0.0, dmg_taken=0.12)
        tracker.record(int(FightAction.COMBO_F34), dmg_dealt=0.0, dmg_taken=0.0)
    for _ in range(2):
        tracker.record(int(FightAction.THROW), dmg_dealt=0.14, dmg_taken=0.0)
        tracker.record(int(FightAction.LOW_MIXUP), dmg_dealt=0.10, dmg_taken=0.0)

    assert tracker.opp_block_rate > 0.6
    top_names = [item[0] for item in tracker.top_moves(3)]
    worst_names = [item[0] for item in tracker.punished_moves(2)]
    assert "THROW" in top_names
    assert "JUMPKICK_COMBO" in worst_names
    assert "OppBlockRate=" in tracker.coach_summary()

    report_path = tmp_path / "opponent_study.json"
    tracker.save_report(report_path)
    assert report_path.exists()

    tracker.record(int(FightAction.BLOCK_LOW), dmg_dealt=0.0, dmg_taken=0.25)
    tracker.record(int(FightAction.BLOCK_LOW), dmg_dealt=0.0, dmg_taken=0.25)
    assert "BLOCK_LOW" not in [item[0] for item in tracker.punished_moves(5)]
    text = tracker.format_study_report(["Round #1 (DERROTA, 12 steps)"])
    assert "RESUMO DA SESSAO PARA ESTUDO" in text


def test_menu_recovery_cycles_start_circle_and_confirm() -> None:
    from gaimer.input.dry_run import DryRunInputController
    from gaimer.orchestrator.loop import _recover_from_menu
    from gaimer.orchestrator.steam_launcher import MenuNavigator

    ctrl = DryRunInputController()
    nav = MenuNavigator(client=None, vision_model="none", controller=ctrl)  # type: ignore[arg-type]
    # Streak values cycling start (4 % 4 == 0), bk/Circle (5 % 4 == 1), confirm (7 % 4 == 3)
    _recover_from_menu(ctrl, nav, frame=None, streak=4, ollama_enabled=False)
    _recover_from_menu(ctrl, nav, frame=None, streak=5, ollama_enabled=False)
    _recover_from_menu(ctrl, nav, frame=None, streak=7, ollama_enabled=False)
    pressed = [ev.buttons[0] for ev in ctrl.history if ev.kind == "press"]
    assert pressed == ["start", "bk", "fk"]
