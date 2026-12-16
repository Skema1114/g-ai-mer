"""Live autonomous game loop combining fast RL inference with async Ollama coaching."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import httpx

from gaimer.capture import create_capture
from gaimer.config import GaimerConfig
from gaimer.env import FightingGameEnv
from gaimer.input import create_input
from gaimer.orchestrator.coach import OllamaTacticalCoach
from gaimer.orchestrator.ollama_client import OllamaClient
from gaimer.orchestrator.steam_launcher import MenuNavigator, launch_steam_game
from gaimer.safety import SafetyGuard
from gaimer.training.networks import load_checkpoint, resolve_device
from gaimer.vision import MatchPhase

logger = logging.getLogger(__name__)


def run_live_agent(
    cfg: GaimerConfig,
    checkpoint_path: str | Path,
    max_steps: int = 3000,
    launch_game: bool = False,
    deterministic: bool = True,
) -> dict[str, int | float | str]:
    """Run a trained FighterActorCritic agent against the configured PC game."""
    SafetyGuard().assert_safe()

    if launch_game and cfg.steam_app_id:
        launch_steam_game(cfg.steam_app_id)
        time.sleep(8.0)

    device = resolve_device(cfg.training.device)
    model, _ = load_checkpoint(checkpoint_path, device=device)
    model.eval()

    capture = create_capture(cfg.capture)
    controller = create_input(cfg.input)
    env = FightingGameEnv(cfg=cfg, capture=capture, controller=controller)

    ollama_client = OllamaClient(base_url=cfg.ollama.base_url, timeout_sec=cfg.ollama.timeout_sec)
    coach = OllamaTacticalCoach(cfg=cfg.ollama, client=ollama_client)
    navigator = MenuNavigator(
        client=ollama_client,
        vision_model=cfg.ollama.vision_model,
        controller=controller,
    )

    wins = 0
    matches = 0
    steps_run = 0

    try:
        obs, info = env.reset()
        for _ in range(max_steps):
            hud = info["hud"]
            frame = env.render()

            if hud.match_phase == MatchPhase.MENU and cfg.ollama.enabled and frame is not None:
                try:
                    navigator.step_menu(frame)
                except (httpx.HTTPError, ValueError) as exc:
                    logger.debug("Menu navigator step skipped: %s", exc)
                time.sleep(0.6)
                obs, info = env.reset()
                continue

            if cfg.ollama.enabled:
                win_rate = (wins / matches) if matches > 0 else 0.5
                coach.request_async(hud=hud, win_rate=win_rate, rgb_frame=frame)
                env.reward_calc.set_stance(coach.latest_advice.stance)

            action, _, _ = model.act(
                obs,
                device=device,
                telemetry=info.get("telemetry"),
                deterministic=deterministic,
            )
            obs, _, terminated, truncated, info = env.step(action)
            steps_run += 1

            if terminated or truncated:
                matches += 1
                end_hud = info["hud"]
                if end_hud.p2_hp <= end_hud.p1_hp:
                    wins += 1
                obs, info = env.reset()
    finally:
        env.close()

    return {
        "steps": steps_run,
        "matches": matches,
        "wins": wins,
        "stance": coach.latest_advice.stance,
    }
