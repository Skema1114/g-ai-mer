"""Live autonomous game loop combining fast RL inference with async Ollama coaching."""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np
import torch
from PIL import Image

from gaimer.capture import create_capture
from gaimer.config import GaimerConfig
from gaimer.env.fighting_env import TELEMETRY_DIM, FightingGameEnv
from gaimer.env.reward import OFFENSIVE_ACTIONS, PASSIVE_ACTIONS
from gaimer.input import FightAction, create_input
from gaimer.orchestrator.coach import OllamaTacticalCoach, get_strategy_bias_vector
from gaimer.orchestrator.ollama_client import OllamaClient
from gaimer.orchestrator.opponent import OpponentTracker
from gaimer.orchestrator.steam_launcher import MenuNavigator, launch_steam_game
from gaimer.safety import SafetyGuard
from gaimer.training.networks import load_checkpoint, resolve_device, save_checkpoint
from gaimer.training.ppo import _RolloutBuffer, run_ppo_update
from gaimer.vision import (
    FighterTrackState,
    MatchPhase,
    render_calibration_overlay,
)

logger = logging.getLogger(__name__)

_ANTI_STALL_ATTACKS: tuple[FightAction, ...] = (
    FightAction.DASH_FORWARD,
    FightAction.COMBO_112,
    FightAction.LOW_MIXUP,
    FightAction.COMBO_B14,
    FightAction.THROW,
    FightAction.COMBO_F34,
    FightAction.OVERHEAD_STRIKE,
    FightAction.SWEEP,
)


def _save_overlay_png_async(frame: np.ndarray, env: FightingGameEnv, out_path: Path) -> None:
    frame_copy = frame.copy()
    profile = env.profile

    def _worker() -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        overlay = render_calibration_overlay(frame_copy, profile)
        Image.fromarray(overlay, mode="RGB").save(out_path)

    threading.Thread(target=_worker, daemon=True, name="gaimer-save-overlay").start()


def _send_escape_key() -> None:
    """Press Esc on Windows to dismiss accidental pause overlays safely."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        user32 = ctypes.windll.user32
        user32.keybd_event(0x1B, 0x01, 0, 0)
        time.sleep(0.06)
        user32.keybd_event(0x1B, 0x01, 2, 0)
    except OSError:
        logger.debug("Escape key synthesis failed.")


def _recover_from_menu(
    controller,
    navigator: MenuNavigator,
    frame: np.ndarray | None,
    streak: int,
    ollama_enabled: bool,
) -> None:
    """Escape pause screens or post-match menus via vision + Start/Circle(B)/Esc cycle."""
    controller.release_all()
    if ollama_enabled and frame is not None and streak in {1, 2, 5, 9}:
        try:
            navigator.step_menu(frame)
            return
        except (httpx.HTTPError, ValueError) as exc:
            logger.debug("Menu navigator step skipped: %s", exc)
    phase_btn = ("start", "bk", "esc", "fk")[streak % 4]
    if phase_btn == "esc":
        _send_escape_key()
    else:
        controller.press_raw((phase_btn,), duration_ms=90)


def _apply_distance_bias(bias_vec: np.ndarray, dist: float, guard_break: bool = False) -> None:
    """Guide move selection by real-time fighter spacing and guard-break pressure."""
    n = bias_vec.shape[0]
    for passive_id in (FightAction.IDLE, FightAction.CROUCH):
        if int(passive_id) < n:
            bias_vec[int(passive_id)] -= 5.0

    if dist > 0.34:
        # Far range: JUMPKICK_COMBO (>0.36, +136% net!) + Roll/JumpBack; cut empty JUMP_FORWARD (-73%) & HELLPORT (-62%)
        for act, val in (
            (FightAction.JUMPKICK_COMBO, 1.8 if dist > 0.36 else -1.2),
            (FightAction.HELLPORT_AMP_COMBO, -0.6 if dist > 0.56 else -3.0),
            (FightAction.JUMP_FORWARD, -1.2 if dist > 0.44 else -1.8),
            (FightAction.SPEAR_COMBO, -2.0 if dist > 0.46 else -3.2),
            (FightAction.BLOCK_HIGH, 0.1),
            (FightAction.BLOCK_LOW, 0.0 if dist > 0.38 else -0.4),
            (FightAction.ROLL_ESCAPE, -1.8),
            (FightAction.SPECIAL_PROJECTILE, -3.0),
            (FightAction.WALK_FORWARD, -3.0),
            (FightAction.DASH_FORWARD, -2.8),
            (FightAction.SPEAR_AMP_COMBO, -3.8),
            (FightAction.COMBO_F34, -3.4),
            (FightAction.BACK_PUNCH, -2.6),
            (FightAction.BACK_KICK, -2.4),
            (FightAction.WALK_BACK, -3.2),
            (FightAction.SPECIAL_COMBO, -3.5),
            (FightAction.THROW, -5.0),
            (FightAction.FRONT_PUNCH, -4.0),
            (FightAction.FRONT_KICK, -3.5),
            (FightAction.COMBO_112, -3.5),
            (FightAction.COMBO_212, -3.5),
            (FightAction.COMBO_B14, -3.4),
            (FightAction.UPPERCUT, -3.5),
            (FightAction.SWEEP, -3.5),
            (FightAction.LOW_MIXUP, -1.8),
            (FightAction.OVERHEAD_STRIKE, -2.4),
            (FightAction.JUMP_BACK, -3.0),
            (FightAction.TELEPORT_STRIKE, -2.8),
        ):
            if int(act) < n:
                bias_vec[int(act)] += val
    elif dist >= 0.21:
        # Mid range: 7f COMBO_112 (+2.0, +45%) + LOW_MIXUP (+1.5/+1.7, +160%); cut OVERHEAD (-270%), FRONT_PUNCH (-119%), SPEAR_AMP (-78%)
        for act, val in (
            (FightAction.COMBO_112, 2.0),
            (FightAction.LOW_MIXUP, 1.7 if guard_break else 1.5),
            (FightAction.OVERHEAD_STRIKE, -1.4),
            (FightAction.FRONT_PUNCH, -2.0),
            (FightAction.BLOCK_HIGH, 0.0),
            (FightAction.BLOCK_LOW, -0.4),
            (FightAction.ROLL_ESCAPE, -1.8),
            (FightAction.BACK_KICK, -2.2),
            (FightAction.FRONT_KICK, -1.6),
            (FightAction.SWEEP, -2.2),
            (FightAction.COMBO_212, -0.2),
            (FightAction.UPPERCUT, -2.4),
            (FightAction.COMBO_F34, -3.4),
            (FightAction.COMBO_B14, -3.4),
            (FightAction.JUMP_FORWARD, -1.6),
            (FightAction.DASH_FORWARD, -2.8),
            (FightAction.WALK_FORWARD, -3.0),
            (FightAction.BACK_PUNCH, -2.6),
            (FightAction.JUMPKICK_COMBO, -1.2),
            (FightAction.SPECIAL_COMBO, -3.5),
            (FightAction.HELLPORT_AMP_COMBO, -3.2),
            (FightAction.SPECIAL_PROJECTILE, -3.4),
            (FightAction.SPEAR_AMP_COMBO, -3.8),
            (FightAction.SPEAR_COMBO, -3.5),
            (FightAction.THROW, -3.0),
            (FightAction.WALK_BACK, -3.2),
            (FightAction.TELEPORT_STRIKE, -2.8),
            (FightAction.JUMP_BACK, -3.2),
        ):
            if int(act) < n:
                bias_vec[int(act)] += val
    else:
        # Point-blank: 7f COMBO_112 (+2.3) + LOW_MIXUP (+1.6, +160%) + THROW (+0.6, +25%); cut OVERHEAD (-270%) & FRONT_PUNCH (-119%)
        throw_bias = 0.6 if (guard_break and dist <= 0.16) else -1.6
        for act, val in (
            (FightAction.COMBO_112, 2.3),
            (FightAction.LOW_MIXUP, 1.6),
            (FightAction.THROW, throw_bias),
            (FightAction.OVERHEAD_STRIKE, -0.8),
            (FightAction.FRONT_PUNCH, -1.4),
            (FightAction.BLOCK_HIGH, 0.0),
            (FightAction.BLOCK_LOW, -0.4),
            (FightAction.ROLL_ESCAPE, -1.8),
            (FightAction.BACK_KICK, -2.2),
            (FightAction.FRONT_KICK, -1.6),
            (FightAction.UPPERCUT, -2.4),
            (FightAction.SWEEP, -2.2),
            (FightAction.COMBO_212, -0.2),
            (FightAction.COMBO_F34, -3.4),
            (FightAction.COMBO_B14, -3.4),
            (FightAction.BACK_PUNCH, -2.6),
            (FightAction.JUMP_FORWARD, -1.8),
            (FightAction.JUMPKICK_COMBO, -1.8),
            (FightAction.WALK_FORWARD, -3.0),
            (FightAction.SPECIAL_COMBO, -3.5),
            (FightAction.SPECIAL_PROJECTILE, -3.5),
            (FightAction.HELLPORT_AMP_COMBO, -3.2),
            (FightAction.SPEAR_AMP_COMBO, -3.8),
            (FightAction.WALK_BACK, -3.2),
            (FightAction.TELEPORT_STRIKE, -2.8),
            (FightAction.DASH_FORWARD, -2.8),
            (FightAction.SPEAR_COMBO, -3.5),
            (FightAction.JUMP_BACK, -3.2),
        ):
            if int(act) < n:
                bias_vec[int(act)] += val


def run_live_agent(
    cfg: GaimerConfig,
    checkpoint_path: str | Path,
    max_steps: int = 3000,
    launch_game: bool = False,
    deterministic: bool = False,
    anti_stall_steps: int = 4,
    max_repeat_attack: int = 2,
    online_learn: bool = True,
    online_rollout_steps: int = 128,
    log_dir: str | Path = "logs",
) -> dict[str, int | float | str]:
    """Run FighterActorCritic live with Vision tracking, GRU memory, and clean online PPO."""
    SafetyGuard().assert_safe()

    if launch_game and cfg.steam_app_id:
        launch_steam_game(cfg.steam_app_id)
        time.sleep(8.0)

    ckpt_path = Path(checkpoint_path)
    device = resolve_device(cfg.training.device)
    model, ckpt_meta = load_checkpoint(ckpt_path, device=device)
    from_sim = "sim" in str(ckpt_path).replace("\\", "/").lower()
    if from_sim:
        # Clear 2D simulator action bias so MK11 tactical priors and online PPO lead from step 1
        torch.nn.init.orthogonal_(model.policy_head.weight, gain=0.01)
        torch.nn.init.zeros_(model.policy_head.bias)
    model.eval()
    optimizer = (
        torch.optim.Adam(model.parameters(), lr=cfg.training.learning_rate, eps=1e-5)
        if online_learn
        else None
    )

    ollama_client = OllamaClient(base_url=cfg.ollama.base_url, timeout_sec=cfg.ollama.timeout_sec)
    coach = OllamaTacticalCoach(cfg=cfg.ollama, client=ollama_client)
    capture = create_capture(cfg.capture)
    controller = create_input(cfg.input)
    navigator = MenuNavigator(
        client=ollama_client,
        vision_model=cfg.ollama.vision_model,
        controller=controller,
    )
    last_nav_time = [0.0]

    def _on_non_fighting(frame: np.ndarray, hud_state) -> None:
        now = time.monotonic()
        if now - last_nav_time[0] < 1.2:
            controller.release_all()
            return
        last_nav_time[0] = now
        if hud_state.match_phase == MatchPhase.MENU:
            non_fight_tick[0] += 1
            _recover_from_menu(
                controller,
                navigator,
                frame,
                non_fight_tick[0],
                cfg.ollama.enabled,
            )
        else:
            controller.release_all()

    non_fight_tick = [0]

    env = FightingGameEnv(
        cfg=cfg,
        capture=capture,
        controller=controller,
        wait_for_ready_timeout_sec=4.0,
        on_reset_non_fighting=_on_non_fighting,
    )

    log_root = Path(log_dir)
    log_root.mkdir(parents=True, exist_ok=True)
    history_dir = log_root / "history"
    history_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    jsonl_path = log_root / "session_latest.jsonl"
    thoughts_path = log_root / "coach_thoughts.jsonl"
    thoughts_path.write_text("", encoding="utf-8")
    flawless_path = log_root / "flawless_history.jsonl"
    archive_path = history_dir / f"session_{stamp}.jsonl"
    ckpt_dir = Path(cfg.training.checkpoint_dir)
    temperature = 1.35 if from_sim else 1.25

    wins = 0
    flawless_wins = 0
    matches = 0
    steps_run = 0
    ppo_updates = 0
    best_rollout_reward = (
        float(ckpt_meta["rollout_reward"])
        if isinstance(ckpt_meta, dict) and "rollout_reward" in ckpt_meta and not from_sim
        else float("-inf")
    )
    passive_streak = 0
    last_attack: int | None = None
    repeat_attack_streak = 0
    blocked_streak = 0
    block_streak = 0
    guard_assist_steps = 0
    preferred_block = FightAction.BLOCK_HIGH
    combo_follow_steps = 0
    counter_punish_next = False
    prev_p1_hp = 1.0
    prev_p2_hp = 1.0
    clean_bar_armed = True
    clean_bar_p2_peak = 1.0
    clean_bar_dmg_dealt = 0.0
    clean_bar_dmg_taken = 0.0
    last_offensive_action: int | None = None
    menu_streak = 0
    unknown_streak = 0
    last_coach_ts = 0.0
    saved_first_fight_img = False
    round_actions: list[str] = []
    round_dmg_dealt = 0.0
    round_dmg_taken = 0.0
    rounds_summary: list[str] = []

    recent_actions: deque[str] = deque(maxlen=10)
    recent_attacks: deque[int] = deque(maxlen=6)
    recent_punished: deque[int] = deque(maxlen=3)
    tracker = OpponentTracker(num_actions=model.num_actions)
    buf = (
        _RolloutBuffer(
            online_rollout_steps,
            env.obs_shape,
            TELEMETRY_DIM,
            num_actions=model.num_actions,
        )
        if online_learn
        else None
    )
    rollout_reward_sum = 0.0
    hx = model.initial_hidden(1, device) if model.use_gru else None

    print(
        f"[gAImer Live] Device={device} | Ckpt={ckpt_path} | OnlinePPO={'ON' if online_learn else 'OFF'} "
        f"(rollout={online_rollout_steps}) | Temp={temperature:.2f} | Coach={cfg.ollama.vision_model}",
        flush=True,
    )

    with jsonl_path.open("w", encoding="utf-8") as log_fh, archive_path.open(
        "w", encoding="utf-8"
    ) as arc_fh:
        try:
            obs, info = env.reset()
            prev_p1_hp = float(info["hud"].p1_hp)
            prev_p2_hp = float(info["hud"].p2_hp)
            step_limit = max_steps if max_steps > 0 else None
            print(
                f"[Modo {'Infinito' if step_limit is None else f'{step_limit} steps'}] "
                f"Iniciado em {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
                f"Flawless log: {flawless_path}",
                flush=True,
            )
            while step_limit is None or steps_run < step_limit:
                hud = info["hud"]
                frame = env.render()

                if hud.match_phase == MatchPhase.MENU:
                    menu_streak += 1
                    if menu_streak == 3 or menu_streak % 10 == 0:
                        print(
                            f"[PAUSE/MENU #{menu_streak}] Tentando retomar luta (Start/B/Esc)...",
                            flush=True,
                        )
                    if menu_streak == 15 and frame is not None:
                        _save_overlay_png_async(frame, env, log_root / "last_menu_overlay.png")
                    _recover_from_menu(
                        controller,
                        navigator,
                        frame,
                        menu_streak,
                        cfg.ollama.enabled,
                    )
                    time.sleep(0.6)
                    obs, info = env.reset()
                    hx = model.initial_hidden(1, device) if model.use_gru else None
                    passive_streak = 0
                    repeat_attack_streak = 0
                    blocked_streak = 0
                    block_streak = 0
                    guard_assist_steps = 0
                    preferred_block = FightAction.BLOCK_HIGH
                    counter_punish_next = False
                    last_attack = None
                    last_offensive_action = None
                    prev_p1_hp = float(info["hud"].p1_hp)
                    prev_p2_hp = float(info["hud"].p2_hp)
                    continue

                menu_streak = 0
                if hud.match_phase == MatchPhase.UNKNOWN:
                    unknown_streak += 1
                else:
                    unknown_streak = 0
                if hud.match_phase == MatchPhase.ROUND_OVER or unknown_streak >= 10:
                    controller.release_all()
                    time.sleep(0.2)
                    obs, info = env.reset()
                    hx = model.initial_hidden(1, device) if model.use_gru else None
                    passive_streak = 0
                    repeat_attack_streak = 0
                    blocked_streak = 0
                    block_streak = 0
                    guard_assist_steps = 0
                    preferred_block = FightAction.BLOCK_HIGH
                    counter_punish_next = False
                    last_attack = None
                    last_offensive_action = None
                    unknown_streak = 0
                    prev_p1_hp = float(info["hud"].p1_hp)
                    prev_p2_hp = float(info["hud"].p2_hp)
                    continue

                track_state: FighterTrackState | None = info.get("track")
                est_dist = track_state.dist if track_state is not None else 0.28
                if frame is not None and hud.match_phase == MatchPhase.FIGHTING and (
                    not saved_first_fight_img or steps_run % 120 == 0
                ):
                    _save_overlay_png_async(frame, env, log_root / "last_fight_overlay.png")
                    saved_first_fight_img = True

                advice = coach.latest_advice
                if advice.timestamp > last_coach_ts:
                    last_coach_ts = advice.timestamp
                    thoughts_entry = {
                        "step": steps_run,
                        "facing": env._facing,
                        "dist": round(est_dist, 3),
                        "p1_hp": round(float(hud.p1_hp), 3),
                        "p2_hp": round(float(hud.p2_hp), 3),
                        "p1_mtr": round(float(hud.p1_meter), 3),
                        "p1_def": round(float(hud.p1_def_meter), 3),
                        "hit_rate": round(tracker.hit_rate, 3),
                        "opp_block_rate": round(tracker.opp_block_rate, 3),
                        "p1_side": advice.p1_side,
                        "stance": advice.stance,
                        "reason": advice.reason,
                    }
                    with thoughts_path.open("a", encoding="utf-8") as tfh:
                        tfh.write(json.dumps(thoughts_entry) + "\n")
                    print(
                        f"[IA Visao] lado={advice.p1_side or '?'} (face={env._facing}) | "
                        f"estrategia={advice.stance} | {advice.reason}",
                        flush=True,
                    )

                active_stance = env.reward_calc.stance
                if hud.match_phase == MatchPhase.FIGHTING and hud.p2_hp <= 0.25:
                    active_stance = "finish_him"
                elif blocked_streak >= 3:
                    active_stance = "mixup_throw"
                elif cfg.ollama.enabled:
                    win_rate = (wins / matches) if matches > 0 else 0.5
                    summary = (
                        f"Dist={est_dist:.2f}, RecentActions=[{', '.join(recent_actions)}], "
                        f"{tracker.coach_summary()}"
                    )
                    coach.request_async(
                        hud=hud,
                        win_rate=win_rate,
                        rgb_frame=frame,
                        recent_summary=summary,
                    )
                    if advice.timestamp > 0.0:
                        if advice.stance == "finish_him" and hud.p2_hp > 0.28:
                            active_stance = "mixup_throw" if tracker.opp_block_rate >= 0.72 else "rushdown"
                        else:
                            active_stance = advice.stance

                env.reward_calc.set_stance(active_stance)

                telemetry = info.get("telemetry", np.zeros(TELEMETRY_DIM, dtype=np.float32))
                bias_vec = get_strategy_bias_vector(
                    active_stance,
                    model.num_actions,
                    p1_hp=float(hud.p1_hp),
                    p1_meter=float(hud.p1_meter),
                    p1_def_meter=float(hud.p1_def_meter),
                )
                bias_vec += 5.0 * tracker.ema_vector()
                guard_break_active = blocked_streak >= 2 or tracker.opp_block_rate >= 0.72
                _apply_distance_bias(bias_vec, est_dist, guard_break=guard_break_active)
                for prev_atk in recent_attacks:
                    if 0 <= prev_atk < model.num_actions:
                        bias_vec[prev_atk] -= 1.2
                for pun_atk in recent_punished:
                    if 0 <= pun_atk < model.num_actions:
                        bias_vec[pun_atk] -= 1.8

                if (
                    active_stance in {"rushdown", "mixup_throw", "finish_him", "aggressive"}
                    and guard_assist_steps == 0
                ):
                    for blk in (FightAction.BLOCK_LOW, FightAction.BLOCK_HIGH):
                        if int(blk) < model.num_actions:
                            bias_vec[int(blk)] -= 0.9

                if combo_follow_steps > 0:
                    # Hit-confirm extenders without Spear Amp knockdown whiff
                    for act, boost in (
                        (FightAction.COMBO_212, 2.6),
                        (FightAction.COMBO_112, 3.0),
                        (FightAction.LOW_MIXUP, 2.4),
                        (FightAction.OVERHEAD_STRIKE, 0.4),
                    ):
                        if int(act) < model.num_actions:
                            bias_vec[int(act)] += boost
                    combo_follow_steps -= 1
                else:
                    # Keep 13f High 212 strictly as a hit-confirm combo extender (avoids neutral duck)
                    if int(FightAction.COMBO_212) < model.num_actions:
                        bias_vec[int(FightAction.COMBO_212)] -= 1.4

                if counter_punish_next:
                    if est_dist < 0.20:
                        bias_vec[int(FightAction.COMBO_112)] += 3.0
                        bias_vec[int(FightAction.LOW_MIXUP)] += 1.8
                        bias_vec[int(FightAction.COMBO_212)] += 0.8
                    else:
                        bias_vec[int(FightAction.COMBO_112)] += 2.0
                        bias_vec[int(FightAction.LOW_MIXUP)] += 1.6
                        bias_vec[int(FightAction.JUMPKICK_COMBO)] += 1.6

                if guard_assist_steps > 0 and int(preferred_block) < model.num_actions:
                    # Soft logit boost preserves genuine policy log_prob/value for PPO
                    bias_vec[int(preferred_block)] += 2.4
                    guard_assist_steps -= 1
                    if guard_assist_steps == 0:
                        counter_punish_next = True

                forbidden_list: list[int] = [
                    int(FightAction.IDLE),
                    int(FightAction.CROUCH),
                    int(FightAction.SPECIAL_COMBO),
                ]
                if hud.p1_hp > 0.31 or est_dist > 0.32 or combo_follow_steps == 0:
                    forbidden_list.append(int(FightAction.FATAL_BLOW))
                if hud.p1_def_meter < 0.35 and int(FightAction.ROLL_ESCAPE) < model.num_actions:
                    forbidden_list.append(int(FightAction.ROLL_ESCAPE))
                if last_attack is not None and repeat_attack_streak >= max_repeat_attack:
                    forbidden_list.append(last_attack)
                if block_streak >= 1 and guard_assist_steps == 0 and active_stance != "defensive":
                    forbidden_list.extend(
                        [int(FightAction.BLOCK_LOW), int(FightAction.BLOCK_HIGH)]
                    )
                    counter_punish_next = True
                if anti_stall_steps > 0 and passive_streak >= anti_stall_steps:
                    # Mask passive moves directly before model.act() so action & log_prob stay on-policy
                    forbidden_list.extend(int(a) for a in PASSIVE_ACTIONS)
                    forbidden_list.extend([int(FightAction.BLOCK_LOW), int(FightAction.BLOCK_HIGH)])

                valid_mask = np.ones(model.num_actions, dtype=bool)
                for f_idx in forbidden_list:
                    if 0 <= f_idx < model.num_actions:
                        valid_mask[f_idx] = False
                if not valid_mask.any():
                    valid_mask[int(FightAction.COMBO_112)] = True
                    forbidden_list = []

                hx_np = hx.squeeze(0).squeeze(0).detach().cpu().numpy() if hx is not None else None
                action, log_prob, value, next_hx = model.act(  # type: ignore[misc]
                    obs,
                    device=device,
                    telemetry=telemetry,
                    deterministic=deterministic,
                    exploration_eps=cfg.training.exploration_eps if online_learn else 0.0,
                    action_bias=bias_vec,
                    forbidden_actions=tuple(forbidden_list),
                    temperature=temperature,
                    logit_clip=2.5,
                    hx=hx,
                    return_hx=True,
                )
                counter_punish_next = False

                act_enum = FightAction(action)
                if act_enum in {FightAction.BLOCK_LOW, FightAction.BLOCK_HIGH}:
                    block_streak += 1
                else:
                    block_streak = 0

                if act_enum in PASSIVE_ACTIONS or act_enum in {
                    FightAction.BLOCK_LOW,
                    FightAction.BLOCK_HIGH,
                }:
                    passive_streak += 1
                    repeat_attack_streak = 0
                    last_attack = None
                else:
                    passive_streak = 0
                    if act_enum in OFFENSIVE_ACTIONS:
                        if action == last_attack:
                            repeat_attack_streak += 1
                        else:
                            last_attack = action
                            repeat_attack_streak = 1

                next_obs, reward, terminated, truncated, next_info = env.step(action)
                steps_run += 1

                if act_enum in OFFENSIVE_ACTIONS:
                    last_offensive_action = action
                next_hud = next_info["hud"]
                hud_ok = next_hud.match_phase == MatchPhase.FIGHTING
                raw_dealt = max(0.0, prev_p2_hp - float(next_hud.p2_hp)) if hud_ok else 0.0
                raw_taken = max(0.0, prev_p1_hp - float(next_hud.p1_hp)) if hud_ok else 0.0
                # Reject impossible >45% single-step HUD occlusions from blood/cinematic overlays
                dmg_dealt = raw_dealt if raw_dealt <= 0.45 else 0.0
                dmg_taken = raw_taken if raw_taken <= 0.45 else 0.0
                recent_actions.append(act_enum.name)

                # Hell Port switches sides when it connects mid-screen; Vision Coach confirms visually
                if (
                    act_enum in {FightAction.TELEPORT_STRIKE, FightAction.HELLPORT_AMP_COMBO}
                    and dmg_dealt > 0.005
                ):
                    env.set_facing("left" if env._facing == "right" else "right")

                hit_actor = act_enum.name
                if hud_ok and 0 <= action < model.num_actions:
                    if (
                        act_enum not in OFFENSIVE_ACTIONS
                        and dmg_dealt >= 0.02
                        and last_offensive_action is not None
                    ):
                        # Delayed combo hit landed while transitioning through block/movement
                        tracker.record(last_offensive_action, dmg_dealt, 0.0)
                        tracker.record(action, 0.0, dmg_taken)
                        hit_actor = FightAction(last_offensive_action).name
                    else:
                        tracker.record(action, dmg_dealt, dmg_taken)
                    round_actions.append(act_enum.name)
                    round_dmg_dealt += dmg_dealt
                    round_dmg_taken += dmg_taken

                if dmg_dealt >= 0.02:
                    combo_follow_steps = 2
                    print(
                        f"  [ACERTO] {hit_actor} causou {dmg_dealt * 100:.1f}% de dano "
                        f"(P2={next_hud.p2_hp * 100:.0f}%)",
                        flush=True,
                    )
                if dmg_taken >= 0.06:
                    # Keep standing guard close/mid against Sub-Zero's 30% F+2 Overhead; only drop low at range (Ice Slide) or when standing guard was cracked
                    if est_dist > 0.38:
                        preferred_block = FightAction.BLOCK_LOW
                    elif act_enum == FightAction.BLOCK_LOW:
                        preferred_block = FightAction.BLOCK_HIGH
                    elif act_enum == FightAction.BLOCK_HIGH:
                        preferred_block = FightAction.BLOCK_LOW
                    else:
                        preferred_block = FightAction.BLOCK_HIGH
                    guard_assist_steps = 2
                    if act_enum in OFFENSIVE_ACTIONS or act_enum == FightAction.JUMP_FORWARD:
                        recent_punished.append(action)
                    print(
                        f"  [PUNIDO] Tomamos {dmg_taken * 100:.1f}% apos {act_enum.name} "
                        f"(P1={next_hud.p1_hp * 100:.0f}%) -> {preferred_block.name} + contra-ataque",
                        flush=True,
                    )

                if dmg_dealt > 0.005:
                    passive_streak = 0
                    repeat_attack_streak = 0
                    blocked_streak = 0
                elif (act_enum in OFFENSIVE_ACTIONS or act_enum == FightAction.JUMP_FORWARD) and hud_ok:
                    recent_attacks.append(action)
                    if act_enum in OFFENSIVE_ACTIONS:
                        blocked_streak += 1
                        if blocked_streak == 3:
                            print(
                                "  [QUEBRA-GUARDA] Oponente bloqueou 3x -> ativando mixup_throw (THROW / LOW_MIXUP)",
                                flush=True,
                            )

                if hud_ok:
                    next_p1 = float(next_hud.p1_hp)
                    next_p2 = float(next_hud.p2_hp)
                    # Practice mode re-arms cleanly only when P2 refills to full after dipping or on a fresh full bar
                    if next_p2 - prev_p2_hp >= 0.25 and next_p2 >= 0.92 and next_p1 >= 0.98:
                        clean_bar_armed = True
                        clean_bar_p2_peak = next_p2
                        clean_bar_dmg_dealt = 0.0
                        clean_bar_dmg_taken = 0.0
                    else:
                        clean_bar_p2_peak = max(clean_bar_p2_peak, prev_p2_hp)
                        clean_bar_dmg_dealt += dmg_dealt
                        clean_bar_dmg_taken += dmg_taken
                        if clean_bar_dmg_taken > 0.015 or next_p1 < 0.98:
                            clean_bar_armed = False
                    if (
                        clean_bar_armed
                        and clean_bar_p2_peak >= 0.85
                        and next_p2 <= 0.03
                        and next_p1 >= 0.98
                        and clean_bar_dmg_taken <= 0.015
                        and clean_bar_dmg_dealt >= 0.70
                    ):
                        flawless_wins += 1
                        ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        clean_bar_armed = False
                        flawless_entry = {
                            "timestamp": ts_str,
                            "step": steps_run,
                            "mode": "training_bar_ko",
                            "dmg_dealt_pct": round(clean_bar_dmg_dealt * 100, 1),
                            "p1_hp_pct": round(next_p1 * 100, 1),
                            "p2_hp_pct": round(next_p2 * 100, 1),
                            "stance": active_stance,
                        }
                        with flawless_path.open("a", encoding="utf-8") as ffh:
                            ffh.write(json.dumps(flawless_entry) + "\n")
                        print(
                            f"\n  *** [FLAWLESS VICTORY! {ts_str}] #{flawless_wins} | "
                            f"step={steps_run} | dmg={clean_bar_dmg_dealt * 100:.0f}% | "
                            f"P1=100% P2={next_p2 * 100:.0f}% ***\n",
                            flush=True,
                        )
                    prev_p1_hp = next_p1
                    prev_p2_hp = next_p2

                done = terminated or truncated
                hx = next_hx if not done else (model.initial_hidden(1, device) if model.use_gru else None)
                if (
                    buf is not None
                    and optimizer is not None
                    and (hud.match_phase == MatchPhase.FIGHTING or done)
                ):
                    buf.add(
                        obs,
                        telemetry,
                        action,
                        log_prob,
                        reward,
                        done,
                        value,
                        action_mask=valid_mask,
                        action_bias=bias_vec,
                        hidden_state=hx_np,
                    )
                    rollout_reward_sum += reward
                    if buf.ptr >= online_rollout_steps:
                        next_tel = next_info.get(
                            "telemetry", np.zeros(TELEMETRY_DIM, dtype=np.float32)
                        )
                        _, _, last_val = model.act(
                            next_obs,
                            device=device,
                            telemetry=next_tel,
                            deterministic=True,
                            hx=hx,
                        )
                        adv, ret = buf.compute_gae(last_val, cfg.training.gamma, cfg.training.gae_lambda)
                        p_loss, v_loss, ent = run_ppo_update(
                            model,
                            optimizer,
                            device,
                            cfg.training,
                            buf,
                            adv,
                            ret,
                            logit_clip=2.5,
                            temperature=temperature,
                        )
                        ppo_updates += 1
                        temperature = max(1.25, temperature * 0.96)
                        save_checkpoint(
                            ckpt_dir / "latest.pt",
                            model,
                            metadata={
                                "online_steps": steps_run,
                                "ppo_updates": ppo_updates,
                                "rollout_reward": rollout_reward_sum,
                            },
                        )
                        if rollout_reward_sum >= best_rollout_reward:
                            best_rollout_reward = rollout_reward_sum
                            save_checkpoint(
                                ckpt_dir / "best.pt",
                                model,
                                metadata={
                                    "online_steps": steps_run,
                                    "ppo_updates": ppo_updates,
                                    "rollout_reward": rollout_reward_sum,
                                },
                            )
                        tracker.save_report(log_root / "opponent_study.json")
                        top_str = ", ".join(
                            f"{n}({h}/{a})" for n, _, h, a in tracker.top_moves(3)
                        ) or "coletando"
                        worst_str = ", ".join(
                            f"{n}(-{t * 100:.0f}%)" for n, _, t, _ in tracker.punished_moves(2)
                        ) or "nenhum"
                        print(
                            f"\n[ML Aprendizado #{ppo_updates:02d}] steps={steps_run} | "
                            f"rew={rollout_reward_sum:+.2f} | p_loss={p_loss:.3f} | "
                            f"v_loss={v_loss:.3f} | ent={ent:.2f} | temp={temperature:.2f}\n"
                            f"  Estudo do oponente: bloqueio={tracker.opp_block_rate:.0%} | "
                            f"acerto={tracker.hit_rate:.0%} | {tracker.classify_opponent()}\n"
                            f"  Melhores golpes: {top_str} | Punidos: {worst_str}\n",
                            flush=True,
                        )
                        buf.ptr = 0
                        rollout_reward_sum = 0.0

                row_line = (
                    json.dumps(
                        {
                            "step": steps_run,
                            "phase": next_hud.match_phase.value,
                            "facing": env._facing,
                            "dist": round(est_dist, 3),
                            "p1_hp": round(float(next_hud.p1_hp), 3),
                            "p2_hp": round(float(next_hud.p2_hp), 3),
                            "p1_mtr": round(float(next_hud.p1_meter), 3),
                            "p1_def": round(float(next_hud.p1_def_meter), 3),
                            "action": act_enum.name,
                            "dmg_dealt": round(dmg_dealt, 3),
                            "dmg_taken": round(dmg_taken, 3),
                            "reward": round(float(reward), 3),
                            "stance": active_stance,
                        }
                    )
                    + "\n"
                )
                log_fh.write(row_line)
                arc_fh.write(row_line)
                if steps_run % 12 == 0:
                    log_fh.flush()
                    arc_fh.flush()
                    print(
                        f"[{steps_run:04d}] face={env._facing} dist={est_dist:.2f} | "
                        f"P1={next_hud.p1_hp * 100:.0f}% P2={next_hud.p2_hp * 100:.0f}% | "
                        f"MTR={next_hud.p1_meter * 100:.0f}% | {act_enum.name} | "
                        f"hit_rate={tracker.hit_rate:.0%} | {active_stance}",
                        flush=True,
                    )

                obs, info = next_obs, next_info
                if done:
                    if len(round_actions) >= 3:
                        matches += 1
                        won = next_hud.p2_hp <= next_hud.p1_hp
                        if won:
                            wins += 1
                        r_sum = (
                            f"Round #{matches} ({'VITORIA' if won else 'DERROTA'}, "
                            f"{len(round_actions)} steps): P1={next_hud.p1_hp * 100:.0f}% vs "
                            f"P2={next_hud.p2_hp * 100:.0f}% | dmg={round_dmg_dealt * 100:.0f}% | "
                            f"tomado={round_dmg_taken * 100:.0f}%"
                        )
                        if won and round_dmg_taken <= 0.015 and next_hud.p1_hp >= 0.98 and round_dmg_dealt >= 0.50:
                            flawless_wins += 1
                            ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            r_sum += f" [FLAWLESS {ts_str}]"
                            with flawless_path.open("a", encoding="utf-8") as ffh:
                                ffh.write(
                                    json.dumps(
                                        {
                                            "timestamp": ts_str,
                                            "step": steps_run,
                                            "mode": "round_win",
                                            "dmg_dealt_pct": round(round_dmg_dealt * 100, 1),
                                            "p1_hp_pct": round(float(next_hud.p1_hp) * 100, 1),
                                            "p2_hp_pct": round(float(next_hud.p2_hp) * 100, 1),
                                            "stance": active_stance,
                                        }
                                    )
                                    + "\n"
                                )
                        rounds_summary.append(r_sum)
                        print(f"[Fim do {r_sum}]", flush=True)
                    round_actions.clear()
                    round_dmg_dealt = 0.0
                    round_dmg_taken = 0.0
                    clean_bar_armed = True
                    clean_bar_p2_peak = float(next_hud.p2_hp) if next_hud.p2_hp >= 0.85 else 1.0
                    clean_bar_dmg_dealt = 0.0
                    clean_bar_dmg_taken = 0.0
                    tracker.save_report(log_root / "opponent_study.json")
                    obs, info = env.reset()
                    hx = model.initial_hidden(1, device) if model.use_gru else None
                    passive_streak = 0
                    repeat_attack_streak = 0
                    blocked_streak = 0
                    block_streak = 0
                    guard_assist_steps = 0
                    preferred_block = FightAction.BLOCK_HIGH
                    counter_punish_next = False
                    last_attack = None
                    last_offensive_action = None
                    unknown_streak = 0
                    prev_p1_hp = float(info["hud"].p1_hp)
                    prev_p2_hp = float(info["hud"].p2_hp)
        finally:
            tracker.save_report(log_root / "opponent_study.json")
            print("\n" + tracker.format_study_report(rounds_summary), flush=True)
            print(f"[Logs salvos] {jsonl_path} | {archive_path} | {log_root / 'opponent_study.json'}", flush=True)
            env.close()

    return {
        "steps": steps_run,
        "matches": matches,
        "wins": wins,
        "flawless_wins": flawless_wins,
        "ppo_updates": ppo_updates,
        "stance": env.reward_calc.stance,
    }
