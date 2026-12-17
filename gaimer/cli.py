"""Command-line interface for gAImer."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import click
import httpx
import numpy as np
from PIL import Image
from rich.console import Console
from rich.table import Table

from gaimer.capture import create_capture
from gaimer.config import CaptureConfig, GaimerConfig, load_config
from gaimer.env import FightingGameEnv
from gaimer.input import DryRunInputController, FightAction, create_input
from gaimer.orchestrator import (
    CurriculumManager,
    MenuNavigator,
    OllamaClient,
    OllamaTacticalCoach,
)
from gaimer.orchestrator.loop import run_live_agent
from gaimer.profiles import load_profile
from gaimer.safety import SafetyGuard
from gaimer.sim import FighterSim
from gaimer.vision import (
    HudState,
    MatchPhase,
    render_calibration_overlay,
    save_calibration_masks,
)

console = Console()


def _load_or_default(config_path: str | None) -> GaimerConfig:
    return load_config(config_path) if config_path else GaimerConfig()


@click.group()
def main() -> None:
    """gAImer: Adaptive Vision + RL + Ollama Coach AI for PC fighting games."""


@main.command()
@click.option("--config", "config_path", default=None, help="Path to YAML config file.")
def doctor(config_path: str | None) -> None:
    """Check environment readiness (OS, GPU/CUDA, capture, input, safety, Ollama)."""
    cfg = _load_or_default(config_path)
    table = Table(title="gAImer Environment Doctor")
    table.add_column("Component", style="cyan")
    table.add_column("Status", style="green")
    table.add_column("Details")

    table.add_row("Platform", sys.platform, f"Python {sys.version.split()[0]}")

    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU only"
        table.add_row("PyTorch / CUDA", "OK" if cuda_ok else "WARN (CPU)", gpu_name)
    except ImportError:
        table.add_row("PyTorch / CUDA", "MISSING", "Install with: pip install -e '.[ml]'")

    if sys.platform == "win32":
        for pkg in ("dxcam", "vgamepad", "pydirectinput"):
            try:
                mod = __import__(pkg)
                detail = "installed"
                status = "OK"
                if pkg == "vgamepad":
                    try:
                        pad = mod.VX360Gamepad()
                        del pad
                        detail = "installed + ViGEmBus ready"
                    except Exception as exc:  # noqa: BLE001
                        status = "WARN"
                        detail = f"ViGEmBus unavailable ({exc})"
                elif pkg == "dxcam":
                    try:
                        info = mod.output_info().strip().splitlines()
                        detail = f"installed ({len(info)} output(s))"
                    except Exception as exc:  # noqa: BLE001
                        logging.getLogger(__name__).debug("dxcam output_info failed: %s", exc)
                table.add_row(f"Windows ({pkg})", status, detail)
            except ImportError:
                table.add_row(f"Windows ({pkg})", "MISSING", "pip install -e '.[windows]'")
    else:
        uinput_ok = Path("/dev/uinput").exists()
        table.add_row(
            "Linux /dev/uinput",
            "PRESENT" if uinput_ok else "N/A",
            "Optional virtual gamepad",
        )

    conflicts = SafetyGuard().find_conflicts()
    if conflicts:
        table.add_row("SafetyGuard", "BLOCKED", ", ".join(conflicts))
    else:
        table.add_row("SafetyGuard", "CLEAN", "No competitive online anti-cheats active")

    ollama = OllamaClient(base_url=cfg.ollama.base_url, timeout_sec=3.0)
    models = ollama.list_models()
    if models:
        missing = [
            m
            for m in (cfg.ollama.vision_model, cfg.ollama.text_model)
            if m and m not in models
        ]
        if cfg.ollama.enabled and missing:
            table.add_row(
                "Ollama",
                "WARN (MODEL)",
                f"Online, missing configured: {', '.join(missing)}",
            )
        else:
            table.add_row("Ollama", "ONLINE", ", ".join(models[:5]))
    else:
        table.add_row("Ollama", "OFFLINE/EMPTY", f"Checked {cfg.ollama.base_url} (run: ollama serve)")

    console.print(table)


@main.command("sim-demo")
@click.option("--config", "config_path", default="configs/sim_dev.yaml")
@click.option("--episodes", default=5, show_default=True)
def sim_demo(config_path: str, episodes: int) -> None:
    """Generate heuristic demonstration `.npz` episodes in the built-in simulator."""
    from gaimer.training import EpisodeRecorder

    cfg = load_config(config_path)
    sim = FighterSim(difficulty="easy", max_steps=200, seed=42)
    env = FightingGameEnv(cfg=cfg, sim=sim)
    recorder = EpisodeRecorder(cfg.training.recordings_dir)

    close_attacks = (
        FightAction.COMBO_112,
        FightAction.COMBO_212,
        FightAction.COMBO_F34,
        FightAction.COMBO_B14,
        FightAction.LOW_MIXUP,
        FightAction.OVERHEAD_STRIKE,
        FightAction.UPPERCUT,
        FightAction.SWEEP,
        FightAction.THROW,
        FightAction.FRONT_PUNCH,
        FightAction.BACK_PUNCH,
    )
    total_steps = 0
    for ep in range(1, episodes + 1):
        obs, info = env.reset(seed=ep)
        tel = info.get("telemetry")
        for step in range(200):
            dist = abs(sim.p1.x - sim.p2.x)
            if dist > 0.30 and step % 3 == 0:
                act = FightAction.SPEAR_AMP_COMBO if step % 6 == 0 else FightAction.HELLPORT_AMP_COMBO
            elif dist > 0.19:
                act = FightAction.JUMPKICK_COMBO if step % 4 == 0 else FightAction.COMBO_F34
            elif step % 7 == 0:
                act = FightAction.BLOCK_LOW if step % 14 == 0 else FightAction.BLOCK_HIGH
            else:
                act = close_attacks[(step + ep) % len(close_attacks)]
            next_obs, reward, terminated, truncated, step_info = env.step(act)
            recorder.add_step(obs, int(act), reward, terminated or truncated, telemetry=tel)
            obs = next_obs
            tel = step_info.get("telemetry")
            total_steps += 1
            if terminated or truncated:
                break
        saved = recorder.flush(tag=f"sim_demo_ep{ep}")
        console.print(f"Saved demo episode {ep} -> {saved}")

    console.print(f"[green]Recorded {total_steps} steps into {cfg.training.recordings_dir}[/green]")


@main.command()
@click.option("--config", "config_path", default="configs/mk11_windows.yaml")
@click.option("--steps", default=1800, show_default=True, help="Max capture steps (~60s at 30Hz).")
@click.option("--countdown", default=3, show_default=True, help="Seconds before recording starts.")
def record(config_path: str, steps: int, countdown: int) -> None:
    """Record live human gameplay (screen + keyboard) into `.npz` demos for train-bc."""
    from gaimer.training import record_live_session

    SafetyGuard().assert_safe()
    cfg = load_config(config_path)
    console.print(f"Focus the game window! Recording starts in {countdown}s (Ctrl+C to stop)...")
    time.sleep(max(0, countdown))

    with create_capture(cfg.capture) as capture:
        files = record_live_session(cfg=cfg, capture=capture, max_steps=steps)
    console.print(f"[green]Saved {len(files)} episode(s) in {cfg.training.recordings_dir}[/green]")


@main.command("sim-train")
@click.option("--config", "config_path", default="configs/sim_dev.yaml")
@click.option("--steps", default=2048, show_default=True)
@click.option("--init-ckpt", default=None, help="Optional BC checkpoint to bootstrap PPO.")
def sim_train(config_path: str, steps: int, init_ckpt: str | None) -> None:
    """Train the PPO agent end-to-end on the built-in visual fighting simulator."""
    from gaimer.training import PPOTrainer

    cfg = load_config(config_path)
    sim = FighterSim(difficulty="easy", max_steps=300, seed=7)
    env = FightingGameEnv(cfg=cfg, controller=DryRunInputController(), sim=sim)
    curriculum = CurriculumManager(initial="easy", window=10, promote_win_rate=0.70)
    trainer = PPOTrainer(env=env, cfg=cfg.training, init_checkpoint=init_ckpt)

    def _on_episode(ep: dict) -> None:
        new_diff = curriculum.record_match(bool(ep["won"]))
        if new_diff is not None:
            sim.difficulty = new_diff
            console.print(f"[yellow]Curriculum promoted opponent difficulty -> {new_diff}[/yellow]")

    def _on_update(m) -> None:
        console.print(
            f"Update {m.update:02d} | steps={m.total_steps} | ep={m.episodes_finished} | "
            f"mean_rew={m.mean_episode_reward:+.2f} | win_rate={m.win_rate:.0%} | diff={sim.difficulty}"
        )

    history = trainer.train(total_timesteps=steps, on_update=_on_update, on_episode=_on_episode)
    last = history[-1]
    console.print(
        f"[green]Training complete.[/green] Final win_rate={last.win_rate:.0%}, "
        f"checkpoints saved in {cfg.training.checkpoint_dir}"
    )


@main.command("train-bc")
@click.option("--config", "config_path", default="configs/sim_dev.yaml")
@click.option("--epochs", default=10, show_default=True)
@click.option("--out", "out_path", default=None)
def train_bc(config_path: str, epochs: int, out_path: str | None) -> None:
    """Pre-train policy weights via Behavioral Cloning from recorded `.npz` demos."""
    from gaimer.training import train_behavioral_cloning

    cfg = load_config(config_path)
    target = out_path or str(Path(cfg.training.checkpoint_dir) / "bc_init.pt")
    res = train_behavioral_cloning(
        recordings_dir=cfg.training.recordings_dir,
        checkpoint_out=target,
        frame_stack=cfg.capture.frame_stack,
        epochs=epochs,
        batch_size=cfg.training.batch_size,
        device_pref=cfg.training.device,
    )
    console.print(
        f"[green]BC complete:[/green] samples={res.samples}, loss={res.final_loss:.4f}, "
        f"acc={res.accuracy:.1%} -> {res.checkpoint_path}"
    )


@main.command("train-rl")
@click.option("--config", "config_path", default="configs/mk11_windows.yaml")
@click.option("--steps", default=5120, show_default=True)
@click.option("--init-ckpt", default=None)
def train_rl(config_path: str, steps: int, init_ckpt: str | None) -> None:
    """Train PPO directly against the configured live PC game (e.g. MK11)."""
    from gaimer.training import PPOTrainer

    SafetyGuard().assert_safe()
    cfg = load_config(config_path)
    capture = create_capture(cfg.capture)
    controller = create_input(cfg.input)

    ollama_client = OllamaClient(base_url=cfg.ollama.base_url, timeout_sec=cfg.ollama.timeout_sec)
    coach = OllamaTacticalCoach(cfg=cfg.ollama, client=ollama_client)
    navigator = MenuNavigator(
        client=ollama_client,
        vision_model=cfg.ollama.vision_model,
        controller=controller,
    )
    last_nav_time = [0.0]

    def _on_non_fighting(frame: np.ndarray, hud: HudState) -> None:
        now = time.monotonic()
        if now - last_nav_time[0] < 1.2:
            return
        last_nav_time[0] = now
        if cfg.ollama.enabled and hud.match_phase == MatchPhase.MENU:
            try:
                navigator.step_menu(frame)
                return
            except (httpx.HTTPError, ValueError) as exc:
                logging.getLogger(__name__).debug("MenuNavigator skipped: %s", exc)
        # Fallback: tap confirm (fk / A button) to advance post-match / rematch menus
        if hud.match_phase in {MatchPhase.MENU, MatchPhase.ROUND_OVER}:
            controller.press_raw(("fk",), duration_ms=80)

    env = FightingGameEnv(
        cfg=cfg,
        capture=capture,
        controller=controller,
        wait_for_ready_timeout_sec=18.0,
        on_reset_non_fighting=_on_non_fighting,
    )
    trainer = PPOTrainer(env=env, cfg=cfg.training, init_checkpoint=init_ckpt)
    console.print(
        f"[cyan]Live RL training started[/cyan] | device={trainer.device} | "
        f"rollout={cfg.training.rollout_steps} | eps={cfg.training.exploration_eps} | "
        f"stance={env.reward_calc.stance}"
    )

    def _on_episode(ep: dict) -> None:
        if cfg.ollama.enabled and ep.get("frame") is not None and ep.get("hud") is not None:
            coach.request_async(
                hud=ep["hud"],
                win_rate=1.0 if ep.get("won") else 0.0,
                rgb_frame=ep["frame"],
            )
            if coach.latest_advice.timestamp > 0.0:
                env.reward_calc.set_stance(coach.latest_advice.stance)
        console.print(
            f"Episode {ep['episode']:02d} | reward={ep['reward']:+.2f} | "
            f"won={ep['won']} | stance={env.reward_calc.stance}"
        )

    try:
        trainer.train(
            total_timesteps=steps,
            on_episode=_on_episode,
            on_update=lambda m: console.print(
                f"Update {m.update:02d} | steps={m.total_steps} | "
                f"mean_rew={m.mean_episode_reward:+.2f} | win_rate={m.win_rate:.0%} | "
                f"ent={m.entropy:.2f}"
            ),
        )
    finally:
        env.close()


@main.command()
@click.option("--config", "config_path", default="configs/mk11_windows.yaml")
@click.option("--ckpt", required=True, help="Path to trained .pt checkpoint.")
@click.option(
    "--steps",
    default=3000,
    show_default=True,
    help="Max steps to run (<= 0 runs indefinitely for overnight training).",
)
@click.option("--launch", is_flag=True, help="Launch Steam game before running.")
@click.option(
    "--deterministic/--stochastic",
    default=False,
    show_default=True,
    help="Use greedy argmax instead of sampling from policy logits.",
)
@click.option(
    "--anti-stall",
    default=4,
    show_default=True,
    help="Force an offensive move after N passive steps without dealing damage (0 disables).",
)
@click.option(
    "--max-repeat",
    default=2,
    show_default=True,
    help="Max consecutive repeats of the same attack without hitting.",
)
@click.option(
    "--online-learn/--no-online-learn",
    default=True,
    show_default=True,
    help="Continuously update PPO weights live while playing.",
)
def play(
    config_path: str,
    ckpt: str,
    steps: int,
    launch: bool,
    deterministic: bool,
    anti_stall: int,
    max_repeat: int,
    online_learn: bool,
) -> None:
    """Run the trained autonomous AI agent against the live game."""
    cfg = load_config(config_path)
    summary = run_live_agent(
        cfg=cfg,
        checkpoint_path=ckpt,
        max_steps=steps,
        launch_game=launch,
        deterministic=deterministic,
        anti_stall_steps=anti_stall,
        max_repeat_attack=max_repeat,
        online_learn=online_learn,
    )
    console.print(f"[green]Session finished:[/green] {summary}")


@main.command()
@click.option("--profile", "profile_name", default="mk11", show_default=True)
@click.option("--config", "config_path", default=None, help="Optional YAML config file.")
@click.option("--image", "image_path", default=None, help="Optional PNG/JPG screenshot to inspect.")
@click.option("--out", "out_path", default="calibration_overlay.png", show_default=True)
@click.option("--save-masks", is_flag=True, help="Export individual ROI + binary HSV mask PNGs.")
def calibrate(
    profile_name: str,
    config_path: str | None,
    image_path: str | None,
    out_path: str,
    save_masks: bool,
) -> None:
    """Render HUD ROI bounding boxes (and optional HSV masks) onto a screenshot or capture."""
    profile = load_profile(profile_name)
    if image_path:
        rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    elif profile_name == "sim_fighter":
        rgb = FighterSim().render_rgb()
    else:
        cap_cfg = (
            load_config(config_path).capture
            if config_path
            else CaptureConfig(window_title=profile.window_title)
        )
        with create_capture(cap_cfg) as cap:
            rgb = cap.grab()

    overlay = render_calibration_overlay(rgb, profile)
    Image.fromarray(overlay, mode="RGB").save(out_path)
    console.print(f"[green]Saved calibration overlay -> {out_path}[/green]")

    if save_masks:
        mask_dir = Path(out_path).parent / "calibration_masks"
        masks = save_calibration_masks(rgb, profile, mask_dir)
        console.print(f"[green]Saved {len(masks)} HSV mask(s) -> {mask_dir}[/green]")


@main.command("coach-check")
@click.option("--config", "config_path", default="configs/mk11_windows.yaml")
def coach_check(config_path: str) -> None:
    """Verify Ollama tactical coach connectivity with sample telemetry."""
    cfg = load_config(config_path)
    coach = OllamaTacticalCoach(cfg.ollama)
    sample_hud = HudState(0.35, 0.70, 0.50, 0.25, MatchPhase.FIGHTING, 0.0)
    advice = coach.evaluate_sync(hud=sample_hud, win_rate=0.40)
    console.print(f"Coach stance=[cyan]{advice.stance}[/cyan] | reason={advice.reason}")


if __name__ == "__main__":
    main()
