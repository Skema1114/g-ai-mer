"""Tests for EpisodeRecorder, Behavioral Cloning, and PPO training."""

from __future__ import annotations

from pathlib import Path

from gaimer.config import load_config
from gaimer.env import FightingGameEnv
from gaimer.input import FightAction
from gaimer.sim import FighterSim
from gaimer.training import (
    EpisodeRecorder,
    PPOTrainer,
    load_checkpoint,
    train_behavioral_cloning,
)


def test_recorder_bc_and_ppo_pipeline(tmp_path: Path) -> None:
    cfg = load_config("configs/sim_dev.yaml")
    cfg.training.device = "cpu"
    cfg.training.rollout_steps = 64
    cfg.training.batch_size = 32
    cfg.training.ppo_epochs = 2
    cfg.training.checkpoint_dir = str(tmp_path / "ckpt")

    rec_dir = tmp_path / "recordings"
    sim = FighterSim(difficulty="easy", max_steps=40, seed=1)
    env = FightingGameEnv(cfg=cfg, sim=sim)

    # 1. Record a brief synthetic demonstration episode
    recorder = EpisodeRecorder(rec_dir)
    obs, _ = env.reset(seed=1)
    for step in range(25):
        action = FightAction.WALK_FORWARD if step % 2 == 0 else FightAction.FRONT_PUNCH
        next_obs, reward, terminated, truncated, _ = env.step(action)
        recorder.add_step(obs, int(action), reward, terminated or truncated)
        obs = next_obs
        if terminated or truncated:
            break
    npz_path = recorder.flush(tag="demo")
    assert npz_path is not None and npz_path.exists()

    # 2. Behavioral Cloning pre-training from recorded demos
    bc_ckpt = tmp_path / "bc.pt"
    bc_res = train_behavioral_cloning(
        recordings_dir=rec_dir,
        checkpoint_out=bc_ckpt,
        frame_stack=cfg.capture.frame_stack,
        epochs=3,
        batch_size=16,
        device_pref="cpu",
    )
    assert bc_res.samples > 0
    assert bc_res.checkpoint_path.exists()

    # 3. Initialize PPO from BC weights and run short RL update
    trainer = PPOTrainer(env=env, cfg=cfg.training, init_checkpoint=bc_ckpt)
    metrics = trainer.train(total_timesteps=128)
    assert len(metrics) == 2
    assert (tmp_path / "ckpt" / "latest.pt").exists()
    assert (tmp_path / "ckpt" / "best.pt").exists()

    loaded_model, meta = load_checkpoint(tmp_path / "ckpt" / "best.pt", device="cpu")
    assert "win_rate" in meta
    act, _, _ = loaded_model.act(obs, device=trainer.device, deterministic=True)
    assert 0 <= act < len(FightAction)
