"""Self-contained PyTorch PPO trainer with GAE and checkpoint persistence."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from gaimer.config import TrainingConfig
from gaimer.env.fighting_env import FightingGameEnv
from gaimer.training.networks import (
    FighterActorCritic,
    load_checkpoint,
    resolve_device,
    save_checkpoint,
)


@dataclass
class PPOMetrics:
    update: int
    total_steps: int
    episodes_finished: int
    mean_episode_reward: float
    win_rate: float
    policy_loss: float
    value_loss: float
    entropy: float


class _RolloutBuffer:
    def __init__(self, capacity: int, obs_shape: tuple[int, ...]) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.log_probs = np.zeros(capacity, dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.values = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0

    def add(
        self,
        obs: np.ndarray,
        action: int,
        log_prob: float,
        reward: float,
        done: bool,
        value: float,
    ) -> None:
        idx = self.ptr
        self.obs[idx] = obs
        self.actions[idx] = action
        self.log_probs[idx] = log_prob
        self.rewards[idx] = reward
        self.dones[idx] = float(done)
        self.values[idx] = value
        self.ptr += 1

    def compute_gae(self, last_value: float, gamma: float, gae_lambda: float) -> tuple[np.ndarray, np.ndarray]:
        advantages = np.zeros(self.capacity, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(self.capacity)):
            next_non_terminal = 1.0 - self.dones[t]
            next_val = last_value if t == self.capacity - 1 else self.values[t + 1]
            delta = self.rewards[t] + gamma * next_val * next_non_terminal - self.values[t]
            gae = delta + gamma * gae_lambda * next_non_terminal * gae
            advantages[t] = gae
        returns = advantages + self.values
        return advantages, returns


class PPOTrainer:
    """Trains a `FighterActorCritic` policy via Proximal Policy Optimization."""

    def __init__(
        self,
        env: FightingGameEnv,
        cfg: TrainingConfig,
        init_checkpoint: str | Path | None = None,
    ) -> None:
        self.env = env
        self.cfg = cfg
        self.device = resolve_device(cfg.device)

        if init_checkpoint is not None:
            self.model, _ = load_checkpoint(init_checkpoint, device=self.device)
        else:
            self.model = FighterActorCritic(
                in_channels=env.obs_shape[0],
                num_actions=env.num_actions,
            ).to(self.device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.learning_rate, eps=1e-5)
        self.checkpoint_dir = Path(cfg.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def train(
        self,
        total_timesteps: int,
        on_update: Callable[[PPOMetrics], None] | None = None,
        on_episode: Callable[[dict[str, Any]], None] | None = None,
    ) -> list[PPOMetrics]:
        """Run PPO collection + optimization updates for `total_timesteps` environment steps."""
        rollout_steps = min(self.cfg.rollout_steps, total_timesteps)
        num_updates = max(1, total_timesteps // rollout_steps)
        history: list[PPOMetrics] = []

        obs, _ = self.env.reset()
        ep_reward = 0.0
        ep_rewards_window: list[float] = []
        ep_wins_window: list[float] = []
        episodes_finished = 0
        steps_done = 0
        best_mean_reward = float("-inf")

        for update in range(1, num_updates + 1):
            buf = _RolloutBuffer(rollout_steps, self.env.obs_shape)
            self.model.eval()

            for _ in range(rollout_steps):
                action, log_prob, value = self.model.act(obs, self.device, deterministic=False)
                next_obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                buf.add(obs, action, log_prob, reward, done, value)
                ep_reward += reward
                steps_done += 1
                obs = next_obs

                if done:
                    episodes_finished += 1
                    ep_rewards_window.append(ep_reward)
                    hud = info.get("hud")
                    won = bool(hud is not None and hud.p2_hp <= hud.p1_hp)
                    ep_wins_window.append(1.0 if won else 0.0)
                    if on_episode is not None:
                        on_episode(
                            {
                                "episode": episodes_finished,
                                "reward": ep_reward,
                                "won": won,
                                "hud": hud,
                                "frame": self.env.render(),
                            }
                        )
                    ep_reward = 0.0
                    obs, _ = self.env.reset()

            # Bootstrap value for last observation
            _, _, last_value = self.model.act(obs, self.device, deterministic=True)
            advantages, returns = buf.compute_gae(last_value, self.cfg.gamma, self.cfg.gae_lambda)
            p_loss, v_loss, ent = self._ppo_update(buf, advantages, returns)

            recent_rewards = ep_rewards_window[-20:] or [ep_reward]
            recent_wins = ep_wins_window[-20:] or [0.0]
            mean_rew = float(np.mean(recent_rewards))
            win_rate = float(np.mean(recent_wins))

            metrics = PPOMetrics(
                update=update,
                total_steps=steps_done,
                episodes_finished=episodes_finished,
                mean_episode_reward=mean_rew,
                win_rate=win_rate,
                policy_loss=p_loss,
                value_loss=v_loss,
                entropy=ent,
            )
            history.append(metrics)

            save_checkpoint(
                self.checkpoint_dir / "latest.pt",
                self.model,
                metadata={"total_steps": steps_done, "mean_reward": mean_rew, "win_rate": win_rate},
            )
            if mean_rew >= best_mean_reward:
                best_mean_reward = mean_rew
                save_checkpoint(
                    self.checkpoint_dir / "best.pt",
                    self.model,
                    metadata={"total_steps": steps_done, "mean_reward": mean_rew, "win_rate": win_rate},
                )

            if on_update is not None:
                on_update(metrics)

        return history

    def _ppo_update(
        self,
        buf: _RolloutBuffer,
        advantages: np.ndarray,
        returns: np.ndarray,
    ) -> tuple[float, float, float]:
        self.model.train()
        n = buf.capacity
        obs_t = torch.from_numpy(buf.obs).to(device=self.device, dtype=torch.float32) / 255.0
        act_t = torch.from_numpy(buf.actions).to(self.device)
        old_logp_t = torch.from_numpy(buf.log_probs).to(self.device)
        ret_t = torch.from_numpy(returns).to(self.device)
        adv_t = torch.from_numpy(advantages).to(self.device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        batch_size = min(self.cfg.batch_size, n)
        p_losses: list[float] = []
        v_losses: list[float] = []
        entropies: list[float] = []

        for _ in range(self.cfg.ppo_epochs):
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                new_logp, entropy, values = self.model.evaluate_actions(obs_t[idx], act_t[idx])
                ratio = torch.exp(new_logp - old_logp_t[idx])

                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_t[idx]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = nn.functional.mse_loss(values, ret_t[idx])
                ent_mean = entropy.mean()

                loss = policy_loss + self.cfg.vf_coef * value_loss - self.cfg.ent_coef * ent_mean
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

                p_losses.append(float(policy_loss.item()))
                v_losses.append(float(value_loss.item()))
                entropies.append(float(ent_mean.item()))

        return float(np.mean(p_losses)), float(np.mean(v_losses)), float(np.mean(entropies))
