"""Self-contained PyTorch PPO trainer with GAE, masked/GRU updates, and checkpoints."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from gaimer.config import TrainingConfig
from gaimer.env.fighting_env import TELEMETRY_DIM, FightingGameEnv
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
    def __init__(
        self,
        capacity: int,
        obs_shape: tuple[int, ...],
        telemetry_dim: int,
        num_actions: int = 31,
    ) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.telemetry = np.zeros((capacity, telemetry_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.log_probs = np.zeros(capacity, dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.values = np.zeros(capacity, dtype=np.float32)
        self.action_masks = np.ones((capacity, num_actions), dtype=bool)
        self.action_biases = np.zeros((capacity, num_actions), dtype=np.float32)
        self.hidden_states = np.zeros((capacity, 256), dtype=np.float32)
        self.ptr = 0

    def add(
        self,
        obs: np.ndarray,
        telemetry: np.ndarray,
        action: int,
        log_prob: float,
        reward: float,
        done: bool,
        value: float,
        action_mask: np.ndarray | None = None,
        action_bias: np.ndarray | None = None,
        hidden_state: np.ndarray | None = None,
    ) -> None:
        idx = self.ptr
        self.obs[idx] = obs
        self.telemetry[idx] = telemetry
        self.actions[idx] = action
        self.log_probs[idx] = log_prob
        self.rewards[idx] = reward
        self.dones[idx] = float(done)
        self.values[idx] = value
        if action_mask is not None:
            self.action_masks[idx] = action_mask
        else:
            self.action_masks[idx] = True
        if action_bias is not None:
            self.action_biases[idx] = action_bias
        else:
            self.action_biases[idx] = 0.0
        if hidden_state is not None:
            self.hidden_states[idx] = hidden_state
        else:
            self.hidden_states[idx] = 0.0
        self.ptr += 1

    def compute_gae(
        self, last_value: float, gamma: float, gae_lambda: float
    ) -> tuple[np.ndarray, np.ndarray]:
        n = self.ptr
        advantages = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            next_non_terminal = 1.0 - self.dones[t]
            next_val = last_value if t == n - 1 else self.values[t + 1]
            delta = self.rewards[t] + gamma * next_val * next_non_terminal - self.values[t]
            gae = delta + gamma * gae_lambda * next_non_terminal * gae
            advantages[t] = gae
        returns = advantages + self.values[:n]
        return advantages, returns


def run_ppo_update(
    model: FighterActorCritic,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    cfg: TrainingConfig,
    buf: _RolloutBuffer,
    advantages: np.ndarray,
    returns: np.ndarray,
    *,
    logit_clip: float | None = None,
    temperature: float = 1.0,
) -> tuple[float, float, float]:
    """Run mini-batch PPO optimization over a filled `_RolloutBuffer`."""
    model.train()
    n = buf.ptr
    if n == 0:
        model.eval()
        return 0.0, 0.0, 0.0

    obs_cpu = torch.from_numpy(buf.obs[:n])
    tel_cpu = torch.from_numpy(buf.telemetry[:n])
    act_cpu = torch.from_numpy(buf.actions[:n])
    old_logp_cpu = torch.from_numpy(buf.log_probs[:n])
    ret_cpu = torch.from_numpy(returns[:n])
    mask_cpu = torch.from_numpy(buf.action_masks[:n])
    bias_cpu = torch.from_numpy(buf.action_biases[:n])
    hx_cpu = torch.from_numpy(buf.hidden_states[:n])
    adv_slice = advantages[:n]
    adv_norm = (adv_slice - adv_slice.mean()) / (adv_slice.std() + 1e-8)
    adv_cpu = torch.from_numpy(adv_norm.astype(np.float32))

    batch_size = min(cfg.batch_size, n)
    p_losses: list[float] = []
    v_losses: list[float] = []
    entropies: list[float] = []

    for _ in range(cfg.ppo_epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            obs_b = obs_cpu[idx].to(device=device, dtype=torch.float32) / 255.0
            tel_b = tel_cpu[idx].to(device=device)
            act_b = act_cpu[idx].to(device=device)
            old_logp_b = old_logp_cpu[idx].to(device=device)
            ret_b = ret_cpu[idx].to(device=device)
            adv_b = adv_cpu[idx].to(device=device)
            mask_b = mask_cpu[idx].to(device=device)
            bias_b = bias_cpu[idx].to(device=device)
            hx_b = hx_cpu[idx].unsqueeze(0).to(device=device)

            new_logp, entropy, values = model.evaluate_actions(
                obs_b,
                act_b,
                tel_b,
                action_masks=mask_b,
                hx=hx_b,
                logit_clip=logit_clip,
                temperature=temperature,
                action_biases=bias_b,
            )
            ratio = torch.exp(new_logp - old_logp_b)

            surr1 = ratio * adv_b
            surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_b
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = nn.functional.mse_loss(values, ret_b)
            ent_mean = entropy.mean()

            loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * ent_mean
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            p_losses.append(float(policy_loss.item()))
            v_losses.append(float(value_loss.item()))
            entropies.append(float(ent_mean.item()))

    model.eval()
    return float(np.mean(p_losses)), float(np.mean(v_losses)), float(np.mean(entropies))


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
                telemetry_dim=TELEMETRY_DIM,
                use_gru=True,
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

        obs, info = self.env.reset()
        telemetry = info.get("telemetry", np.zeros(TELEMETRY_DIM, dtype=np.float32))
        hx = (
            self.model.initial_hidden(1, self.device)
            if self.model.use_gru
            else None
        )
        ep_reward = 0.0
        ep_rewards_window: list[float] = []
        ep_wins_window: list[float] = []
        episodes_finished = 0
        steps_done = 0
        best_mean_reward = float("-inf")

        for update in range(1, num_updates + 1):
            buf = _RolloutBuffer(
                rollout_steps, self.env.obs_shape, TELEMETRY_DIM, num_actions=self.env.num_actions
            )
            self.model.eval()

            for _ in range(rollout_steps):
                hx_np = hx.squeeze(0).squeeze(0).detach().cpu().numpy() if hx is not None else None
                action, log_prob, value, next_hx = self.model.act(  # type: ignore[misc]
                    obs,
                    self.device,
                    telemetry=telemetry,
                    deterministic=False,
                    exploration_eps=self.cfg.exploration_eps,
                    hx=hx,
                    return_hx=True,
                )
                next_obs, reward, terminated, truncated, step_info = self.env.step(action)
                done = terminated or truncated
                buf.add(
                    obs,
                    telemetry,
                    action,
                    log_prob,
                    reward,
                    done,
                    value,
                    hidden_state=hx_np,
                )
                ep_reward += reward
                steps_done += 1
                obs = next_obs
                hx = next_hx
                telemetry = step_info.get(
                    "telemetry", np.zeros(TELEMETRY_DIM, dtype=np.float32)
                )

                if done:
                    episodes_finished += 1
                    ep_rewards_window.append(ep_reward)
                    hud = step_info.get("hud")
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
                    obs, reset_info = self.env.reset()
                    hx = (
                        self.model.initial_hidden(1, self.device)
                        if self.model.use_gru
                        else None
                    )
                    telemetry = reset_info.get(
                        "telemetry", np.zeros(TELEMETRY_DIM, dtype=np.float32)
                    )

            _, _, last_value = self.model.act(
                obs, self.device, telemetry=telemetry, deterministic=True, hx=hx
            )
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
                    metadata={
                        "total_steps": steps_done,
                        "mean_reward": mean_rew,
                        "win_rate": win_rate,
                    },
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
        return run_ppo_update(
            model=self.model,
            optimizer=self.optimizer,
            device=self.device,
            cfg=self.cfg,
            buf=buf,
            advantages=advantages,
            returns=returns,
        )
