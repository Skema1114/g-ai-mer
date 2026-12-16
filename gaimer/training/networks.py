"""CNN + Telemetry Actor-Critic neural network architecture and checkpoint helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from gaimer.env.fighting_env import TELEMETRY_DIM


def resolve_device(preference: str = "auto") -> torch.device:
    """Resolve PyTorch compute device (`cuda` if available when requested/auto)."""
    pref = preference.lower()
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested in config, but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


class FighterActorCritic(nn.Module):
    """Resolution-agnostic CNN + HUD-telemetry Actor-Critic network."""

    def __init__(
        self,
        in_channels: int,
        num_actions: int,
        telemetry_dim: int = TELEMETRY_DIM,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_actions = num_actions
        self.telemetry_dim = telemetry_dim

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((6, 10)),
            nn.Flatten(),
        )
        self.visual_proj = nn.Sequential(
            nn.Linear(64 * 6 * 10, 224),
            nn.ReLU(inplace=True),
        )
        self.telemetry_proj = nn.Sequential(
            nn.Linear(telemetry_dim, 32),
            nn.ReLU(inplace=True),
        )
        self.trunk = nn.Sequential(
            nn.Linear(224 + 32, 256),
            nn.ReLU(inplace=True),
        )
        self.policy_head = nn.Linear(256, num_actions)
        self.value_head = nn.Linear(256, 1)

    def forward(
        self,
        obs: torch.Tensor,
        telemetry: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute action logits and scalar state values for normalized [0, 1] inputs."""
        if obs.dtype == torch.uint8:
            obs = obs.float() / 255.0
        if telemetry is None:
            telemetry = torch.zeros(
                (obs.shape[0], self.telemetry_dim),
                device=obs.device,
                dtype=obs.dtype,
            )
        vis = self.visual_proj(self.features(obs))
        tel = self.telemetry_proj(telemetry)
        hidden = self.trunk(torch.cat([vis, tel], dim=-1))
        return self.policy_head(hidden), self.value_head(hidden).squeeze(-1)

    @torch.no_grad()
    def act(
        self,
        obs: np.ndarray,
        device: torch.device,
        telemetry: np.ndarray | None = None,
        deterministic: bool = False,
    ) -> tuple[int, float, float]:
        """Select a single action from an observation array (C, H, W) and optional telemetry."""
        obs_t = torch.from_numpy(obs).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
        tel_t = (
            torch.from_numpy(telemetry).unsqueeze(0).to(device=device, dtype=torch.float32)
            if telemetry is not None
            else None
        )
        logits, value = self.forward(obs_t, tel_t)
        dist = Categorical(logits=logits)
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        return int(action.item()), float(log_prob.item()), float(value.item())

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        telemetry: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (log_prob, entropy, value) for a batch of observations and actions."""
        logits, values = self.forward(obs, telemetry)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), values


def save_checkpoint(
    path: str | Path,
    model: FighterActorCritic,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Persist model weights and architecture metadata to disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "in_channels": model.in_channels,
        "num_actions": model.num_actions,
        "telemetry_dim": model.telemetry_dim,
        "state_dict": model.state_dict(),
        "metadata": metadata or {},
    }
    torch.save(payload, out)
    return out


def load_checkpoint(
    path: str | Path, device: torch.device | str = "cpu"
) -> tuple[FighterActorCritic, dict[str, Any]]:
    """Load a `FighterActorCritic` checkpoint from disk."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    model = FighterActorCritic(
        in_channels=int(ckpt["in_channels"]),
        num_actions=int(ckpt["num_actions"]),
        telemetry_dim=int(ckpt.get("telemetry_dim", TELEMETRY_DIM)),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model, dict(ckpt.get("metadata", {}))
