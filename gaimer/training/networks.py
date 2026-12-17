"""CNN + Telemetry + Gated-GRU Actor-Critic network architecture and checkpoint helpers."""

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
    """Resolution-agnostic CNN + HUD-telemetry + Gated-GRU Actor-Critic network."""

    def __init__(
        self,
        in_channels: int,
        num_actions: int,
        telemetry_dim: int = TELEMETRY_DIM,
        use_gru: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_actions = num_actions
        self.telemetry_dim = telemetry_dim
        self.use_gru = use_gru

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
        if use_gru:
            self.gru = nn.GRU(256, 256, batch_first=True)
            self.mem_proj = nn.Linear(256, 256)
            self.mem_gate = nn.Parameter(torch.tensor(-1.5))
        self.policy_head = nn.Linear(256, num_actions)
        self.value_head = nn.Linear(256, 1)

    def initial_hidden(self, batch_size: int = 1, device: torch.device | str = "cpu") -> torch.Tensor:
        """Return zero-initialized recurrent hidden state `(1, batch_size, 256)`."""
        return torch.zeros((1, batch_size, 256), device=device, dtype=torch.float32)

    def _fit_telemetry(self, telemetry: torch.Tensor | None, obs: torch.Tensor) -> torch.Tensor:
        if telemetry is None:
            return torch.zeros(
                (obs.shape[0], self.telemetry_dim),
                device=obs.device,
                dtype=obs.dtype,
            )
        cur_dim = telemetry.shape[-1]
        if cur_dim == self.telemetry_dim:
            return telemetry
        if cur_dim < self.telemetry_dim:
            pad = torch.zeros(
                (*telemetry.shape[:-1], self.telemetry_dim - cur_dim),
                device=telemetry.device,
                dtype=telemetry.dtype,
            )
            return torch.cat([telemetry, pad], dim=-1)
        return telemetry[..., : self.telemetry_dim]

    def forward_with_state(
        self,
        obs: torch.Tensor,
        telemetry: torch.Tensor | None = None,
        hx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Compute `(logits, values, next_hx)` for normalized [0, 1] inputs."""
        if obs.dtype == torch.uint8:
            obs = obs.float() / 255.0
        tel_fitted = self._fit_telemetry(telemetry, obs)
        vis = self.visual_proj(self.features(obs))
        tel = self.telemetry_proj(tel_fitted)
        hidden = self.trunk(torch.cat([vis, tel], dim=-1))

        next_hx: torch.Tensor | None = None
        if self.use_gru:
            if hx is None:
                hx = self.initial_hidden(batch_size=obs.shape[0], device=obs.device)
            gru_out, next_hx = self.gru(hidden.unsqueeze(1), hx)
            mem = torch.tanh(self.mem_proj(gru_out.squeeze(1)))
            hidden = hidden + torch.sigmoid(self.mem_gate) * mem

        return self.policy_head(hidden), self.value_head(hidden).squeeze(-1), next_hx

    def forward(
        self,
        obs: torch.Tensor,
        telemetry: torch.Tensor | None = None,
        hx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute action logits and scalar state values for normalized [0, 1] inputs."""
        logits, values, _ = self.forward_with_state(obs, telemetry, hx=hx)
        return logits, values

    @torch.no_grad()
    def act(
        self,
        obs: np.ndarray,
        device: torch.device,
        telemetry: np.ndarray | None = None,
        deterministic: bool = False,
        exploration_eps: float = 0.0,
        action_bias: np.ndarray | None = None,
        forbidden_action: int | None = None,
        temperature: float = 1.0,
        forbidden_actions: tuple[int, ...] = (),
        logit_clip: float | None = None,
        hx: torch.Tensor | None = None,
        return_hx: bool = False,
    ) -> tuple[int, float, float] | tuple[int, float, float, torch.Tensor | None]:
        """Select a single action from `(C, H, W)` obs, optional telemetry, and optional GRU state."""
        obs_t = torch.from_numpy(obs).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
        tel_t = (
            torch.from_numpy(telemetry).unsqueeze(0).to(device=device, dtype=torch.float32)
            if telemetry is not None
            else None
        )
        logits, value, next_hx = self.forward_with_state(obs_t, tel_t, hx=hx)
        if logit_clip is not None:
            logits = torch.clamp(logits, -float(logit_clip), float(logit_clip))
        if temperature != 1.0:
            logits = logits / max(0.1, float(temperature))
        if action_bias is not None and action_bias.shape[0] == logits.shape[-1]:
            logits = logits + torch.from_numpy(action_bias).unsqueeze(0).to(
                device=device, dtype=logits.dtype
            )
        blocked_set = set(forbidden_actions)
        if forbidden_action is not None:
            blocked_set.add(forbidden_action)
        if blocked_set:
            logits = logits.clone()
            for idx in blocked_set:
                if 0 <= idx < logits.shape[-1]:
                    logits[0, idx] = -1e9
        dist = Categorical(logits=logits)
        if deterministic:
            action = torch.argmax(logits, dim=-1)
        elif exploration_eps > 0.0 and float(torch.rand(1).item()) < exploration_eps:
            choices = [i for i in range(self.num_actions) if i not in blocked_set] or list(
                range(self.num_actions)
            )
            picked = choices[int(torch.randint(0, len(choices), (1,)).item())]
            action = torch.tensor([picked], device=device, dtype=torch.long)
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        if return_hx:
            return int(action.item()), float(log_prob.item()), float(value.item()), next_hx
        return int(action.item()), float(log_prob.item()), float(value.item())

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        telemetry: torch.Tensor | None = None,
        action_masks: torch.Tensor | None = None,
        hx: torch.Tensor | None = None,
        logit_clip: float | None = None,
        temperature: float = 1.0,
        action_biases: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(log_prob, entropy, value)` matching live masking/temperature when provided."""
        logits, values = self.forward(obs, telemetry, hx=hx)
        if logit_clip is not None:
            logits = torch.clamp(logits, -float(logit_clip), float(logit_clip))
        if temperature != 1.0:
            logits = logits / max(0.1, float(temperature))
        if action_biases is not None:
            logits = logits + action_biases
        if action_masks is not None:
            logits = logits.masked_fill(~action_masks, -1e9)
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
        "use_gru": model.use_gru,
        "state_dict": model.state_dict(),
        "metadata": metadata or {},
    }
    torch.save(payload, out)
    return out


def _upgrade_legacy_state_dict(
    old_sd: dict[str, torch.Tensor],
    model: FighterActorCritic,
) -> None:
    """Load legacy (e.g. 6-dim MLP) weights into upgraded GRU+14-dim model without losing behavior."""
    new_sd = model.state_dict()
    for key, val in old_sd.items():
        if key not in new_sd:
            continue
        if new_sd[key].shape == val.shape:
            new_sd[key].copy_(val)
        elif key == "telemetry_proj.0.weight" and val.ndim == 2 and new_sd[key].ndim == 2:
            # Copy old telemetry weights into leading columns, zero-init new sensor columns
            cols = min(val.shape[1], new_sd[key].shape[1])
            new_sd[key].zero_()
            new_sd[key][:, :cols].copy_(val[:, :cols])
    if "mem_gate" in new_sd and "mem_gate" not in old_sd:
        # Start residual GRU gate small so migrated checkpoints retain their trained policy at step 1
        new_sd["mem_gate"].fill_(-3.5)
    model.load_state_dict(new_sd)


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
    upgrade_legacy: bool = True,
) -> tuple[FighterActorCritic, dict[str, Any]]:
    """Load a `FighterActorCritic` checkpoint, transparently upgrading legacy weights if needed."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    old_sd = ckpt["state_dict"]
    old_tel_dim = int(ckpt.get("telemetry_dim", 6))
    has_gru = bool(ckpt.get("use_gru", "gru.weight_ih_l0" in old_sd))

    if upgrade_legacy and (old_tel_dim < TELEMETRY_DIM or not has_gru):
        model = FighterActorCritic(
            in_channels=int(ckpt["in_channels"]),
            num_actions=int(ckpt["num_actions"]),
            telemetry_dim=TELEMETRY_DIM,
            use_gru=True,
        ).to(device)
        _upgrade_legacy_state_dict(old_sd, model)
        return model, dict(ckpt.get("metadata", {}))

    model = FighterActorCritic(
        in_channels=int(ckpt["in_channels"]),
        num_actions=int(ckpt["num_actions"]),
        telemetry_dim=old_tel_dim,
        use_gru=has_gru,
    ).to(device)
    model.load_state_dict(old_sd)
    return model, dict(ckpt.get("metadata", {}))
