"""Behavioral Cloning (supervised pre-training) from human/recorded demos."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from gaimer.env.fighting_env import TELEMETRY_DIM
from gaimer.input.actions import FightAction
from gaimer.training.dataset import DemoDataset
from gaimer.training.networks import (
    FighterActorCritic,
    resolve_device,
    save_checkpoint,
)


@dataclass(frozen=True)
class BCResult:
    epochs: int
    samples: int
    final_loss: float
    accuracy: float
    checkpoint_path: Path


def train_behavioral_cloning(
    recordings_dir: str | Path,
    checkpoint_out: str | Path,
    frame_stack: int = 4,
    epochs: int = 10,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    device_pref: str = "auto",
) -> BCResult:
    """Train policy weights via Cross-Entropy on recorded demonstrations."""
    dataset = DemoDataset(recordings_dir)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    device = resolve_device(device_pref)

    model = FighterActorCritic(
        in_channels=frame_stack,
        num_actions=len(FightAction),
        telemetry_dim=TELEMETRY_DIM,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    final_loss = 0.0
    accuracy = 0.0
    model.train()
    for _ in range(epochs):
        total_loss = 0.0
        correct = 0
        total = 0
        for obs_batch, tel_batch, act_batch in loader:
            obs_batch = obs_batch.to(device)
            tel_batch = tel_batch.to(device)
            act_batch = act_batch.to(device)

            logits, _ = model(obs_batch, tel_batch)
            loss = criterion(logits, act_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item()) * act_batch.size(0)
            correct += int((logits.argmax(dim=-1) == act_batch).sum().item())
            total += int(act_batch.size(0))

        final_loss = total_loss / max(1, total)
        accuracy = correct / max(1, total)

    saved = save_checkpoint(
        checkpoint_out,
        model,
        metadata={"stage": "behavioral_cloning", "accuracy": accuracy, "loss": final_loss},
    )
    return BCResult(
        epochs=epochs,
        samples=len(dataset),
        final_loss=final_loss,
        accuracy=accuracy,
        checkpoint_path=saved,
    )
