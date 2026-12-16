"""Dataset loader for recorded `.npz` fighting-game demonstrations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class DemoDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Loads compressed demonstration episodes for Behavioral Cloning."""

    def __init__(self, recordings_dir: str | Path) -> None:
        root = Path(recordings_dir)
        files = sorted(root.glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"No .npz demonstration files found in {root}")

        obs_list: list[np.ndarray] = []
        act_list: list[np.ndarray] = []
        for path in files:
            with np.load(path) as data:
                obs_list.append(data["observations"])
                act_list.append(data["actions"])

        self.observations = np.concatenate(obs_list, axis=0)
        self.actions = np.concatenate(act_list, axis=0)

    def __len__(self) -> int:
        return int(self.actions.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        obs = torch.from_numpy(self.observations[index]).float() / 255.0
        act = torch.tensor(self.actions[index], dtype=torch.long)
        return obs, act
