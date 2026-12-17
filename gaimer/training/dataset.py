"""Dataset loader for recorded `.npz` fighting-game demonstrations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from gaimer.env.fighting_env import TELEMETRY_DIM


class DemoDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Loads compressed demonstration episodes for Behavioral Cloning."""

    def __init__(self, recordings_dir: str | Path) -> None:
        root = Path(recordings_dir)
        files = sorted(root.glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"No .npz demonstration files found in {root}")

        obs_list: list[np.ndarray] = []
        tel_list: list[np.ndarray] = []
        act_list: list[np.ndarray] = []
        for path in files:
            with np.load(path) as data:
                obs_arr = data["observations"]
                obs_list.append(obs_arr)
                act_list.append(data["actions"])
                if "telemetry" in data:
                    tel_arr = data["telemetry"].astype(np.float32, copy=False)
                    if tel_arr.shape[1] < TELEMETRY_DIM:
                        pad = np.zeros((tel_arr.shape[0], TELEMETRY_DIM - tel_arr.shape[1]), dtype=np.float32)
                        tel_arr = np.concatenate([tel_arr, pad], axis=1)
                    elif tel_arr.shape[1] > TELEMETRY_DIM:
                        tel_arr = tel_arr[:, :TELEMETRY_DIM]
                    tel_list.append(tel_arr)
                else:
                    tel_list.append(np.zeros((obs_arr.shape[0], TELEMETRY_DIM), dtype=np.float32))

        self.observations = np.concatenate(obs_list, axis=0)
        self.telemetry = np.concatenate(tel_list, axis=0)
        self.actions = np.concatenate(act_list, axis=0)

    def __len__(self) -> int:
        return int(self.actions.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        obs = torch.from_numpy(self.observations[index]).float() / 255.0
        tel = torch.from_numpy(self.telemetry[index]).float()
        act = torch.tensor(self.actions[index], dtype=torch.long)
        return obs, tel, act
