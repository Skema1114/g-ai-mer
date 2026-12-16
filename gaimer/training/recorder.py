"""Episode demonstration recorder for Behavioral Cloning and replay analysis."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from gaimer.env.fighting_env import TELEMETRY_DIM


@dataclass
class EpisodeRecorder:
    """Buffers `(obs, telemetry, action, reward, done)` transitions and writes `.npz` episodes."""

    output_dir: str | Path
    _obs: list[np.ndarray] = field(default_factory=list, init=False)
    _telemetry: list[np.ndarray] = field(default_factory=list, init=False)
    _actions: list[int] = field(default_factory=list, init=False)
    _rewards: list[float] = field(default_factory=list, init=False)
    _dones: list[bool] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.output_path = Path(self.output_dir)
        self.output_path.mkdir(parents=True, exist_ok=True)

    def add_step(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        done: bool,
        telemetry: np.ndarray | None = None,
    ) -> None:
        self._obs.append(obs.astype(np.uint8, copy=False))
        tel = (
            telemetry.astype(np.float32, copy=False)
            if telemetry is not None
            else np.zeros(TELEMETRY_DIM, dtype=np.float32)
        )
        self._telemetry.append(tel)
        self._actions.append(int(action))
        self._rewards.append(float(reward))
        self._dones.append(bool(done))

    def __len__(self) -> int:
        return len(self._actions)

    def flush(self, tag: str = "episode") -> Path | None:
        """Persist buffered transitions to disk and reset the internal buffer."""
        if not self._actions:
            return None
        stamp = int(time.time() * 1000)
        file_path = self.output_path / f"{tag}_{stamp}.npz"
        np.savez_compressed(
            file_path,
            observations=np.stack(self._obs, axis=0),
            telemetry=np.stack(self._telemetry, axis=0),
            actions=np.asarray(self._actions, dtype=np.int64),
            rewards=np.asarray(self._rewards, dtype=np.float32),
            dones=np.asarray(self._dones, dtype=bool),
        )
        self._obs.clear()
        self._telemetry.clear()
        self._actions.clear()
        self._rewards.clear()
        self._dones.clear()
        return file_path
