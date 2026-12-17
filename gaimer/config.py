"""Configuration schema and YAML loader for gAImer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class CaptureConfig:
    backend: str = "auto"  # auto | dxcam | mss | mock | sim
    target_fps: int = 30
    window_title: str = "Mortal Kombat 11"
    monitor_index: int = 1
    obs_width: int = 160
    obs_height: int = 90
    frame_stack: int = 4


@dataclass
class InputConfig:
    backend: str = "auto"  # auto | vgamepad | win_keyboard | linux_uinput | dry_run
    action_repeat_frames: int = 3
    default_hold_ms: int = 60
    default_facing: str = "right"  # right | left


@dataclass
class TrainingConfig:
    device: str = "auto"  # auto | cuda | cpu
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ppo_epochs: int = 4
    batch_size: int = 64
    rollout_steps: int = 512
    ent_coef: float = 0.02
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    exploration_eps: float = 0.0
    checkpoint_dir: str = "checkpoints"
    recordings_dir: str = "recordings"


@dataclass
class RewardConfig:
    damage_dealt_weight: float = 10.0
    damage_taken_weight: float = 8.0
    round_win_bonus: float = 5.0
    round_loss_penalty: float = 5.0
    time_step_penalty: float = 0.002
    block_success_bonus: float = 0.2
    initial_stance: str = "balanced"
    attack_attempt_bonus: float = 0.0
    stall_penalty: float = 0.0
    repeat_spam_penalty: float = 0.0
    combo_hit_bonus: float = 0.0
    fast_ko_bonus: float = 0.0


@dataclass
class OllamaConfig:
    enabled: bool = True
    base_url: str = "http://localhost:11434"
    vision_model: str = "qwen2.5vl:7b"
    text_model: str = "qwen2.5:7b"
    timeout_sec: float = 15.0
    coach_interval_sec: float = 8.0


@dataclass
class GaimerConfig:
    profile: str = "mk11"
    steam_app_id: str = "976310"
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    input: InputConfig = field(default_factory=InputConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    ollama: OllamaConfig = field(default_factory=OllamaConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge_dataclass(cls: type[Any], data: dict[str, Any] | None) -> Any:
    if not data:
        return cls()
    valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
    filtered = {k: v for k, v in data.items() if k in valid_fields}
    return cls(**filtered)


def load_config(path: str | Path | None = None) -> GaimerConfig:
    """Load a GaimerConfig from a YAML file, falling back to defaults."""
    if path is None:
        return GaimerConfig()
    cfg_path = Path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    return GaimerConfig(
        profile=raw.get("profile", "mk11"),
        steam_app_id=str(raw.get("steam_app_id", "976310")),
        capture=_merge_dataclass(CaptureConfig, raw.get("capture")),
        input=_merge_dataclass(InputConfig, raw.get("input")),
        training=_merge_dataclass(TrainingConfig, raw.get("training")),
        reward=_merge_dataclass(RewardConfig, raw.get("reward")),
        ollama=_merge_dataclass(OllamaConfig, raw.get("ollama")),
    )
