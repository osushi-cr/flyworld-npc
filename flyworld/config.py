from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class RewardConfig:
    survival: float
    recovery_max: float
    injury: float
    death: float
    invalid_action: float
    purposeless_wait: float


@dataclass(frozen=True)
class EnvironmentConfig:
    width: int
    height: int
    view_size: int
    max_steps: int
    food_respawn_steps: int
    day_night_period: int
    rewards: RewardConfig


def load_environment_config(path: Path) -> EnvironmentConfig:
    raw = yaml.safe_load(path.read_text())
    rewards = RewardConfig(**raw.pop("rewards"))
    config = EnvironmentConfig(rewards=rewards, **raw)
    if config.view_size != 5:
        raise ValueError("view_size must be the spec-defined value 5")
    return config
