from pathlib import Path

import numpy as np
import torch

from flyworld.config import load_environment_config
from flyworld.seed import set_global_seed
from flyworld.types import Action


def test_environment_config_matches_spec():
    config = load_environment_config(Path("configs/environment.yaml"))
    assert config.width == 32
    assert config.height == 32
    assert config.view_size == 5
    assert config.max_steps == 2_000
    assert config.food_respawn_steps == 40
    assert config.day_night_period == 200


def test_action_space_has_exactly_eight_actions():
    assert list(Action) == [
        Action.MOVE_UP,
        Action.MOVE_DOWN,
        Action.MOVE_LEFT,
        Action.MOVE_RIGHT,
        Action.EAT,
        Action.DRINK,
        Action.REST,
        Action.WAIT,
    ]


def test_global_seed_repeats_numpy_and_torch_values():
    set_global_seed(7)
    first = (np.random.rand(), torch.rand(1).item())
    set_global_seed(7)
    second = (np.random.rand(), torch.rand(1).item())
    assert first == second
