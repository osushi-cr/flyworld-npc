from pathlib import Path

import yaml

from .flyworld import FlyWorldModel
from .lstm import LSTMWorldModel
from .transformer import TransformerWorldModel


def create_world_model(
    name: str,
    config_path: Path = Path("configs/models.yaml"),
):
    config = yaml.safe_load(config_path.read_text())
    if name == "lstm":
        values = config["lstm"]
        return LSTMWorldModel(
            hidden_size=values["hidden_size"],
            encoder_size=values["encoder_size"],
        )
    if name == "transformer":
        values = config["transformer"]
        return TransformerWorldModel(
            d_model=values["d_model"],
            history_length=config["history_length"],
            layers=values["layers"],
        )
    if name == "flyworld":
        values = config["flyworld"]
        return FlyWorldModel(
            density=1.0 - values["sparsity"],
            perception_size=values["perception_size"],
            fast_state_size=values["fast_state_size"],
            slow_state_size=values["slow_state_size"],
            value_size=values["value_size"],
            latent_size=config["latent_size"],
        )
    if name == "flyworld_compact":
        values = config["flyworld_compact"]
        return FlyWorldModel(
            density=1.0 - values["sparsity"],
            perception_size=values["perception_size"],
            fast_state_size=values["fast_state_size"],
            slow_state_size=values["slow_state_size"],
            value_size=values["value_size"],
            latent_size=config["latent_size"],
            policy_value_size=values["policy_value_size"],
            factorized_head_size=values["factorized_head_size"],
        )
    if name == "flyworld_compact_low_rank":
        values = config["flyworld_compact_low_rank"]
        return FlyWorldModel(
            density=1.0 - values["sparsity"],
            perception_size=values["perception_size"],
            fast_state_size=values["fast_state_size"],
            slow_state_size=values["slow_state_size"],
            value_size=values["value_size"],
            latent_size=config["latent_size"],
            policy_value_size=values["policy_value_size"],
            low_rank_head_rank=values["low_rank_head_rank"],
        )
    raise ValueError(f"unknown model: {name}")
