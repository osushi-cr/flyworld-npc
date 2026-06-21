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
        return FlyWorldModel(density=1.0 - values["sparsity"])
    raise ValueError(f"unknown model: {name}")
