from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .environment import Observation


@dataclass(frozen=True)
class EncodedObservation:
    tiles: torch.Tensor
    internal: torch.Tensor


def encode_observation(observation: Observation) -> EncodedObservation:
    tile_ids = torch.as_tensor(observation.local_view, dtype=torch.long)
    tiles = F.one_hot(tile_ids, num_classes=7).permute(2, 0, 1).float()
    state = observation.internal_state
    internal = torch.tensor(
        [
            state.hunger,
            state.energy,
            state.injury,
            state.time_phase,
            state.previous_action / 7.0,
        ],
        dtype=torch.float32,
    )
    return EncodedObservation(tiles=tiles, internal=internal)
