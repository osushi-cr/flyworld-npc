import numpy as np

from flyworld.environment import Observation
from flyworld.observation import encode_observation
from flyworld.types import AgentState


def test_encoder_returns_channels_and_internal_vector():
    observation = Observation(
        local_view=np.zeros((5, 5), dtype=np.int8),
        internal_state=AgentState(0.2, 0.8, 0.1, 0.5, 7),
    )
    encoded = encode_observation(observation)
    assert encoded.tiles.shape == (7, 5, 5)
    assert encoded.internal.shape == (5,)
    assert encoded.internal.min().item() >= 0.0
    assert encoded.internal.max().item() <= 1.0
