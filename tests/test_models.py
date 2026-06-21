import pytest
import torch

from flyworld.models.base import WorldModelOutput
from flyworld.models.heads import PredictionHeads, world_model_loss


def make_zero_batch(batch: int, sequence: int):
    return {
        "next_tile_ids": torch.zeros(batch, sequence, 5, 5, dtype=torch.long),
        "next_internal": torch.zeros(batch, sequence, 5),
        "reward": torch.zeros(batch, sequence),
        "death_within_horizon": torch.zeros(batch, sequence),
    }


def test_prediction_heads_return_all_spec_targets():
    heads = PredictionHeads(latent_size=64)
    output = heads(torch.zeros(2, 3, 64))
    assert isinstance(output, WorldModelOutput)
    assert output.next_tiles_logits.shape == (2, 3, 7, 5, 5)
    assert output.next_internal.shape == (2, 3, 5)
    assert output.reward.shape == (2, 3)
    assert output.death_risk_logits.shape == (2, 3)


def test_loss_contains_named_components_and_total():
    heads = PredictionHeads(latent_size=64)
    output = heads(torch.zeros(2, 3, 64))
    losses = world_model_loss(output, make_zero_batch(batch=2, sequence=3))
    assert set(losses) == {"tiles", "internal", "reward", "death", "total"}
    assert torch.isfinite(losses["total"])
