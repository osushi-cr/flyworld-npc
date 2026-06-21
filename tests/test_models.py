import pytest
import torch

from flyworld.models.base import WorldModelOutput
from flyworld.models.flyworld import FlyWorldModel
from flyworld.models.heads import (
    FactorizedPredictionHeads,
    LowRankPredictionHeads,
    PredictionHeads,
    world_model_loss,
)
from flyworld.models.lstm import LSTMWorldModel
from flyworld.models.transformer import TransformerWorldModel
from flyworld.models.factory import create_world_model
from flyworld.evaluation.profiler import (
    count_trainable_parameters,
    validate_parameter_budget,
)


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


def test_factorized_prediction_heads_return_all_spec_targets():
    heads = FactorizedPredictionHeads(latent_size=64, cell_size=16)
    output = heads(torch.zeros(2, 3, 64))
    assert isinstance(output, WorldModelOutput)
    assert output.next_tiles_logits.shape == (2, 3, 7, 5, 5)
    assert output.next_internal.shape == (2, 3, 5)
    assert output.reward.shape == (2, 3)
    assert output.death_risk_logits.shape == (2, 3)


def test_low_rank_prediction_heads_return_all_spec_targets():
    heads = LowRankPredictionHeads(latent_size=64, rank=15)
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


@pytest.mark.parametrize("model_cls", [LSTMWorldModel, TransformerWorldModel])
def test_baseline_models_implement_common_shapes(model_cls):
    model = model_cls()
    output = model(
        tiles=torch.zeros(2, 4, 7, 5, 5),
        internal=torch.zeros(2, 4, 5),
        actions=torch.zeros(2, 4, dtype=torch.long),
    )
    assert output.latent.shape == (2, 4, 64)
    assert output.next_tiles_logits.shape == (2, 4, 7, 5, 5)
    assert model.policy_logits(output.latent).shape == (2, 4, 8)


def test_transformer_is_causal():
    model = TransformerWorldModel().eval()
    tiles = torch.zeros(1, 4, 7, 5, 5)
    internal = torch.zeros(1, 4, 5)
    actions = torch.zeros(1, 4, dtype=torch.long)
    first = model(tiles, internal, actions).latent[:, :2]
    tiles[:, 3] = 1.0
    second = model(tiles, internal, actions).latent[:, :2]
    assert torch.allclose(first, second, atol=1e-6)


def test_default_models_share_five_percent_parameter_budget():
    counts = {
        "flyworld": count_trainable_parameters(FlyWorldModel()),
        "lstm": count_trainable_parameters(LSTMWorldModel()),
        "transformer": count_trainable_parameters(TransformerWorldModel()),
    }
    validate_parameter_budget(counts, tolerance=0.05)


def test_compact_flyworld_uses_at_most_thirty_percent_of_baseline_parameters():
    compact = count_trainable_parameters(create_world_model("flyworld_compact"))
    baseline = max(
        count_trainable_parameters(LSTMWorldModel()),
        count_trainable_parameters(TransformerWorldModel()),
    )
    assert compact <= 0.30 * baseline


def test_compact_flyworld_implements_common_shapes():
    model = create_world_model("flyworld_compact")
    output = model(
        tiles=torch.zeros(2, 4, 7, 5, 5),
        internal=torch.zeros(2, 4, 5),
        actions=torch.zeros(2, 4, dtype=torch.long),
    )
    assert output.latent.shape == (2, 4, 64)
    assert output.next_tiles_logits.shape == (2, 4, 7, 5, 5)
    assert model.policy_logits(output.latent).shape == (2, 4, 8)


def test_low_rank_compact_model_stays_within_diagnostic_budget():
    model = create_world_model("flyworld_compact_low_rank")
    assert count_trainable_parameters(model) == 9466
    assert count_trainable_parameters(model) <= 9623
    assert isinstance(model.heads, LowRankPredictionHeads)


@pytest.mark.parametrize(
    "model_cls",
    [LSTMWorldModel, TransformerWorldModel, FlyWorldModel],
)
def test_policy_latent_is_not_circularly_conditioned_on_current_action(model_cls):
    model = model_cls().eval()
    tiles = torch.zeros(1, 3, 7, 5, 5)
    internal = torch.zeros(1, 3, 5)
    first = model(tiles, internal, torch.zeros(1, 3, dtype=torch.long))
    second = model(tiles, internal, torch.ones(1, 3, dtype=torch.long))
    assert torch.allclose(first.latent, second.latent, atol=1e-6)
    assert not torch.allclose(first.reward, second.reward)


def test_model_factory_uses_checked_in_model_config():
    assert create_world_model("lstm").hidden_size == 40
    assert create_world_model("transformer").history_length == 16
    assert abs(
        create_world_model("flyworld").fast_update.mask.float().mean().item()
        - 0.25
    ) <= 0.03
    compact = create_world_model("flyworld_compact")
    assert compact.fast_update.out_features == 8
    assert isinstance(compact.heads, FactorizedPredictionHeads)
