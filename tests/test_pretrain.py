import pytest
import torch

from flyworld.models.lstm import LSTMWorldModel
from flyworld.training.pretrain import (
    TrainingFailure,
    evaluate_epoch,
    train_epoch,
)


def make_batch(value: float = 0.0):
    return {
        "tiles": torch.zeros(2, 4, 7, 5, 5),
        "internal": torch.full((2, 4, 5), value),
        "action": torch.zeros(2, 4, dtype=torch.long),
        "next_tile_ids": torch.zeros(2, 4, 5, 5, dtype=torch.long),
        "next_internal": torch.full((2, 4, 5), value),
        "reward": torch.zeros(2, 4),
        "death_within_horizon": torch.zeros(2, 4),
    }


def test_training_updates_parameters_and_keeps_loss_finite():
    torch.manual_seed(0)
    model = LSTMWorldModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    metrics = train_epoch(model, [make_batch()] * 3, optimizer, device="cpu")
    after = list(model.parameters())
    assert torch.isfinite(torch.tensor(metrics["total"]))
    assert any(not torch.equal(old, new) for old, new in zip(before, after))
    assert torch.isfinite(
        torch.tensor(evaluate_epoch(model, [make_batch()], device="cpu")["total"])
    )


def test_nan_loss_raises_training_failure():
    model = LSTMWorldModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    batch = make_batch()
    batch["reward"][0, 0] = float("nan")
    with pytest.raises(TrainingFailure, match="non-finite loss"):
        train_epoch(model, [batch], optimizer, device="cpu")


def test_train_epoch_respects_max_batches():
    model = LSTMWorldModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    metrics = train_epoch(
        model,
        [make_batch()] * 5,
        optimizer,
        device="cpu",
        max_batches=2,
    )
    assert metrics["updates"] == 2


def test_evaluate_epoch_returns_named_loss_components():
    model = LSTMWorldModel()
    metrics = evaluate_epoch(model, [make_batch()], device="cpu")
    assert set(metrics) == {
        "tiles",
        "internal",
        "reward",
        "death",
        "total",
    }
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
