import torch

from flyworld.checkpoint import load_checkpoint, save_checkpoint
from flyworld.models.lstm import LSTMWorldModel
from flyworld.seed import set_global_seed


def test_checkpoint_restores_model_optimizer_and_rng(tmp_path):
    set_global_seed(9)
    model = LSTMWorldModel()
    optimizer = torch.optim.Adam(model.parameters())
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(
        path,
        model,
        optimizer,
        epoch=3,
        environment_state={"step": 12},
    )
    expected_random = torch.rand(1)
    payload = load_checkpoint(path, model, optimizer)
    actual_random = torch.rand(1)
    assert torch.equal(actual_random, expected_random)
    assert payload["epoch"] == 3
    assert payload["environment_state"] == {"step": 12}
