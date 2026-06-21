import torch

from flyworld.models.flyworld import FlyWorldModel, MaskedLinear, build_ablation


def test_masked_linear_keeps_forbidden_weights_zero():
    mask = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    layer = MaskedLinear(2, 2, mask)
    output = layer(torch.ones(1, 2)).sum()
    output.backward()
    assert layer.weight.grad[0, 1].item() == 0.0
    assert layer.weight.grad[1, 0].item() == 0.0


def test_flyworld_has_fast_and_slow_recurrent_state():
    model = FlyWorldModel()
    output = model(
        tiles=torch.zeros(2, 4, 7, 5, 5),
        internal=torch.zeros(2, 4, 5),
        actions=torch.zeros(2, 4, dtype=torch.long),
    )
    fast, slow = output.state.tensors
    assert fast.shape == (2, 32)
    assert slow.shape == (2, 32)
    assert output.latent.shape == (2, 4, 64)


def test_action_competition_produces_eight_logits():
    model = FlyWorldModel()
    assert model.policy_logits(torch.zeros(3, 64)).shape == (3, 8)


def test_connection_graph_reports_expected_sparse_density():
    graph = FlyWorldModel().connection_graph()
    assert abs(graph["fast_mask_density"] - 0.25) <= 0.03
    assert abs(graph["slow_mask_density"] - 0.25) <= 0.03
    assert graph["excitatory_edges"] > 0
    assert graph["inhibitory_edges"] > 0


def test_dense_ablation_only_changes_masks():
    model = build_ablation("dense")
    assert model.fast_update.mask.min().item() == 1.0
    assert model.slow_update.mask.min().item() == 1.0
    assert model.fast_update_rate == 0.65
    assert model.slow_update_rate == 0.05


def test_no_recurrence_ablation_sets_flag():
    model = build_ablation("no_recurrence")
    assert model.use_recurrence is False
    assert model.inhibition_enabled is True


def test_no_inhibition_ablation_disables_competition():
    model = build_ablation("no_inhibition")
    assert model.inhibition_enabled is False
    assert model.use_recurrence is True


def test_single_timescale_ablation_equalizes_update_rates():
    model = build_ablation("single_timescale")
    assert model.fast_update_rate == model.slow_update_rate == 0.65
