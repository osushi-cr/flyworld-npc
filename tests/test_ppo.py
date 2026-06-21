import torch

from flyworld.models.lstm import LSTMWorldModel
from flyworld.training.ppo import ActorCritic, RolloutBuffer, ppo_update


def make_rollout():
    torch.manual_seed(0)
    return RolloutBuffer(
        latents=torch.randn(8, 64),
        actions=torch.randint(0, 8, (8,)),
        old_log_probs=torch.full((8,), -2.0),
        returns=torch.linspace(-1.0, 1.0, 8),
        advantages=torch.linspace(-1.0, 1.0, 8),
    )


def test_actor_critic_returns_action_distribution_and_value():
    policy = ActorCritic(world_model=LSTMWorldModel(), latent_size=64)
    distribution, value = policy(torch.zeros(3, 64))
    assert distribution.logits.shape == (3, 8)
    assert value.shape == (3,)


def test_one_ppo_update_changes_policy_parameters():
    policy = ActorCritic(world_model=LSTMWorldModel(), latent_size=64)
    before = [parameter.detach().clone() for parameter in policy.parameters()]
    metrics = ppo_update(policy, make_rollout(), epochs=2, minibatch_size=4)
    assert metrics["loss"] == metrics["loss"]
    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, policy.parameters())
    )
