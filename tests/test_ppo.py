import torch
import numpy as np

from flyworld.models.lstm import LSTMWorldModel
from flyworld.models.transformer import TransformerWorldModel
from flyworld.config import load_environment_config
from flyworld.environment import FlyWorldEnv
from flyworld.training.ppo import (
    ActorCritic,
    RolloutBuffer,
    freeze_world_model_for_policy,
    ppo_update,
    preventive_eating_bonus,
)
from flyworld.training.ppo import collect_rollout
from pathlib import Path
from flyworld.environment import Observation, StepResult
from flyworld.types import Action, AgentState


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


def test_transformer_rollout_preserves_fixed_history_window():
    model = TransformerWorldModel(history_length=4)
    policy = ActorCritic(model, latent_size=64)
    env = FlyWorldEnv(load_environment_config(Path("configs/environment.yaml")))
    rollout = collect_rollout(env, policy, model, steps=6)
    assert rollout.latents.shape == (6, 64)


def test_freeze_world_model_keeps_policy_head_trainable():
    model = LSTMWorldModel()
    freeze_world_model_for_policy(model)
    assert model.policy_head.weight.requires_grad is True
    assert model.rnn.weight_ih_l0.requires_grad is False


def make_eating_transition(hunger: float, invalid: bool = False):
    observation = Observation(
        local_view=np.zeros((5, 5), dtype=np.int8),
        internal_state=AgentState(hunger, 0.8, 0.0, 0.1, int(Action.WAIT)),
    )
    result = StepResult(
        observation=observation,
        reward=0.0,
        terminated=False,
        truncated=False,
        info={"invalid_action": invalid},
    )
    return observation, result


def test_preventive_eating_bonus_applies_only_in_target_range():
    observation, result = make_eating_transition(0.5)
    assert preventive_eating_bonus(
        observation, Action.EAT, result, amount=0.10
    ) == 0.10
    observation, result = make_eating_transition(0.799)
    assert preventive_eating_bonus(
        observation, Action.EAT, result, amount=0.10
    ) == 0.10


def test_preventive_eating_bonus_excludes_boundaries_invalid_and_other_actions():
    for hunger in (0.499, 0.8):
        observation, result = make_eating_transition(hunger)
        assert preventive_eating_bonus(
            observation, Action.EAT, result, amount=0.10
        ) == 0.0
    observation, result = make_eating_transition(0.6, invalid=True)
    assert preventive_eating_bonus(
        observation, Action.EAT, result, amount=0.10
    ) == 0.0
    observation, result = make_eating_transition(0.6)
    assert preventive_eating_bonus(
        observation, Action.WAIT, result, amount=0.10
    ) == 0.0
