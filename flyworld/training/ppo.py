from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from flyworld.observation import encode_observation
from flyworld.types import Action


@dataclass
class RolloutBuffer:
    latents: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor


class ActorCritic(nn.Module):
    def __init__(self, world_model: nn.Module, latent_size: int):
        super().__init__()
        self.world_model = world_model
        self.critic = nn.Sequential(
            nn.Linear(latent_size, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, latent):
        return (
            Categorical(logits=self.world_model.policy_logits(latent)),
            self.critic(latent).squeeze(-1),
        )


def preventive_eating_bonus(
    observation,
    action: Action,
    result,
    amount: float,
) -> float:
    hunger = observation.internal_state.hunger
    if (
        action == Action.EAT
        and not result.info["invalid_action"]
        and 0.5 <= hunger < 0.8
    ):
        return amount
    return 0.0


def freeze_world_model_for_policy(world_model: nn.Module) -> None:
    for parameter in world_model.parameters():
        parameter.requires_grad = False
    for parameter in world_model.policy_parameters():
        parameter.requires_grad = True


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    advantages = torch.zeros_like(rewards)
    carry = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
    for index in reversed(range(len(rewards))):
        following = next_value if index == len(rewards) - 1 else values[index + 1]
        active = 1.0 - dones[index].float()
        delta = rewards[index] + gamma * following * active - values[index]
        carry = delta + gamma * gae_lambda * active * carry
        advantages[index] = carry
    return advantages, advantages + values


def ppo_update(
    policy: ActorCritic,
    rollout: RolloutBuffer,
    epochs: int = 4,
    minibatch_size: int = 64,
    learning_rate: float = 3e-4,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    optimizer = optimizer or torch.optim.Adam(policy.parameters(), lr=learning_rate)
    advantages = rollout.advantages
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    losses = []
    for _ in range(epochs):
        permutation = torch.randperm(len(rollout.actions))
        for start in range(0, len(permutation), minibatch_size):
            indices = permutation[start : start + minibatch_size]
            distribution, values = policy(rollout.latents[indices])
            new_log_probs = distribution.log_prob(rollout.actions[indices])
            ratio = (new_log_probs - rollout.old_log_probs[indices]).exp()
            unclipped = ratio * advantages[indices]
            clipped = ratio.clamp(0.8, 1.2) * advantages[indices]
            actor_loss = -torch.minimum(unclipped, clipped).mean()
            value_loss = nn.functional.mse_loss(values, rollout.returns[indices])
            entropy = distribution.entropy().mean()
            loss = actor_loss + 0.5 * value_loss - 0.01 * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(loss.detach().item())
    return {"loss": float(np.mean(losses))}


def collect_rollout(
    env,
    policy,
    world_model,
    steps: int,
    device="cpu",
    seed: int = 0,
    scenario: str | None = None,
    preventive_eating_bonus_amount: float = 0.0,
) -> RolloutBuffer:
    observation = env.reset(seed=seed)
    if scenario:
        env.apply_shift(scenario)
        observation = env.observe()
    state = None
    previous_action = torch.zeros(1, 1, dtype=torch.long, device=device)
    tile_history: list[torch.Tensor] = []
    internal_history: list[torch.Tensor] = []
    action_history: list[torch.Tensor] = []
    latents, actions, log_probs, rewards, dones, values = [], [], [], [], [], []
    for _ in range(steps):
        encoded = encode_observation(observation)
        if hasattr(world_model, "history_length"):
            tile_history.append(encoded.tiles.to(device))
            internal_history.append(encoded.internal.to(device))
            action_history.append(previous_action.squeeze(0).squeeze(0))
            history_length = world_model.history_length
            output = world_model(
                torch.stack(tile_history[-history_length:]).unsqueeze(0),
                torch.stack(internal_history[-history_length:]).unsqueeze(0),
                torch.stack(action_history[-history_length:]).view(1, -1),
                None,
            )
        else:
            output = world_model(
                encoded.tiles.unsqueeze(0).unsqueeze(0).to(device),
                encoded.internal.unsqueeze(0).unsqueeze(0).to(device),
                previous_action,
                state,
            )
        state = output.state
        latent = output.latent[:, -1]
        distribution, value = policy(latent)
        action = distribution.sample()
        selected_action = Action(int(action.item()))
        result = env.step(selected_action)
        latents.append(latent.squeeze(0).detach())
        actions.append(action.squeeze(0).detach())
        log_probs.append(distribution.log_prob(action).squeeze(0).detach())
        rewards.append(
            result.reward
            + preventive_eating_bonus(
                observation,
                selected_action,
                result,
                preventive_eating_bonus_amount,
            )
        )
        dones.append(result.terminated or result.truncated)
        values.append(value.squeeze(0).detach())
        observation = result.observation
        previous_action = action.view(1, 1)
        if result.terminated or result.truncated:
            seed += 1
            observation = env.reset(seed=seed)
            if scenario:
                env.apply_shift(scenario)
                observation = env.observe()
            state = None
            previous_action = torch.zeros(1, 1, dtype=torch.long, device=device)
            tile_history.clear()
            internal_history.clear()
            action_history.clear()
    reward_tensor = torch.tensor(rewards, dtype=torch.float32, device=device)
    done_tensor = torch.tensor(dones, dtype=torch.bool, device=device)
    value_tensor = torch.stack(values)
    advantages, returns = compute_gae(
        reward_tensor,
        value_tensor,
        done_tensor,
        torch.zeros((), device=device),
    )
    return RolloutBuffer(
        latents=torch.stack(latents),
        actions=torch.stack(actions),
        old_log_probs=torch.stack(log_probs),
        returns=returns,
        advantages=advantages,
    )
