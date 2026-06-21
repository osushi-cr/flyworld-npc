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
) -> dict[str, float]:
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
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


def collect_rollout(env, policy, world_model, steps: int, device="cpu") -> RolloutBuffer:
    observation = env.reset(seed=0)
    state = None
    previous_action = torch.zeros(1, 1, dtype=torch.long, device=device)
    latents, actions, log_probs, rewards, dones, values = [], [], [], [], [], []
    for _ in range(steps):
        encoded = encode_observation(observation)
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
        result = env.step(Action(int(action.item())))
        latents.append(latent.squeeze(0).detach())
        actions.append(action.squeeze(0).detach())
        log_probs.append(distribution.log_prob(action).squeeze(0).detach())
        rewards.append(result.reward)
        dones.append(result.terminated or result.truncated)
        values.append(value.squeeze(0).detach())
        observation = result.observation
        previous_action = action.view(1, 1)
        if result.terminated or result.truncated:
            observation = env.reset(seed=0)
            state = None
            previous_action = torch.zeros(1, 1, dtype=torch.long, device=device)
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
