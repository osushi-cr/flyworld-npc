import torch
from torch import nn

from .base import WorldModelState
from .heads import (
    FactorizedPredictionHeads,
    LowRankPredictionHeads,
    PredictionHeads,
)


class MaskedLinear(nn.Linear):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        mask: torch.Tensor,
        signs: torch.Tensor | None = None,
    ):
        super().__init__(in_features, out_features)
        if mask.shape != self.weight.shape:
            raise ValueError("mask shape must match weight shape")
        self.register_buffer("mask", mask.float())
        sign_matrix = signs if signs is not None else torch.ones_like(mask)
        if sign_matrix.shape != mask.shape:
            raise ValueError("signs shape must match mask shape")
        self.register_buffer("signs", sign_matrix.float())

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        effective = self.weight.abs() * self.mask * self.signs
        return nn.functional.linear(inputs, effective, self.bias)


def deterministic_mask(
    rows: int, columns: int, density: float, seed: int
) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return (torch.rand(rows, columns, generator=generator) < density).float()


def dale_signs(rows: int, columns: int, excitatory_fraction: float = 0.75):
    excitatory_rows = int(rows * excitatory_fraction)
    row_signs = torch.ones(rows, 1)
    row_signs[excitatory_rows:] = -1.0
    return row_signs.expand(rows, columns).clone()


class FlyWorldModel(nn.Module):
    def __init__(
        self,
        density: float = 0.25,
        use_recurrence: bool = True,
        inhibition_enabled: bool = True,
        fast_update_rate: float = 0.65,
        slow_update_rate: float = 0.05,
        perception_size: int = 32,
        fast_state_size: int = 32,
        slow_state_size: int = 32,
        value_size: int = 16,
        latent_size: int = 64,
        policy_value_size: int = 16,
        factorized_head_size: int | None = None,
        low_rank_head_rank: int | None = None,
    ):
        super().__init__()
        self.use_recurrence = use_recurrence
        self.inhibition_enabled = inhibition_enabled
        self.fast_update_rate = fast_update_rate
        self.slow_update_rate = slow_update_rate
        self.fast_state_size = fast_state_size
        self.slow_state_size = slow_state_size
        self.perception = nn.Sequential(
            nn.Flatten(),
            nn.Linear(7 * 5 * 5, perception_size),
            nn.ReLU(),
        )
        recurrent_input = (
            perception_size + 5 + fast_state_size + slow_state_size
        )
        self.fast_update = MaskedLinear(
            recurrent_input,
            fast_state_size,
            deterministic_mask(fast_state_size, recurrent_input, density, 1),
            dale_signs(fast_state_size, recurrent_input),
        )
        self.slow_update = MaskedLinear(
            recurrent_input,
            slow_state_size,
            deterministic_mask(slow_state_size, recurrent_input, density, 2),
            dale_signs(slow_state_size, recurrent_input),
        )
        state_size = fast_state_size + slow_state_size
        self.value = nn.Sequential(nn.Linear(state_size, value_size), nn.Tanh())
        self.latent_projection = nn.Linear(
            state_size + value_size, latent_size
        )
        self.prediction_action = nn.Embedding(8, latent_size)
        self.policy_value = nn.Sequential(
            nn.Linear(latent_size, policy_value_size), nn.Tanh()
        )
        self.inhibition = nn.Parameter(torch.full((8, 8), -0.1))
        self.action_readout = nn.Linear(policy_value_size, 8)
        if low_rank_head_rank is not None:
            self.heads = LowRankPredictionHeads(latent_size, low_rank_head_rank)
        elif factorized_head_size is not None:
            self.heads = FactorizedPredictionHeads(
                latent_size, factorized_head_size
            )
        else:
            self.heads = PredictionHeads(latent_size)

    def initial_state(self, batch_size, device):
        return WorldModelState(
            (
                torch.zeros(batch_size, self.fast_state_size, device=device),
                torch.zeros(batch_size, self.slow_state_size, device=device),
            )
        )

    def policy_logits(self, latent: torch.Tensor) -> torch.Tensor:
        value = self.policy_value(latent)
        raw = self.action_readout(value)
        if not self.inhibition_enabled:
            return raw
        inhibitory = torch.softmax(raw, dim=-1) @ self.inhibition.abs()
        return raw - inhibitory

    def policy_parameters(self):
        yield from self.policy_value.parameters()
        yield from self.action_readout.parameters()
        yield self.inhibition

    def forward(self, tiles, internal, actions, state=None):
        batch, sequence = tiles.shape[:2]
        state = state or self.initial_state(batch, tiles.device)
        fast, slow = state.tensors
        latents = []
        for step in range(sequence):
            if not self.use_recurrence:
                fast = torch.zeros_like(fast)
                slow = torch.zeros_like(slow)
            perception = self.perception(tiles[:, step])
            joined = torch.cat(
                [
                    perception,
                    internal[:, step],
                    fast,
                    slow,
                ],
                dim=-1,
            )
            fast_candidate = torch.tanh(self.fast_update(joined))
            slow_candidate = torch.tanh(self.slow_update(joined))
            fast = (
                (1.0 - self.fast_update_rate) * fast
                + self.fast_update_rate * fast_candidate
            )
            slow = (
                (1.0 - self.slow_update_rate) * slow
                + self.slow_update_rate * slow_candidate
            )
            value = self.value(torch.cat([fast, slow], dim=-1))
            latents.append(
                self.latent_projection(torch.cat([fast, slow, value], dim=-1))
            )
        latent = torch.stack(latents, dim=1)
        return self.predict_from_latent(
            latent,
            actions,
            WorldModelState((fast, slow)),
        )

    def predict_from_latent(self, latent, actions, state):
        output = self.heads(latent + self.prediction_action(actions), state)
        output.latent = latent
        return output

    def connection_graph(self) -> dict:
        recurrent_masks = [self.fast_update.mask, self.slow_update.mask]
        recurrent_signs = [self.fast_update.signs, self.slow_update.signs]
        excitatory_edges = sum(
            int(((mask > 0) & (signs > 0)).sum().item())
            for mask, signs in zip(recurrent_masks, recurrent_signs)
        )
        recurrent_inhibitory_edges = sum(
            int(((mask > 0) & (signs < 0)).sum().item())
            for mask, signs in zip(recurrent_masks, recurrent_signs)
        )
        return {
            "modules": [
                "perception",
                "fast_state",
                "slow_state",
                "value",
                "action",
            ],
            "fast_mask_density": float(self.fast_update.mask.mean()),
            "slow_mask_density": float(self.slow_update.mask.mean()),
            "fast_update_rate": self.fast_update_rate,
            "slow_update_rate": self.slow_update_rate,
            "excitatory_edges": excitatory_edges,
            "inhibitory_edges": recurrent_inhibitory_edges
            + (int(self.inhibition.numel()) if self.inhibition_enabled else 0),
            "use_recurrence": self.use_recurrence,
        }


def build_ablation(name: str) -> FlyWorldModel:
    if name == "dense":
        return FlyWorldModel(density=1.0)
    if name == "no_recurrence":
        return FlyWorldModel(use_recurrence=False)
    if name == "no_inhibition":
        return FlyWorldModel(inhibition_enabled=False)
    if name == "single_timescale":
        return FlyWorldModel(slow_update_rate=0.65)
    raise ValueError(f"unknown ablation: {name}")
