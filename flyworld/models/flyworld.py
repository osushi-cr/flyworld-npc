import torch
from torch import nn

from .base import WorldModelState
from .heads import PredictionHeads


class MaskedLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, mask: torch.Tensor):
        super().__init__(in_features, out_features)
        if mask.shape != self.weight.shape:
            raise ValueError("mask shape must match weight shape")
        self.register_buffer("mask", mask.float())

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return nn.functional.linear(inputs, self.weight * self.mask, self.bias)


def deterministic_mask(
    rows: int, columns: int, density: float, seed: int
) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return (torch.rand(rows, columns, generator=generator) < density).float()


class FlyWorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.perception = nn.Sequential(
            nn.Flatten(),
            nn.Linear(7 * 5 * 5, 32),
            nn.ReLU(),
        )
        self.action = nn.Embedding(8, 8)
        recurrent_input = 32 + 5 + 8 + 32 + 32
        self.fast_update = MaskedLinear(
            recurrent_input,
            32,
            deterministic_mask(32, recurrent_input, 0.25, 1),
        )
        self.slow_update = MaskedLinear(
            recurrent_input,
            32,
            deterministic_mask(32, recurrent_input, 0.25, 2),
        )
        self.value = nn.Sequential(nn.Linear(64, 16), nn.Tanh())
        self.latent_projection = nn.Linear(32 + 32 + 16, 64)
        self.policy_value = nn.Sequential(nn.Linear(64, 16), nn.Tanh())
        self.inhibition = nn.Parameter(torch.full((8, 8), -0.1))
        self.action_readout = nn.Linear(16, 8)
        self.heads = PredictionHeads(64)

    def initial_state(self, batch_size, device):
        return WorldModelState(
            (
                torch.zeros(batch_size, 32, device=device),
                torch.zeros(batch_size, 32, device=device),
            )
        )

    def policy_logits(self, latent: torch.Tensor) -> torch.Tensor:
        value = self.policy_value(latent)
        raw = self.action_readout(value)
        inhibitory = torch.softmax(raw, dim=-1) @ self.inhibition.abs()
        return raw - inhibitory

    def forward(self, tiles, internal, actions, state=None):
        batch, sequence = tiles.shape[:2]
        state = state or self.initial_state(batch, tiles.device)
        fast, slow = state.tensors
        latents = []
        for step in range(sequence):
            perception = self.perception(tiles[:, step])
            joined = torch.cat(
                [
                    perception,
                    internal[:, step],
                    self.action(actions[:, step]),
                    fast,
                    slow,
                ],
                dim=-1,
            )
            fast_candidate = torch.tanh(self.fast_update(joined))
            slow_candidate = torch.tanh(self.slow_update(joined))
            fast = 0.35 * fast + 0.65 * fast_candidate
            slow = 0.95 * slow + 0.05 * slow_candidate
            value = self.value(torch.cat([fast, slow], dim=-1))
            latents.append(
                self.latent_projection(torch.cat([fast, slow, value], dim=-1))
            )
        latent = torch.stack(latents, dim=1)
        return self.heads(latent, WorldModelState((fast, slow)))

    def connection_graph(self) -> dict:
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
            "fast_update_rate": 0.65,
            "slow_update_rate": 0.05,
            "inhibitory_edges": int(self.inhibition.numel()),
        }
