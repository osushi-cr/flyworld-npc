from dataclasses import dataclass
from typing import Protocol

import torch


@dataclass
class WorldModelState:
    tensors: tuple[torch.Tensor, ...]


@dataclass
class WorldModelOutput:
    latent: torch.Tensor
    next_tiles_logits: torch.Tensor
    next_internal: torch.Tensor
    reward: torch.Tensor
    death_risk_logits: torch.Tensor
    state: WorldModelState


class WorldModel(Protocol):
    def initial_state(
        self, batch_size: int, device: torch.device
    ) -> WorldModelState: ...

    def policy_logits(self, latent: torch.Tensor) -> torch.Tensor: ...
    def predict_from_latent(
        self,
        latent: torch.Tensor,
        actions: torch.Tensor,
        state: WorldModelState,
    ) -> WorldModelOutput: ...

    def forward(
        self,
        tiles: torch.Tensor,
        internal: torch.Tensor,
        actions: torch.Tensor,
        state: WorldModelState | None = None,
    ) -> WorldModelOutput: ...
