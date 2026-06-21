import torch
import torch.nn.functional as F
from torch import nn

from .base import WorldModelOutput, WorldModelState


class PredictionHeads(nn.Module):
    def __init__(self, latent_size: int):
        super().__init__()
        self.tiles = nn.Linear(latent_size, 7 * 5 * 5)
        self.internal = nn.Linear(latent_size, 5)
        self.reward = nn.Linear(latent_size, 1)
        self.death = nn.Linear(latent_size, 1)

    def forward(
        self,
        latent: torch.Tensor,
        state: WorldModelState | None = None,
    ) -> WorldModelOutput:
        batch, sequence, _ = latent.shape
        return WorldModelOutput(
            latent=latent,
            next_tiles_logits=self.tiles(latent).view(batch, sequence, 7, 5, 5),
            next_internal=torch.sigmoid(self.internal(latent)),
            reward=self.reward(latent).squeeze(-1),
            death_risk_logits=self.death(latent).squeeze(-1),
            state=state or WorldModelState(()),
        )


class FactorizedPredictionHeads(nn.Module):
    def __init__(self, latent_size: int, cell_size: int):
        super().__init__()
        self.tile_context = nn.Linear(latent_size, cell_size)
        self.tile_positions = nn.Parameter(torch.zeros(5 * 5, cell_size))
        self.tile_classifier = nn.Linear(cell_size, 7)
        self.internal = nn.Linear(latent_size, 5)
        self.reward = nn.Linear(latent_size, 1)
        self.death = nn.Linear(latent_size, 1)

    def forward(
        self,
        latent: torch.Tensor,
        state: WorldModelState | None = None,
    ) -> WorldModelOutput:
        batch, sequence, _ = latent.shape
        cell_context = torch.tanh(self.tile_context(latent)).unsqueeze(-2)
        cells = cell_context + self.tile_positions
        tiles = self.tile_classifier(cells)
        return WorldModelOutput(
            latent=latent,
            next_tiles_logits=tiles.permute(0, 1, 3, 2).reshape(
                batch, sequence, 7, 5, 5
            ),
            next_internal=torch.sigmoid(self.internal(latent)),
            reward=self.reward(latent).squeeze(-1),
            death_risk_logits=self.death(latent).squeeze(-1),
            state=state or WorldModelState(()),
        )


class LowRankPredictionHeads(nn.Module):
    def __init__(self, latent_size: int, rank: int):
        super().__init__()
        self.tiles = nn.Sequential(
            nn.Linear(latent_size, rank),
            nn.Tanh(),
            nn.Linear(rank, 7 * 5 * 5),
        )
        self.internal = nn.Linear(latent_size, 5)
        self.reward = nn.Linear(latent_size, 1)
        self.death = nn.Linear(latent_size, 1)

    def forward(
        self,
        latent: torch.Tensor,
        state: WorldModelState | None = None,
    ) -> WorldModelOutput:
        batch, sequence, _ = latent.shape
        return WorldModelOutput(
            latent=latent,
            next_tiles_logits=self.tiles(latent).view(
                batch, sequence, 7, 5, 5
            ),
            next_internal=torch.sigmoid(self.internal(latent)),
            reward=self.reward(latent).squeeze(-1),
            death_risk_logits=self.death(latent).squeeze(-1),
            state=state or WorldModelState(()),
        )


def world_model_loss(
    output: WorldModelOutput, batch: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    losses = {
        "tiles": F.cross_entropy(
            output.next_tiles_logits.permute(0, 1, 3, 4, 2).reshape(-1, 7),
            batch["next_tile_ids"].long().reshape(-1),
        ),
        "internal": F.mse_loss(
            output.next_internal, batch["next_internal"].float()
        ),
        "reward": F.smooth_l1_loss(output.reward, batch["reward"].float()),
        "death": F.binary_cross_entropy_with_logits(
            output.death_risk_logits,
            batch["death_within_horizon"].float(),
        ),
    }
    losses["total"] = (
        losses["tiles"]
        + losses["internal"]
        + 0.5 * losses["reward"]
        + 0.5 * losses["death"]
    )
    return losses
