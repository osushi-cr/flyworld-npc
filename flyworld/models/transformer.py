import torch
from torch import nn

from .base import WorldModelState
from .heads import PredictionHeads


class TransformerWorldModel(nn.Module):
    def __init__(self, d_model: int = 64, history_length: int = 16):
        super().__init__()
        self.history_length = history_length
        self.action = nn.Embedding(8, 8)
        self.input = nn.Linear(7 * 5 * 5 + 5 + 8, d_model)
        self.position = nn.Parameter(torch.zeros(1, history_length, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=128,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=2,
            enable_nested_tensor=False,
        )
        self.heads = PredictionHeads(d_model)
        self.policy_head = nn.Linear(d_model, 8)

    def initial_state(self, batch_size, device):
        return WorldModelState(())

    def forward(self, tiles, internal, actions, state=None):
        batch, sequence = tiles.shape[:2]
        if sequence > self.history_length:
            raise ValueError("sequence exceeds configured history_length")
        flat = tiles.reshape(batch, sequence, -1)
        inputs = torch.cat([flat, internal, self.action(actions)], dim=-1)
        embedded = self.input(inputs) + self.position[:, :sequence]
        mask = torch.nn.Transformer.generate_square_subsequent_mask(
            sequence, device=tiles.device
        )
        latent = self.encoder(embedded, mask=mask, is_causal=True)
        return self.heads(latent, WorldModelState(()))

    def policy_logits(self, latent):
        return self.policy_head(latent)
