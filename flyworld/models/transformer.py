import torch
from torch import nn

from .base import WorldModelState
from .heads import PredictionHeads


class TransformerWorldModel(nn.Module):
    def __init__(
        self,
        d_model: int = 28,
        history_length: int = 16,
        layers: int = 1,
    ):
        super().__init__()
        self.history_length = history_length
        self.input = nn.Linear(7 * 5 * 5 + 5, d_model)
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
            num_layers=layers,
            enable_nested_tensor=False,
        )
        self.latent_projection = nn.Linear(d_model, 64)
        self.prediction_action = nn.Embedding(8, 64)
        self.heads = PredictionHeads(64)
        self.policy_head = nn.Linear(64, 8)

    def initial_state(self, batch_size, device):
        return WorldModelState(())

    def forward(self, tiles, internal, actions, state=None):
        batch, sequence = tiles.shape[:2]
        if sequence > self.history_length:
            raise ValueError("sequence exceeds configured history_length")
        flat = tiles.reshape(batch, sequence, -1)
        inputs = torch.cat([flat, internal], dim=-1)
        embedded = self.input(inputs) + self.position[:, :sequence]
        mask = torch.nn.Transformer.generate_square_subsequent_mask(
            sequence, device=tiles.device
        )
        encoded = self.encoder(embedded, mask=mask, is_causal=True)
        latent = self.latent_projection(encoded)
        return self.predict_from_latent(
            latent,
            actions,
            WorldModelState(()),
        )

    def predict_from_latent(self, latent, actions, state):
        output = self.heads(latent + self.prediction_action(actions), state)
        output.latent = latent
        return output

    def policy_logits(self, latent):
        return self.policy_head(latent)

    def policy_parameters(self):
        return self.policy_head.parameters()
