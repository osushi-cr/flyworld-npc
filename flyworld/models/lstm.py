import torch
from torch import nn

from .base import WorldModelState
from .heads import PredictionHeads


class LSTMWorldModel(nn.Module):
    def __init__(self, hidden_size: int = 64):
        super().__init__()
        self.hidden_size = hidden_size
        self.tile_encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(7 * 5 * 5, 48),
            nn.ReLU(),
        )
        self.action = nn.Embedding(8, 8)
        self.rnn = nn.LSTM(48 + 5 + 8, hidden_size, batch_first=True)
        self.heads = PredictionHeads(hidden_size)
        self.policy_head = nn.Linear(hidden_size, 8)

    def initial_state(self, batch_size, device):
        zeros = torch.zeros(1, batch_size, self.hidden_size, device=device)
        return WorldModelState((zeros, zeros.clone()))

    def forward(self, tiles, internal, actions, state=None):
        batch, sequence = tiles.shape[:2]
        encoded = self.tile_encoder(tiles.reshape(batch * sequence, 7, 5, 5))
        encoded = encoded.view(batch, sequence, -1)
        inputs = torch.cat([encoded, internal, self.action(actions)], dim=-1)
        hidden = None if state is None else state.tensors
        latent, next_state = self.rnn(inputs, hidden)
        return self.heads(latent, WorldModelState(tuple(next_state)))

    def policy_logits(self, latent):
        return self.policy_head(latent)
