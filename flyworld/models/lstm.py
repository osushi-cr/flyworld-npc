import torch
from torch import nn

from .base import WorldModelState
from .heads import PredictionHeads


class LSTMWorldModel(nn.Module):
    def __init__(self, hidden_size: int = 40, encoder_size: int = 27):
        super().__init__()
        self.hidden_size = hidden_size
        self.tile_encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(7 * 5 * 5, encoder_size),
            nn.ReLU(),
        )
        self.rnn = nn.LSTM(encoder_size + 5, hidden_size, batch_first=True)
        self.latent_projection = nn.Linear(hidden_size, 64)
        self.prediction_action = nn.Embedding(8, 64)
        self.heads = PredictionHeads(64)
        self.policy_head = nn.Linear(64, 8)

    def initial_state(self, batch_size, device):
        zeros = torch.zeros(1, batch_size, self.hidden_size, device=device)
        return WorldModelState((zeros, zeros.clone()))

    def forward(self, tiles, internal, actions, state=None):
        batch, sequence = tiles.shape[:2]
        encoded = self.tile_encoder(tiles.reshape(batch * sequence, 7, 5, 5))
        encoded = encoded.view(batch, sequence, -1)
        inputs = torch.cat([encoded, internal], dim=-1)
        hidden = None if state is None else state.tensors
        recurrent, next_state = self.rnn(inputs, hidden)
        latent = self.latent_projection(recurrent)
        return self.predict_from_latent(
            latent,
            actions,
            WorldModelState(tuple(next_state)),
        )

    def predict_from_latent(self, latent, actions, state):
        output = self.heads(latent + self.prediction_action(actions), state)
        output.latent = latent
        return output

    def policy_logits(self, latent):
        return self.policy_head(latent)

    def policy_parameters(self):
        return self.policy_head.parameters()
