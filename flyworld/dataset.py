from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


@dataclass(frozen=True)
class Transition:
    tile_ids: np.ndarray
    internal: np.ndarray
    action: int
    next_tile_ids: np.ndarray
    next_internal: np.ndarray
    reward: float
    dead: bool
    episode_id: int
    step: int
    seed: int


class SequenceDataset(Dataset):
    def __init__(self, path: Path, sequence_length: int, death_horizon: int):
        self.data = np.load(path)
        self.sequence_length = sequence_length
        self.death_horizon = death_horizon
        self.starts = self._valid_starts()

    def _valid_starts(self) -> list[int]:
        ids = self.data["episode_id"]
        length = self.sequence_length
        return [
            index
            for index in range(len(ids) - length + 1)
            if ids[index] == ids[index + length - 1]
        ]

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        start = self.starts[index]
        stop = start + self.sequence_length
        item = {
            key: torch.as_tensor(self.data[key][start:stop])
            for key in self.data.files
        }
        item["tiles"] = F.one_hot(item["tile_ids"].long(), num_classes=7).permute(
            0, 3, 1, 2
        ).float()
        terminal = item["dead"].bool()
        item["death_within_horizon"] = torch.stack(
            [
                terminal[position : min(len(terminal), position + self.death_horizon)].any()
                for position in range(len(terminal))
            ]
        )
        return item

    @staticmethod
    def write_test_fixture(
        path: Path,
        episode_lengths: list[int],
        terminal_last: bool = False,
    ) -> None:
        episode_ids = np.concatenate(
            [
                np.full(length, episode_id)
                for episode_id, length in enumerate(episode_lengths)
            ]
        )
        count = len(episode_ids)
        dead = np.zeros(count, dtype=np.bool_)
        if terminal_last:
            dead[-1] = True
        np.savez_compressed(
            path,
            tile_ids=np.zeros((count, 5, 5), dtype=np.int64),
            internal=np.zeros((count, 5), dtype=np.float32),
            action=np.zeros(count, dtype=np.int64),
            next_tile_ids=np.zeros((count, 5, 5), dtype=np.int64),
            next_internal=np.zeros((count, 5), dtype=np.float32),
            reward=np.zeros(count, dtype=np.float32),
            dead=dead,
            episode_id=episode_ids,
            step=np.concatenate([np.arange(length) for length in episode_lengths]),
            seed=np.zeros(count, dtype=np.int64),
        )
