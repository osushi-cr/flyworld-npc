import numpy as np

from .environment import Observation
from .types import Action, Tile


class RandomPolicy:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def act(self, observation: Observation) -> Action:
        return Action(int(self.rng.integers(0, len(Action))))


class ExplorationPolicy:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.visit_counts = np.zeros((5, 5), dtype=np.int64)

    def act(self, observation: Observation) -> Action:
        self.visit_counts += 1
        candidates = []
        for action, (row, column) in {
            Action.MOVE_UP: (1, 2),
            Action.MOVE_DOWN: (3, 2),
            Action.MOVE_LEFT: (2, 1),
            Action.MOVE_RIGHT: (2, 3),
        }.items():
            if observation.local_view[row, column] != int(Tile.OBSTACLE):
                candidates.append((self.visit_counts[row, column], action))
        if candidates and self.rng.random() < 0.7:
            minimum = min(count for count, _ in candidates)
            choices = [action for count, action in candidates if count == minimum]
            return choices[int(self.rng.integers(0, len(choices)))]
        return Action(int(self.rng.integers(0, len(Action))))
