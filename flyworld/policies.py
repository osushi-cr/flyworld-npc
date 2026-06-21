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


class RuleBasedPolicy:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.direction_visits = {action: 0 for action in list(Action)[:4]}

    def act(self, observation: Observation) -> Action:
        view = observation.local_view
        state = observation.internal_state
        center = Tile(int(view[2, 2]))
        neighbors = {
            Action.MOVE_UP: (1, 2),
            Action.MOVE_DOWN: (3, 2),
            Action.MOVE_LEFT: (2, 1),
            Action.MOVE_RIGHT: (2, 3),
        }
        opposite = {
            Action.MOVE_UP: Action.MOVE_DOWN,
            Action.MOVE_DOWN: Action.MOVE_UP,
            Action.MOVE_LEFT: Action.MOVE_RIGHT,
            Action.MOVE_RIGHT: Action.MOVE_LEFT,
        }
        for action, position in neighbors.items():
            if view[position] == int(Tile.HAZARD):
                escape = opposite[action]
                if view[neighbors[escape]] != int(Tile.OBSTACLE):
                    return escape
        if center == Tile.FOOD and state.hunger >= 0.55:
            return Action.EAT
        if center == Tile.WATER and state.energy <= 0.55:
            return Action.DRINK
        if center == Tile.SAFE and state.energy <= 0.40:
            return Action.REST

        desired = []
        if state.hunger >= 0.45:
            desired.append(Tile.FOOD)
        if state.energy <= 0.65:
            desired.extend([Tile.WATER, Tile.SAFE])
        target_action = self._direction_to_closest(view, desired)
        if target_action is not None:
            return target_action

        valid = [
            action
            for action, position in neighbors.items()
            if view[position] not in {int(Tile.OBSTACLE), int(Tile.HAZARD)}
        ]
        if not valid:
            return Action.WAIT
        minimum = min(self.direction_visits[action] for action in valid)
        choices = [action for action in valid if self.direction_visits[action] == minimum]
        chosen = choices[int(self.rng.integers(0, len(choices)))]
        self.direction_visits[chosen] += 1
        return chosen

    @staticmethod
    def _direction_to_closest(
        view: np.ndarray, desired: list[Tile]
    ) -> Action | None:
        if not desired:
            return None
        candidates = []
        for tile in desired:
            for row, column in zip(*np.where(view == int(tile))):
                distance = abs(int(row) - 2) + abs(int(column) - 2)
                if distance == 0:
                    continue
                if abs(int(row) - 2) >= abs(int(column) - 2):
                    action = Action.MOVE_DOWN if row > 2 else Action.MOVE_UP
                else:
                    action = Action.MOVE_RIGHT if column > 2 else Action.MOVE_LEFT
                candidates.append((distance, action))
        return min(candidates, default=(0, None), key=lambda item: item[0])[1]
