from dataclasses import dataclass

import numpy as np

from .config import EnvironmentConfig
from .types import Action, AgentState, Tile


@dataclass(frozen=True)
class Observation:
    local_view: np.ndarray
    internal_state: AgentState


@dataclass(frozen=True)
class StepResult:
    observation: Observation
    reward: float
    terminated: bool
    truncated: bool
    info: dict


class FlyWorldEnv:
    def __init__(self, config: EnvironmentConfig):
        self.config = config

    def reset(self, seed: int) -> Observation:
        self.rng = np.random.default_rng(seed)
        self.grid = np.zeros((self.config.height, self.config.width), dtype=np.int8)
        self._populate_grid()
        self.agent_position = self._sample_empty()
        self.hunger = 0.0
        self.energy = 1.0
        self.injury = 0.0
        self.previous_action = int(Action.WAIT)
        self.steps = 0
        self.food_timers: dict[tuple[int, int], int] = {}
        self.pending_recovery_reward = 0.0
        self.active_shift: str | None = None
        self.effective_food_respawn_steps = self.config.food_respawn_steps
        self.effective_day_night_period = self.config.day_night_period
        self.hazard_moves_per_step = 1
        self.hydration_steps = 0
        return self._observation()

    def step(self, action: Action) -> StepResult:
        purposeless_wait = action == Action.WAIT and self._has_walkable_neighbor()
        invalid = not self._apply_action(action)
        self.steps += 1
        self.hunger = min(1.0, self.hunger + 0.002)
        energy_cost = 0.00025 if self.hydration_steps > 0 else 0.001
        self.energy = max(0.0, self.energy - energy_cost)
        self.hydration_steps = max(0, self.hydration_steps - 1)
        for _ in range(self.hazard_moves_per_step):
            self._move_hazards()
        self._tick_food()
        injured = self._apply_hazard_damage()
        dead = self.hunger >= 1.0 or self.injury >= 1.0 or self.energy <= 0.0

        reward = self.config.rewards.survival + self.pending_recovery_reward
        self.pending_recovery_reward = 0.0
        if invalid:
            reward += self.config.rewards.invalid_action
        if purposeless_wait:
            reward += self.config.rewards.purposeless_wait
        if injured:
            reward += self.config.rewards.injury
        if dead:
            reward += self.config.rewards.death

        self.previous_action = int(action)
        return StepResult(
            observation=self._observation(),
            reward=reward,
            terminated=dead,
            truncated=self.steps >= self.config.max_steps and not dead,
            info={
                "invalid_action": invalid,
                "injured": injured,
                "purposeless_wait": purposeless_wait,
            },
        )

    def apply_shift(self, name: str) -> None:
        allowed = {
            "food_layout",
            "food_respawn",
            "hazard_policy",
            "day_night",
            "obstacles",
            "all",
        }
        if name not in allowed:
            raise ValueError(f"unknown environment shift: {name}")
        self.active_shift = name
        shifts = allowed - {"all"} if name == "all" else {name}
        if "food_respawn" in shifts:
            self.effective_food_respawn_steps = max(
                1, self.config.food_respawn_steps // 2
            )
        if "day_night" in shifts:
            self.effective_day_night_period = max(
                2, self.config.day_night_period // 2
            )
        if "hazard_policy" in shifts:
            self.hazard_moves_per_step = 2
        if "food_layout" in shifts:
            self._relocate_tiles(Tile.FOOD)
        if "obstacles" in shifts:
            self._relocate_tiles(Tile.OBSTACLE)

    def debug_snapshot(self) -> dict:
        return {
            "grid": self.grid.copy(),
            "agent_position": self.agent_position,
            "steps": self.steps,
        }

    def observe(self) -> Observation:
        return self._observation()

    def set_agent_position_for_test(self, position: tuple[int, int]) -> None:
        self.grid[position] = int(Tile.EMPTY)
        self.agent_position = position

    def _populate_grid(self) -> None:
        placements = {
            Tile.FOOD: 24,
            Tile.WATER: 8,
            Tile.SAFE: 8,
            Tile.HAZARD: 6,
            Tile.OBSTACLE: 96,
        }
        for tile, count in placements.items():
            for _ in range(count):
                self.grid[self._sample_empty()] = int(tile)

    def _sample_empty(self) -> tuple[int, int]:
        while True:
            row = int(self.rng.integers(0, self.config.height))
            column = int(self.rng.integers(0, self.config.width))
            if self.grid[row, column] == int(Tile.EMPTY):
                return row, column

    def _observation(self) -> Observation:
        radius = self.config.view_size // 2
        padded = np.pad(
            self.grid,
            radius,
            mode="constant",
            constant_values=int(Tile.OBSTACLE),
        )
        row, column = self.agent_position
        local = padded[row : row + self.config.view_size, column : column + self.config.view_size]
        if self._is_night():
            local = local.copy()
            local[0, :] = int(Tile.OBSTACLE)
            local[-1, :] = int(Tile.OBSTACLE)
            local[:, 0] = int(Tile.OBSTACLE)
            local[:, -1] = int(Tile.OBSTACLE)
        return Observation(
            local_view=local,
            internal_state=AgentState(
                hunger=self.hunger,
                energy=self.energy,
                injury=self.injury,
                time_phase=(self.steps % self.effective_day_night_period)
                / self.effective_day_night_period,
                previous_action=self.previous_action,
            ),
        )

    def _apply_action(self, action: Action) -> bool:
        row, column = self.agent_position
        movement = {
            Action.MOVE_UP: (-1, 0),
            Action.MOVE_DOWN: (1, 0),
            Action.MOVE_LEFT: (0, -1),
            Action.MOVE_RIGHT: (0, 1),
        }
        if action in movement:
            delta_row, delta_column = movement[action]
            target = row + delta_row, column + delta_column
            if not self._is_walkable(target):
                return False
            self.agent_position = target
            return True

        tile = Tile(int(self.grid[row, column]))
        if action == Action.EAT and tile == Tile.FOOD and self.hunger > 0.0:
            recovered = min(self.hunger, 0.35)
            self.hunger -= recovered
            self.grid[row, column] = int(Tile.EMPTY)
            self.food_timers[(row, column)] = self.effective_food_respawn_steps
            self.pending_recovery_reward = min(self.config.rewards.recovery_max, recovered)
            return True
        if action == Action.DRINK and tile == Tile.WATER and self.energy < 1.0:
            recovered = min(1.0 - self.energy, 0.05)
            self.energy += recovered
            self.hydration_steps = 50
            self.pending_recovery_reward = min(self.config.rewards.recovery_max, recovered)
            return True
        if action == Action.REST and tile == Tile.SAFE and self.energy < 1.0:
            recovered = min(1.0 - self.energy, 0.2)
            self.energy += recovered
            self.pending_recovery_reward = min(self.config.rewards.recovery_max, recovered)
            return True
        return action == Action.WAIT

    def _is_walkable(self, position: tuple[int, int]) -> bool:
        row, column = position
        return (
            0 <= row < self.config.height
            and 0 <= column < self.config.width
            and self.grid[row, column] != int(Tile.OBSTACLE)
        )

    def _has_walkable_neighbor(self) -> bool:
        row, column = self.agent_position
        return any(
            self._is_walkable((row + delta_row, column + delta_column))
            for delta_row, delta_column in [(-1, 0), (1, 0), (0, -1), (0, 1)]
        )

    def _is_night(self) -> bool:
        phase = self.steps % self.effective_day_night_period
        return phase >= self.effective_day_night_period // 2

    def _relocate_tiles(self, tile: Tile) -> None:
        count = int(np.count_nonzero(self.grid == int(tile)))
        self.grid[self.grid == int(tile)] = int(Tile.EMPTY)
        for _ in range(count):
            self.grid[self._sample_empty()] = int(tile)

    def _tick_food(self) -> None:
        for position in list(self.food_timers):
            self.food_timers[position] -= 1
            if self.food_timers[position] <= 0:
                self.grid[position] = int(Tile.FOOD)
                del self.food_timers[position]

    def _move_hazards(self) -> None:
        hazards = list(zip(*np.where(self.grid == int(Tile.HAZARD))))
        self.rng.shuffle(hazards)
        for position in hazards:
            self.grid[position] = int(Tile.EMPTY)
        occupied: set[tuple[int, int]] = set()
        for row, column in hazards:
            candidates = []
            origin = (row, column)
            if self.grid[origin] == int(Tile.EMPTY) and origin not in occupied:
                candidates.append(origin)
            for delta_row, delta_column in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                target = row + delta_row, column + delta_column
                if (
                    self._is_walkable(target)
                    and self.grid[target] == int(Tile.EMPTY)
                    and target not in occupied
                ):
                    candidates.append(target)
            if not candidates:
                candidates.append(self._sample_empty())
            destination = candidates[int(self.rng.integers(0, len(candidates)))]
            occupied.add(destination)
            self.grid[destination] = int(Tile.HAZARD)

    def _apply_hazard_damage(self) -> bool:
        danger = self.grid[self.agent_position] == int(Tile.HAZARD)
        if danger:
            damage = 0.35 if self._is_night() else 0.25
            self.injury = min(1.0, self.injury + damage)
        return bool(danger)
