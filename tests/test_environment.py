from pathlib import Path

from flyworld.config import load_environment_config
from flyworld.environment import FlyWorldEnv
from flyworld.types import Action
from flyworld.types import Tile


def make_env():
    return FlyWorldEnv(load_environment_config(Path("configs/environment.yaml")))


def test_reset_is_deterministic_for_same_seed():
    first_env = make_env()
    second_env = make_env()
    first_env.reset(seed=11)
    second_env.reset(seed=11)
    first = first_env.debug_snapshot()
    second = second_env.debug_snapshot()
    assert first["agent_position"] == second["agent_position"]
    assert (first["grid"] == second["grid"]).all()


def test_observation_never_exposes_absolute_position():
    observation = make_env().reset(seed=3)
    assert not hasattr(observation, "absolute_position")
    assert observation.local_view.shape == (5, 5)


def test_wall_collision_becomes_invalid_wait():
    env = make_env()
    env.reset(seed=1)
    env.set_agent_position_for_test((0, 0))
    result = env.step(Action.MOVE_UP)
    assert result.info["invalid_action"] is True
    assert result.reward == env.config.rewards.survival + env.config.rewards.invalid_action


def test_wait_is_penalized_when_walkable_move_exists():
    env = make_env()
    env.reset(seed=21)
    env.set_agent_position_for_test((10, 10))
    env.grid[9:12, 9:12] = int(Tile.EMPTY)

    result = env.step(Action.WAIT)

    assert result.info["purposeless_wait"] is True
    assert result.reward == (
        env.config.rewards.survival + env.config.rewards.purposeless_wait
    )


def test_wait_is_not_penalized_when_agent_is_trapped():
    env = make_env()
    env.reset(seed=22)
    env.set_agent_position_for_test((10, 10))
    for position in ((9, 10), (11, 10), (10, 9), (10, 11)):
        env.grid[position] = int(Tile.OBSTACLE)

    result = env.step(Action.WAIT)

    assert result.info["purposeless_wait"] is False
    assert result.reward == env.config.rewards.survival


def test_episode_ends_at_two_thousand_steps():
    env = make_env()
    env.reset(seed=5)
    result = None
    for _ in range(2_000):
        result = env.step(Action.WAIT)
        if result.terminated or result.truncated:
            break
    assert result is not None
    assert result.truncated or result.terminated


def test_environment_shifts_change_effective_dynamics():
    env = make_env()
    env.reset(seed=7)
    base_food = env.effective_food_respawn_steps
    base_period = env.effective_day_night_period
    env.apply_shift("all")
    assert env.effective_food_respawn_steps != base_food
    assert env.effective_day_night_period != base_period
    assert env.hazard_moves_per_step == 2


def test_drinking_reduces_future_energy_consumption():
    env = make_env()
    env.reset(seed=2)
    position = env.agent_position
    env.grid[position] = int(Tile.WATER)
    env.energy = 0.5
    env.step(Action.DRINK)
    energy_after_drink = env.energy
    env.step(Action.WAIT)
    assert env.hydration_steps > 0
    assert energy_after_drink - env.energy < 0.001


def test_hazard_movement_preserves_hazard_count():
    env = make_env()
    env.reset(seed=12)
    initial = int((env.grid == int(Tile.HAZARD)).sum())
    for _ in range(20):
        env.step(Action.WAIT)
    assert int((env.grid == int(Tile.HAZARD)).sum()) == initial
