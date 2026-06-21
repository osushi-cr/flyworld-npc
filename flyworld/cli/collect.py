import argparse
from pathlib import Path

import numpy as np

from flyworld.config import load_environment_config
from flyworld.dataset import split_by_episode
from flyworld.environment import FlyWorldEnv
from flyworld.policies import ExplorationPolicy, RandomPolicy


def state_array(observation) -> np.ndarray:
    state = observation.internal_state
    return np.asarray(
        [
            state.hunger,
            state.energy,
            state.injury,
            state.time_phase,
            state.previous_action / 7.0,
        ],
        dtype=np.float32,
    )


def collect(episodes: int, output: Path, seed: int) -> None:
    config = load_environment_config(Path("configs/environment.yaml"))
    records: dict[str, list] = {
        key: []
        for key in [
            "tile_ids",
            "internal",
            "action",
            "next_tile_ids",
            "next_internal",
            "reward",
            "dead",
            "episode_id",
            "step",
            "seed",
        ]
    }
    for episode_id in range(episodes):
        episode_seed = seed + episode_id
        env = FlyWorldEnv(config)
        observation = env.reset(episode_seed)
        policy = (
            RandomPolicy(episode_seed)
            if episode_id % 2 == 0
            else ExplorationPolicy(episode_seed)
        )
        for step in range(config.max_steps):
            action = policy.act(observation)
            result = env.step(action)
            records["tile_ids"].append(observation.local_view.copy())
            records["internal"].append(state_array(observation))
            records["action"].append(int(action))
            records["next_tile_ids"].append(result.observation.local_view.copy())
            records["next_internal"].append(state_array(result.observation))
            records["reward"].append(result.reward)
            records["dead"].append(result.terminated)
            records["episode_id"].append(episode_id)
            records["step"].append(step)
            records["seed"].append(episode_seed)
            observation = result.observation
            if result.terminated or result.truncated:
                break
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **{key: np.asarray(value) for key, value in records.items()})
    if episodes >= 3:
        split_by_episode(output, output.parent)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    collect(args.episodes, args.output, args.seed)


if __name__ == "__main__":
    main()
