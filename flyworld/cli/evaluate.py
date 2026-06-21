import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import time
import tracemalloc

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from flyworld.config import load_environment_config
from flyworld.environment import FlyWorldEnv
from flyworld.evaluation.metrics import EpisodeTrace, summarize_behavior
from flyworld.evaluation.profiler import profile_inference
from flyworld.evaluation.report import (
    aggregate_seeds,
    evaluate_success_criteria,
    write_report,
)
from flyworld.models.factory import create_world_model
from flyworld.observation import encode_observation
from flyworld.policies import RandomPolicy, RuleBasedPolicy
from flyworld.seed import set_global_seed
from flyworld.training.ppo import ActorCritic, collect_rollout, ppo_update
from flyworld.training.pretrain import train_epoch
from flyworld.types import Action
from flyworld.types import Tile


MODEL_NAMES = ("flyworld", "flyworld_compact", "lstm", "transformer")
SCENARIOS = [
    "known",
    "unseen",
    "food_layout",
    "food_respawn",
    "hazard_policy",
    "day_night",
    "obstacles",
    "all",
]


def _state_tensor(observation) -> torch.Tensor:
    return encode_observation(observation).internal


def _tiny_pretraining_batch(config, seed: int, sequence: int = 4) -> dict:
    env = FlyWorldEnv(config)
    observation = env.reset(seed)
    policy = RandomPolicy(seed)
    tiles, internal, actions = [], [], []
    next_tiles, next_internal, rewards, dead = [], [], [], []
    for _ in range(sequence):
        encoded = encode_observation(observation)
        action = policy.act(observation)
        result = env.step(action)
        tiles.append(encoded.tiles)
        internal.append(encoded.internal)
        actions.append(int(action))
        next_tiles.append(
            torch.as_tensor(result.observation.local_view, dtype=torch.long)
        )
        next_internal.append(_state_tensor(result.observation))
        rewards.append(result.reward)
        dead.append(result.terminated)
        observation = result.observation
    terminal = torch.tensor(dead, dtype=torch.bool)
    death_horizon = torch.stack(
        [terminal[index:].any() for index in range(sequence)]
    )
    return {
        "tiles": torch.stack(tiles).unsqueeze(0),
        "internal": torch.stack(internal).unsqueeze(0),
        "action": torch.tensor(actions, dtype=torch.long).unsqueeze(0),
        "next_tile_ids": torch.stack(next_tiles).unsqueeze(0),
        "next_internal": torch.stack(next_internal).unsqueeze(0),
        "reward": torch.tensor(rewards).unsqueeze(0),
        "death_within_horizon": death_horizon.unsqueeze(0),
    }


def _train_smoke_policy(model, config, seed: int) -> ActorCritic:
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    batch = _tiny_pretraining_batch(config, seed)
    for _ in range(2):
        train_epoch(model, [batch], optimizer, device="cpu")
    policy = ActorCritic(model, latent_size=64)
    env = FlyWorldEnv(config)
    rollout = collect_rollout(env, policy, model, steps=64)
    ppo_update(policy, rollout, epochs=2, minibatch_size=16)
    return policy


def _learned_action(
    policy,
    model,
    observation,
    previous_action,
    state,
    history,
):
    encoded = encode_observation(observation)
    if hasattr(model, "history_length"):
        history["tiles"].append(encoded.tiles)
        history["internal"].append(encoded.internal)
        history["actions"].append(torch.tensor(int(previous_action)))
        length = model.history_length
        output = model(
            torch.stack(history["tiles"][-length:]).unsqueeze(0),
            torch.stack(history["internal"][-length:]).unsqueeze(0),
            torch.stack(history["actions"][-length:]).view(1, -1),
            None,
        )
    else:
        output = model(
            encoded.tiles.unsqueeze(0).unsqueeze(0),
            encoded.internal.unsqueeze(0).unsqueeze(0),
            torch.tensor([[int(previous_action)]], dtype=torch.long),
            state,
        )
    distribution, _ = policy(output.latent[:, -1])
    action = Action(int(distribution.sample().item()))
    prediction = model.predict_from_latent(
        output.latent[:, -1:],
        torch.tensor([[int(action)]], dtype=torch.long),
        output.state,
    )
    return action, prediction


def _prediction_loss(output, result) -> float:
    target_tiles = torch.as_tensor(
        result.observation.local_view, dtype=torch.long
    ).reshape(-1)
    logits = output.next_tiles_logits[:, -1].permute(0, 2, 3, 1).reshape(-1, 7)
    tile_loss = F.cross_entropy(logits, target_tiles)
    internal_loss = F.mse_loss(
        output.next_internal[:, -1],
        _state_tensor(result.observation).unsqueeze(0),
    )
    reward_loss = F.smooth_l1_loss(
        output.reward[:, -1],
        torch.tensor([result.reward], dtype=torch.float32),
    )
    return float((tile_loss + internal_loss + reward_loss).item())


def evaluate_episode(
    name,
    policy,
    model,
    config,
    seed: int,
    scenario: str,
    max_steps: int,
) -> dict:
    env = FlyWorldEnv(config)
    observation = env.reset(seed)
    if scenario not in {"known", "unseen"}:
        env.apply_shift(scenario)
        observation = env.observe()
    state = None
    history = {"tiles": [], "internal": [], "actions": []}
    previous_action = Action.WAIT
    positions, actions, events, prediction_losses = [], [], [], []
    remembered_resources: dict[tuple[int, int], int] = {}
    total_return = 0.0
    for step_index in range(max_steps):
        before = observation.internal_state
        current_position = env.debug_snapshot()["agent_position"]
        for row, column in zip(
            *np.where(
                np.isin(
                    observation.local_view,
                    [int(Tile.FOOD), int(Tile.WATER), int(Tile.SAFE)],
                )
            )
        ):
            resource_position = (
                current_position[0] + int(row) - 2,
                current_position[1] + int(column) - 2,
            )
            remembered_resources.setdefault(resource_position, step_index)
        if model is None:
            action = policy.act(observation)
            output = None
        else:
            with torch.inference_mode():
                action, output = _learned_action(
                    policy,
                    model,
                    observation,
                    previous_action,
                    state,
                    history,
                )
                state = output.state
        result = env.step(action)
        snapshot = env.debug_snapshot()
        old_resource_positions = {
            position
            for position, seen_step in remembered_resources.items()
            if step_index > seen_step + 1
        }
        memory_opportunity = (
            before.hunger >= 0.5 and bool(old_resource_positions)
        )
        positions.append(snapshot["agent_position"])
        actions.append(action)
        events.append(
            {
                "hunger_before": before.hunger,
                "recovered": result.reward > config.rewards.survival,
                "hazard_encounter": result.info["injured"],
                "route_changed": action != previous_action,
                "purposeless_wait": (
                    action == Action.WAIT
                    and not result.info["invalid_action"]
                    and before.energy > 0.4
                ),
                "invalid_action": result.info["invalid_action"],
                "resource_memory_test": memory_opportunity,
                "returned": snapshot["agent_position"] in old_resource_positions,
            }
        )
        if output is not None:
            prediction_losses.append(_prediction_loss(output, result))
        total_return += result.reward
        previous_action = action
        observation = result.observation
        if result.terminated or result.truncated:
            break
    behavior = summarize_behavior(
        EpisodeTrace(positions=positions, actions=actions, events=events)
    )
    return {
        "model": name,
        "scenario": scenario,
        "seed": seed,
        "survival_steps": len(actions),
        "return": total_return,
        "prediction_loss": (
            float(np.mean(prediction_losses)) if prediction_losses else None
        ),
        "behavior": asdict(behavior),
        "positions": positions,
        "actions": [int(action) for action in actions],
        "failure_reason": None,
    }


def _profile(model):
    batch = (
        torch.zeros(1, 4, 7, 5, 5),
        torch.zeros(1, 4, 5),
        torch.zeros(1, 4, dtype=torch.long),
    )
    return profile_inference(model, batch, warmup=1, iterations=2)


def _profile_rule(config) -> tuple[float, int]:
    env = FlyWorldEnv(config)
    observation = env.reset(0)
    policy = RuleBasedPolicy(0)
    tracemalloc.start()
    timings = []
    for _ in range(100):
        start = time.perf_counter_ns()
        policy.act(observation)
        timings.append((time.perf_counter_ns() - start) / 1_000_000)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return float(np.mean(timings)), int(peak)


def measure_adaptation_steps(
    policy,
    config,
    seed: int,
    target_survival: float,
    max_episode_steps: int,
    rollout_steps: int,
    max_updates: int,
) -> int:
    adapted_policy = copy.deepcopy(policy)
    adapted_model = adapted_policy.world_model
    optimizer = torch.optim.Adam(adapted_policy.parameters(), lr=3e-4)
    for update in range(max_updates + 1):
        result = evaluate_episode(
            "adaptation-probe",
            adapted_policy,
            adapted_model,
            config,
            seed,
            "all",
            max_episode_steps,
        )
        if result["survival_steps"] >= 0.95 * target_survival:
            return update * rollout_steps
        if update == max_updates:
            break
        rollout = collect_rollout(
            FlyWorldEnv(config),
            adapted_policy,
            adapted_model,
            steps=rollout_steps,
            seed=seed + update,
            scenario="all",
        )
        ppo_update(
            adapted_policy,
            rollout,
            epochs=2,
            minibatch_size=min(32, rollout_steps),
            optimizer=optimizer,
        )
    return max_updates * rollout_steps


def _load_policy_checkpoint(path: Path, model) -> tuple[ActorCritic, int]:
    policy = ActorCritic(model, latent_size=64)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    policy.load_state_dict(payload["model"])
    policy.eval()
    training_steps = int(
        payload.get("environment_state", {}).get(
            "training_environment_steps", 0
        )
    )
    return policy, training_steps


def run_evaluation(
    output: Path,
    seeds: list[int],
    episodes: int,
    smoke: bool,
    policy_dir: Path | None = None,
    max_steps_override: int | None = None,
    adaptation_rollout_steps: int | None = None,
    adaptation_max_updates: int | None = None,
):
    set_global_seed(seeds[0])
    config = load_environment_config(Path("configs/environment.yaml"))
    max_steps = (
        max_steps_override
        if max_steps_override is not None
        else (64 if smoke else config.max_steps)
    )
    adaptation_rollout_steps = adaptation_rollout_steps or (
        64 if smoke else 1024
    )
    adaptation_max_updates = adaptation_max_updates if adaptation_max_updates is not None else (
        1 if smoke else 10
    )
    output.mkdir(parents=True, exist_ok=True)
    replay_dir = output / "replays"
    replay_dir.mkdir(exist_ok=True)
    failures_path = output / "failures.jsonl"
    failures_path.write_text("")

    learned = {}
    training_steps_by_model: dict[str, list[int]] = {
        name: [] for name in MODEL_NAMES
    }
    profiles = {}
    rule_latency, rule_memory = _profile_rule(config)
    for name in MODEL_NAMES:
        try:
            profile_model = create_world_model(name)
            profiles[name] = _profile(profile_model)
            for seed in seeds:
                model = create_world_model(name)
                if smoke:
                    policy = _train_smoke_policy(model, config, seed)
                    training_steps = 64
                else:
                    if policy_dir is None:
                        raise ValueError(
                            "non-smoke evaluation requires --policy-dir"
                        )
                    checkpoint = policy_dir / f"{name}-seed{seed}" / "policy.pt"
                    if not checkpoint.exists():
                        raise FileNotFoundError(checkpoint)
                    policy, training_steps = _load_policy_checkpoint(
                        checkpoint, model
                    )
                learned[(name, seed)] = (model, policy)
                training_steps_by_model[name].append(training_steps)
        except Exception as error:
            with failures_path.open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "model": name,
                            "stage": "initialization",
                            "error": type(error).__name__,
                            "message": str(error),
                        }
                    )
                    + "\n"
                )
            if not smoke:
                raise

    raw_results = []
    for name in [*MODEL_NAMES, "rule"]:
        for scenario in SCENARIOS:
            for seed in seeds:
                for episode in range(episodes):
                    episode_seed = seed + episode + (10_000 if scenario == "unseen" else 0)
                    try:
                        if name == "rule":
                            model = None
                            policy = RuleBasedPolicy(episode_seed)
                        else:
                            model, policy = learned[(name, seed)]
                        result = evaluate_episode(
                            name,
                            policy,
                            model,
                            config,
                            episode_seed,
                            scenario,
                            max_steps,
                        )
                        if name == "rule":
                            result.update(
                                {
                                    "latency_ms": rule_latency,
                                    "peak_memory_bytes": rule_memory,
                                    "operations": 0,
                                    "parameters": 0,
                                }
                            )
                        else:
                            profile = profiles[name]
                            result.update(
                                {
                                    "latency_ms": profile.mean_latency_ms,
                                    "peak_memory_bytes": profile.peak_memory_bytes,
                                    "operations": profile.operations,
                                    "parameters": profile.trainable_parameters,
                                }
                            )
                        raw_results.append(result)
                        replay = {
                            "model": name,
                            "scenario": scenario,
                            "seed": episode_seed,
                            "positions": result.pop("positions"),
                            "actions": result.pop("actions"),
                        }
                        (replay_dir / f"{name}-{scenario}-{episode_seed}.json").write_text(
                            json.dumps(replay)
                        )
                    except Exception as error:
                        failure = {
                            "model": name,
                            "scenario": scenario,
                            "seed": episode_seed,
                            "error": type(error).__name__,
                            "message": str(error),
                        }
                        with failures_path.open("a") as stream:
                            stream.write(json.dumps(failure) + "\n")

    models = {}
    for name in [*MODEL_NAMES, "rule"]:
        rows = [row for row in raw_results if row["model"] == name]
        survival = aggregate_seeds([row["survival_steps"] for row in rows])
        returns = aggregate_seeds([row["return"] for row in rows])
        unseen = [
            row["survival_steps"] for row in rows if row["scenario"] == "unseen"
        ]
        behavior_keys = (
            list(rows[0]["behavior"]) if rows else []
        )
        behavior = {
            key: asdict(
                aggregate_seeds([row["behavior"][key] for row in rows])
            )
            for key in behavior_keys
        }
        prediction_values = [
            row["prediction_loss"]
            for row in rows
            if row["prediction_loss"] is not None
        ]
        if name == "rule":
            operations = 0
            parameters = 0
            latency = rule_latency
            memory = rule_memory
            adaptation_steps = 0
        else:
            profile = profiles[name]
            operations = profile.operations
            parameters = profile.trainable_parameters
            latency = profile.mean_latency_ms
            memory = profile.peak_memory_bytes
            known_rows = [
                row["survival_steps"]
                for row in rows
                if row["scenario"] == "known"
            ]
            target = float(np.mean(known_rows)) if known_rows else 0.0
            adaptation_measurements = [
                measure_adaptation_steps(
                    learned[(name, seed)][1],
                    config,
                    seed,
                    target,
                    max_steps,
                    rollout_steps=adaptation_rollout_steps,
                    max_updates=adaptation_max_updates,
                )
                for seed in seeds
            ]
            adaptation_steps = int(np.mean(adaptation_measurements))
        models[name] = {
            "survival": asdict(survival),
            "return": asdict(returns),
            "unseen_survival": asdict(aggregate_seeds(unseen)),
            "prediction_loss": asdict(aggregate_seeds(prediction_values)),
            "behavior": behavior,
            "operations": operations,
            "parameters": parameters,
            "latency_ms": latency,
            "peak_memory_bytes": memory,
            "adaptation_steps": adaptation_steps,
            "training_environment_steps": (
                int(np.mean(training_steps_by_model[name]))
                if name != "rule" and training_steps_by_model[name]
                else 0
            ),
            "scenarios": {
                scenario: {
                    "survival": asdict(
                        aggregate_seeds(
                            [
                                row["survival_steps"]
                                for row in rows
                                if row["scenario"] == scenario
                            ]
                        )
                    ),
                    "return": asdict(
                        aggregate_seeds(
                            [
                                row["return"]
                                for row in rows
                                if row["scenario"] == scenario
                            ]
                        )
                    ),
                }
                for scenario in SCENARIOS
            },
        }

    baseline_name = max(
        ["lstm", "transformer"],
        key=lambda name: models[name]["survival"]["mean"],
    )
    baseline_model = models[baseline_name]
    verdict = evaluate_success_criteria(
        matched={
            "survival": models["flyworld"]["survival"]["mean"],
        },
        compact={
            "survival": models["flyworld_compact"]["survival"]["mean"],
            "unseen_survival": models["flyworld_compact"]["unseen_survival"]["mean"],
            "ops": models["flyworld_compact"]["operations"],
            "params": models["flyworld_compact"]["parameters"],
            "adapt_steps": models["flyworld_compact"]["adaptation_steps"],
        },
        baseline={
            "survival": baseline_model["survival"]["mean"],
            "ops": baseline_model["operations"],
            "params": baseline_model["parameters"],
            "adapt_steps": baseline_model["adaptation_steps"],
        },
        rule_survival=models["rule"]["unseen_survival"]["mean"],
    )
    write_report(
        output,
        models,
        verdict,
        metadata={
            "smoke": smoke,
            "training_mode": (
                "inline-smoke-budget" if smoke else "pretrained-checkpoints"
            ),
            "seeds": seeds,
            "episodes": episodes,
            "scenarios": SCENARIOS,
            "baseline": baseline_name,
            "raw_episode_count": len(raw_results),
            "git_commit": subprocess.run(
                ["git", "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "hyperparameter_search_updates": 0,
        },
    )
    with (output / "episodes.jsonl").open("w") as stream:
        for row in raw_results:
            stream.write(json.dumps(row) + "\n")


def validate_seed_count(
    seeds: list[int], minimum_seeds: int, smoke: bool
) -> None:
    if not smoke and len(seeds) < minimum_seeds:
        raise ValueError(
            f"evaluation requires at least {minimum_seeds} seeds"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--minimum-seeds", type=int, default=10)
    parser.add_argument("--adaptation-rollout-steps", type=int)
    parser.add_argument("--adaptation-max-updates", type=int)
    parser.add_argument("--policy-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",") if value]
    policy_dir = args.policy_dir
    if args.config:
        config = yaml.safe_load(args.config.read_text())
        if args.seeds == "0,1,2,3,4,5,6,7,8,9":
            seeds = [int(value) for value in config["seeds"]]
        if policy_dir is None and config.get("policy_dir"):
            policy_dir = Path(config["policy_dir"])
    minimum_seeds = args.minimum_seeds
    max_steps = args.max_steps
    adaptation_rollout_steps = args.adaptation_rollout_steps
    adaptation_max_updates = args.adaptation_max_updates
    if args.config:
        minimum_seeds = int(config.get("minimum_seeds", minimum_seeds))
        max_steps = config.get("max_steps", max_steps)
        adaptation_rollout_steps = config.get(
            "adaptation_rollout_steps", adaptation_rollout_steps
        )
        adaptation_max_updates = config.get(
            "adaptation_max_updates", adaptation_max_updates
        )
    validate_seed_count(seeds, minimum_seeds, args.smoke)
    run_evaluation(
        args.output,
        seeds,
        args.episodes,
        args.smoke,
        policy_dir=policy_dir,
        max_steps_override=max_steps,
        adaptation_rollout_steps=adaptation_rollout_steps,
        adaptation_max_updates=adaptation_max_updates,
    )
    print("Phase 1 smoke evaluation complete" if args.smoke else "Phase 1 evaluation complete")


if __name__ == "__main__":
    main()
