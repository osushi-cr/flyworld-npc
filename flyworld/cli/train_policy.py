import argparse
import json
from pathlib import Path

import torch

from flyworld.checkpoint import load_checkpoint, save_checkpoint
from flyworld.config import load_environment_config
from flyworld.environment import FlyWorldEnv
from flyworld.models.flyworld import FlyWorldModel
from flyworld.models.lstm import LSTMWorldModel
from flyworld.models.transformer import TransformerWorldModel
from flyworld.seed import set_global_seed
from flyworld.training.ppo import (
    ActorCritic,
    collect_rollout,
    freeze_world_model_for_policy,
    ppo_update,
)


MODEL_FACTORIES = {
    "flyworld": FlyWorldModel,
    "lstm": LSTMWorldModel,
    "transformer": TransformerWorldModel,
}


def parse_bool(value: str) -> bool:
    normalized = value.lower()
    if normalized not in {"true", "false"}:
        raise argparse.ArgumentTypeError("expected true or false")
    return normalized == "true"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_FACTORIES, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rollout-steps", type=int, default=1024)
    parser.add_argument("--updates", type=int, default=10)
    parser.add_argument("--freeze-world-model", type=parse_bool, default=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    set_global_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    model = MODEL_FACTORIES[args.model]()
    checkpoint_optimizer = torch.optim.Adam(model.parameters())
    if args.checkpoint:
        load_checkpoint(args.checkpoint, model, checkpoint_optimizer)
    if args.freeze_world_model:
        freeze_world_model_for_policy(model)
    policy = ActorCritic(model, latent_size=64)
    policy_optimizer = torch.optim.Adam(
        [parameter for parameter in policy.parameters() if parameter.requires_grad],
        lr=3e-4,
    )
    env = FlyWorldEnv(load_environment_config(Path("configs/environment.yaml")))
    metrics = []
    for update in range(args.updates):
        rollout = collect_rollout(env, policy, model, args.rollout_steps)
        record = {
            "update": update,
            **ppo_update(policy, rollout, optimizer=policy_optimizer),
        }
        metrics.append(record)
    save_checkpoint(
        args.output / "policy.pt",
        policy,
        policy_optimizer,
        epoch=args.updates,
        environment_state={
            "training_environment_steps": args.updates * args.rollout_steps
        },
    )
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (args.output / "config.json").write_text(
        json.dumps(vars(args), default=str, indent=2)
    )


if __name__ == "__main__":
    main()
