import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import yaml

from flyworld.cli.evaluate import _load_policy_checkpoint, evaluate_episode
from flyworld.cli.run_experiment import ensure_free_disk
from flyworld.config import load_environment_config
from flyworld.evaluation.preventive_eating import evaluate_preventive_eating
from flyworld.models.factory import create_world_model


CONDITIONS = {"control": 0.0, "treatment": None}


def run(command: list[str], cwd: Path) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    project = Path.cwd()
    config = yaml.safe_load(args.config.read_text())
    output = args.output.resolve()
    data_dir = output / "data"
    pretrain_dir = output / "pretrain"
    policy_dir = output / "policies"
    for directory in (data_dir, pretrain_dir, policy_dir):
        directory.mkdir(parents=True, exist_ok=True)
    ensure_free_disk(output, float(config["minimum_free_disk_gb"]))
    start = time.time()
    python = sys.executable

    run(
        [
            python, "-m", "flyworld.cli.collect",
            "--episodes", str(config["collection_episodes"]),
            "--output", str(data_dir / "all.npz"),
            "--seed", str(config["seed"]),
        ],
        project,
    )
    world_dir = pretrain_dir / "flyworld_compact"
    run(
        [
            python, "-m", "flyworld.cli.pretrain",
            "--model", "flyworld_compact",
            "--dataset", str(data_dir / "train.npz"),
            "--validation", str(data_dir / "validation.npz"),
            "--seed", str(config["seed"]),
            "--max-updates", str(config["pretrain_updates"]),
            "--output", str(world_dir),
        ],
        project,
    )

    bonuses = {
        "control": 0.0,
        "treatment": float(config["preventive_eating_bonus"]),
    }
    updates = {}
    for condition, bonus in bonuses.items():
        condition_dir = policy_dir / condition
        run(
            [
                python, "-m", "flyworld.cli.train_policy",
                "--model", "flyworld_compact",
                "--checkpoint", str(world_dir / "best.pt"),
                "--seed", str(config["seed"]),
                "--rollout-steps", str(config["policy_rollout_steps"]),
                "--updates", str(config["policy_updates"]),
                "--preventive-eating-bonus", str(bonus),
                "--freeze-world-model", "true",
                "--output", str(condition_dir),
            ],
            project,
        )
        updates[condition] = len(
            json.loads((condition_dir / "metrics.json").read_text())
        )

    environment_config = load_environment_config(Path("configs/environment.yaml"))
    episode_rows = []
    summaries = {}
    for condition in bonuses:
        model = create_world_model("flyworld_compact")
        policy, _ = _load_policy_checkpoint(
            policy_dir / condition / "policy.pt", model
        )
        rows = []
        for scenario in ("known", "unseen"):
            for episode in range(int(config["evaluation_episodes"])):
                seed = int(config["seed"]) + episode
                if scenario == "unseen":
                    seed += 10_000
                row = evaluate_episode(
                    condition,
                    policy,
                    model,
                    environment_config,
                    seed,
                    scenario,
                    int(config["max_steps"]),
                )
                row.pop("positions")
                row.pop("actions")
                rows.append(row)
                episode_rows.append(row)
        summaries[condition] = {
            "preventive_eating_rate": float(np.mean([
                row["behavior"]["preventive_eating_rate"] for row in rows
            ])),
            "survival": float(np.mean([
                row["survival_steps"] for row in rows
            ])),
            "eat_invalid_action_rate": float(np.mean([
                row["behavior"]["eat_invalid_action_rate"] for row in rows
            ])),
            "updates": updates[condition],
        }

    verdict = evaluate_preventive_eating(
        summaries["control"],
        summaries["treatment"],
        required_updates=int(config["required_updates"]),
        minimum_improvement=float(config["minimum_improvement"]),
    )
    result = {
        "conditions": summaries,
        "verdict": asdict(verdict),
    }
    (output / "result.json").write_text(json.dumps(result, indent=2))
    with (output / "episodes.jsonl").open("w") as stream:
        for row in episode_rows:
            stream.write(json.dumps(row) + "\n")
    lines = [
        "# Preventive Eating Diagnostic",
        "",
        "| Condition | Preventive eating | Survival | Invalid EAT | Updates |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, summary in summaries.items():
        lines.append(
            f"| {name} | {summary['preventive_eating_rate']:.4f} | "
            f"{summary['survival']:.2f} | "
            f"{summary['eat_invalid_action_rate']:.4f} | "
            f"{summary['updates']} |"
        )
    lines.extend([
        "",
        f"Improvement: {verdict.preventive_eating_improvement:.2%}",
        f"Verdict: **{'PASS' if verdict.passed else 'FAIL'}**",
        "",
        *[f"- {reason}" for reason in verdict.reasons],
    ])
    (output / "report.md").write_text("\n".join(lines) + "\n")
    (output / "resolved-config.yaml").write_text(yaml.safe_dump(config))
    for checkpoint in output.rglob("*.pt"):
        checkpoint.unlink()
    manifest = {
        "elapsed_seconds": time.time() - start,
        "config": config,
        "output_bytes": sum(
            path.stat().st_size for path in output.rglob("*") if path.is_file()
        ),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
