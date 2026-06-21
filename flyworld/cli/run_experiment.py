import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import yaml


MODELS = ("flyworld", "flyworld_compact", "lstm", "transformer")


def run(command: list[str], cwd: Path) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def ensure_free_disk(path: Path, minimum_gb: float) -> None:
    free_gb = shutil.disk_usage(path).free / (1024**3)
    if free_gb < minimum_gb:
        raise RuntimeError(
            f"free disk {free_gb:.2f}GB is below required {minimum_gb:.2f}GB"
        )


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
    evaluation_dir = output / "evaluation"
    for directory in [data_dir, pretrain_dir, policy_dir, evaluation_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    ensure_free_disk(output, float(config["minimum_free_disk_gb"]))
    start = time.time()
    python = sys.executable
    seeds = [int(seed) for seed in config["seeds"]]

    run(
        [
            python,
            "-m",
            "flyworld.cli.collect",
            "--episodes",
            str(config["collection_episodes"]),
            "--output",
            str(data_dir / "all.npz"),
            "--seed",
            "0",
        ],
        project,
    )

    training_records = []
    for model in MODELS:
        for seed in seeds:
            ensure_free_disk(output, float(config["minimum_free_disk_gb"]))
            run_dir = pretrain_dir / f"{model}-seed{seed}"
            policy_run_dir = policy_dir / f"{model}-seed{seed}"
            run(
                [
                    python,
                    "-m",
                    "flyworld.cli.pretrain",
                    "--model",
                    model,
                    "--dataset",
                    str(data_dir / "train.npz"),
                    "--validation",
                    str(data_dir / "validation.npz"),
                    "--seed",
                    str(seed),
                    "--max-updates",
                    str(config["pretrain_updates"]),
                    "--output",
                    str(run_dir),
                ],
                project,
            )
            run(
                [
                    python,
                    "-m",
                    "flyworld.cli.train_policy",
                    "--model",
                    model,
                    "--checkpoint",
                    str(run_dir / "best.pt"),
                    "--seed",
                    str(seed),
                    "--rollout-steps",
                    str(config["policy_rollout_steps"]),
                    "--updates",
                    str(config["policy_updates"]),
                    "--freeze-world-model",
                    "true",
                    "--output",
                    str(policy_run_dir),
                ],
                project,
            )
            training_records.append(
                {
                    "model": model,
                    "seed": seed,
                    "pretrain_metrics": str(run_dir / "metrics.jsonl"),
                    "policy_metrics": str(policy_run_dir / "metrics.json"),
                }
            )
            for checkpoint_name in ["best.pt", "last.pt"]:
                checkpoint = run_dir / checkpoint_name
                if checkpoint.exists():
                    checkpoint.unlink()

    evaluation_config = {
        **config,
        "policy_dir": str(policy_dir),
    }
    evaluation_config_path = output / "resolved-config.yaml"
    evaluation_config_path.write_text(yaml.safe_dump(evaluation_config))
    run(
        [
            python,
            "-m",
            "flyworld.cli.evaluate",
            "--config",
            str(evaluation_config_path),
            "--episodes",
            str(config["evaluation_episodes"]),
            "--output",
            str(evaluation_dir),
        ],
        project,
    )

    manifest = {
        "elapsed_seconds": time.time() - start,
        "config": evaluation_config,
        "training_runs": training_records,
        "output_bytes": sum(
            path.stat().st_size for path in output.rglob("*") if path.is_file()
        ),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
