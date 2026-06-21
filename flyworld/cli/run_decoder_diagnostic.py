import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import time

import yaml

from flyworld.cli.run_experiment import ensure_free_disk
from flyworld.evaluation.decoder_diagnostic import (
    evaluate_decoder_diagnostic,
)
from flyworld.evaluation.profiler import count_trainable_parameters
from flyworld.models.factory import create_world_model


MODELS = ("flyworld_compact", "flyworld_compact_low_rank")


def run(command: list[str], cwd: Path) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def read_final_metrics(path: Path) -> dict:
    lines = path.read_text().splitlines()
    if not lines:
        raise RuntimeError(f"empty metrics file: {path}")
    return json.loads(lines[-1])


def write_report(output: Path, result: dict) -> None:
    control = result["models"]["flyworld_compact"]
    treatment = result["models"]["flyworld_compact_low_rank"]
    verdict = result["verdict"]
    lines = [
        "# FlyWorld Compact Decoder Diagnostic",
        "",
        "| Model | Validation total | Tiles | Internal | Reward | Death | Params |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in result["models"].items():
        lines.append(
            f"| {name} | {metrics['validation_total']:.6f} | "
            f"{metrics['validation_tiles']:.6f} | "
            f"{metrics['validation_internal']:.6f} | "
            f"{metrics['validation_reward']:.6f} | "
            f"{metrics['validation_death']:.6f} | "
            f"{metrics['parameters']} |"
        )
    lines.extend(
        [
            "",
            f"Control loss: {control['validation_total']:.6f}",
            f"Treatment loss: {treatment['validation_total']:.6f}",
            f"Improvement: {verdict['loss_improvement']:.2%}",
            f"Verdict: **{'PASS' if verdict['passed'] else 'FAIL'}**",
            "",
            *[f"- {reason}" for reason in verdict["reasons"]],
        ]
    )
    (output / "report.md").write_text("\n".join(lines) + "\n")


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
    data_dir.mkdir(parents=True, exist_ok=True)
    pretrain_dir.mkdir(parents=True, exist_ok=True)
    ensure_free_disk(output, float(config["minimum_free_disk_gb"]))
    start = time.time()
    python = sys.executable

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
            str(config["seed"]),
        ],
        project,
    )

    model_results = {}
    for name in MODELS:
        ensure_free_disk(output, float(config["minimum_free_disk_gb"]))
        run_dir = pretrain_dir / name
        run(
            [
                python,
                "-m",
                "flyworld.cli.pretrain",
                "--model",
                name,
                "--dataset",
                str(data_dir / "train.npz"),
                "--validation",
                str(data_dir / "validation.npz"),
                "--seed",
                str(config["seed"]),
                "--max-updates",
                str(config["pretrain_updates"]),
                "--output",
                str(run_dir),
            ],
            project,
        )
        metrics = read_final_metrics(run_dir / "metrics.jsonl")
        metrics["parameters"] = count_trainable_parameters(
            create_world_model(name)
        )
        model_results[name] = metrics
        for checkpoint_name in ("best.pt", "last.pt"):
            checkpoint = run_dir / checkpoint_name
            if checkpoint.exists():
                checkpoint.unlink()

    verdict = evaluate_decoder_diagnostic(
        control=model_results["flyworld_compact"],
        treatment=model_results["flyworld_compact_low_rank"],
        treatment_parameters=model_results["flyworld_compact_low_rank"][
            "parameters"
        ],
        parameter_limit=int(config["parameter_limit"]),
        minimum_improvement=float(config["minimum_improvement"]),
        required_updates=int(config["required_updates"]),
    )
    result = {
        "models": model_results,
        "verdict": asdict(verdict),
    }
    (output / "result.json").write_text(json.dumps(result, indent=2))
    (output / "resolved-config.yaml").write_text(yaml.safe_dump(config))
    write_report(output, result)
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
