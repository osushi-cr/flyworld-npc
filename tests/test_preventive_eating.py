import json
import subprocess
import sys

from flyworld.evaluation.preventive_eating import evaluate_preventive_eating


def metrics(preventive, survival, invalid, updates=8):
    return {
        "preventive_eating_rate": preventive,
        "survival": survival,
        "eat_invalid_action_rate": invalid,
        "updates": updates,
    }


def test_preventive_eating_gate_passes_all_conditions():
    verdict = evaluate_preventive_eating(
        metrics(0.50, 400, 0.10),
        metrics(0.60, 401, 0.10),
    )
    assert verdict.preventive_eating_pass is True
    assert verdict.survival_pass is True
    assert verdict.invalid_eat_pass is True
    assert verdict.passed is True


def test_preventive_eating_gate_requires_absolute_rate_when_control_is_zero():
    failed = evaluate_preventive_eating(
        metrics(0.0, 400, 0.0),
        metrics(0.19, 400, 0.0),
    )
    passed = evaluate_preventive_eating(
        metrics(0.0, 400, 0.0),
        metrics(0.20, 400, 0.0),
    )
    assert failed.preventive_eating_pass is False
    assert passed.preventive_eating_pass is True


def test_preventive_eating_gate_rejects_regressions_and_wrong_updates():
    verdict = evaluate_preventive_eating(
        metrics(0.50, 400, 0.10),
        metrics(0.70, 399, 0.11, updates=7),
    )
    assert verdict.survival_pass is False
    assert verdict.invalid_eat_pass is False
    assert verdict.updates_pass is False
    assert verdict.passed is False


def test_preventive_eating_runner_writes_result_and_removes_checkpoints(
    tmp_path,
):
    config = tmp_path / "config.yaml"
    config.write_text(
        "\n".join(
            [
                "seed: 0",
                "collection_episodes: 3",
                "pretrain_updates: 2",
                "policy_rollout_steps: 32",
                "policy_updates: 1",
                "required_updates: 1",
                "preventive_eating_bonus: 0.10",
                "evaluation_episodes: 1",
                "max_steps: 32",
                "minimum_improvement: -10.0",
                "minimum_free_disk_gb: 0.0",
            ]
        )
    )
    output = tmp_path / "output"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "flyworld.cli.run_preventive_eating_diagnostic",
            "--config",
            str(config),
            "--output",
            str(output),
        ],
        check=True,
    )
    result = json.loads((output / "result.json").read_text())
    assert set(result["conditions"]) == {"control", "treatment"}
    assert (output / "episodes.jsonl").exists()
    assert (output / "report.md").exists()
    assert not list(output.rglob("*.pt"))
