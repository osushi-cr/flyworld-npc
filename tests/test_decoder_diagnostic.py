import json
import subprocess
import sys

import pytest

from flyworld.evaluation.decoder_diagnostic import (
    evaluate_decoder_diagnostic,
)


def test_decoder_diagnostic_passes_at_five_percent_improvement():
    verdict = evaluate_decoder_diagnostic(
        control={"updates": 300, "validation_total": 1.0},
        treatment={"updates": 300, "validation_total": 0.95},
        treatment_parameters=9466,
    )
    assert verdict.loss_improvement == pytest.approx(0.05)
    assert verdict.loss_pass is True
    assert verdict.parameter_pass is True
    assert verdict.updates_pass is True
    assert verdict.passed is True


def test_decoder_diagnostic_rejects_insufficient_improvement():
    verdict = evaluate_decoder_diagnostic(
        control={"updates": 300, "validation_total": 1.0},
        treatment={"updates": 300, "validation_total": 0.951},
        treatment_parameters=9466,
    )
    assert verdict.loss_pass is False
    assert verdict.passed is False


def test_decoder_diagnostic_rejects_wrong_updates_or_parameter_excess():
    verdict = evaluate_decoder_diagnostic(
        control={"updates": 299, "validation_total": 1.0},
        treatment={"updates": 300, "validation_total": 0.9},
        treatment_parameters=9624,
    )
    assert verdict.updates_pass is False
    assert verdict.parameter_pass is False
    assert verdict.passed is False


def test_decoder_diagnostic_runner_writes_verdict_and_removes_checkpoints(
    tmp_path,
):
    config = tmp_path / "config.yaml"
    config.write_text(
        "\n".join(
            [
                "seed: 0",
                "collection_episodes: 3",
                "pretrain_updates: 2",
                "required_updates: 2",
                "parameter_limit: 9623",
                "minimum_improvement: -1.0",
                "minimum_free_disk_gb: 0.0",
            ]
        )
    )
    output = tmp_path / "output"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "flyworld.cli.run_decoder_diagnostic",
            "--config",
            str(config),
            "--output",
            str(output),
        ],
        check=True,
    )
    result = json.loads((output / "result.json").read_text())
    assert set(result["models"]) == {
        "flyworld_compact",
        "flyworld_compact_low_rank",
    }
    assert (output / "report.md").exists()
    assert (output / "manifest.json").exists()
    assert not list(output.rglob("*.pt"))
