import json
import subprocess
import sys

import pytest

from flyworld.evaluation.report import (
    aggregate_seeds,
    evaluate_success_criteria,
)
from flyworld.cli.evaluate import validate_seed_count


def test_aggregate_seeds_reports_mean_variance_and_ci():
    summary = aggregate_seeds([10.0, 12.0, 14.0])
    assert summary.mean == 12.0
    assert summary.variance == 4.0
    assert summary.ci95_low < 12.0 < summary.ci95_high


def test_success_gate_requires_survival_and_two_efficiency_wins():
    verdict = evaluate_success_criteria(
        matched={
            "survival": 95,
        },
        compact={
            "survival": 96,
            "unseen_survival": 95,
            "ops": 40,
            "params": 25,
            "adapt_steps": 45,
        },
        baseline={
            "survival": 100,
            "ops": 100,
            "params": 100,
            "adapt_steps": 100,
        },
        rule_survival=90,
    )
    assert verdict.phase2_ready is True
    assert verdict.survival_pass is True
    assert verdict.compact_survival_pass is True
    assert verdict.efficiency_conditions_met == 3


def test_success_gate_rejects_compact_model_below_performance_target():
    verdict = evaluate_success_criteria(
        matched={"survival": 99},
        compact={
            "survival": 80,
            "unseen_survival": 95,
            "ops": 40,
            "params": 25,
            "adapt_steps": 45,
        },
        baseline={
            "survival": 100,
            "ops": 100,
            "params": 100,
            "adapt_steps": 100,
        },
        rule_survival=90,
    )
    assert verdict.phase2_ready is False
    assert verdict.compact_survival_pass is False


def test_end_to_end_smoke_run(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "flyworld.cli.evaluate",
            "--smoke",
            "--seeds",
            "0",
            "--episodes",
            "2",
            "--output",
            str(tmp_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "report.md").exists()
    assert (tmp_path / "phase-gate.json").exists()
    assert (tmp_path / "failures.jsonl").exists()
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert set(summary["models"]) == {
        "flyworld",
        "flyworld_compact",
        "lstm",
        "transformer",
        "rule",
    }
    assert "Phase 1 smoke evaluation complete" in result.stdout


def test_medium_evaluation_accepts_three_seeds():
    validate_seed_count([0, 1, 2], minimum_seeds=3, smoke=False)


def test_full_evaluation_rejects_too_few_seeds():
    with pytest.raises(ValueError, match="at least 10 seeds"):
        validate_seed_count([0, 1, 2], minimum_seeds=10, smoke=False)
