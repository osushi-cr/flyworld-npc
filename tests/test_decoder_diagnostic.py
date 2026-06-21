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
