from dataclasses import dataclass
import math


@dataclass(frozen=True)
class DecoderDiagnosticVerdict:
    loss_improvement: float
    loss_pass: bool
    parameter_pass: bool
    updates_pass: bool
    finite_pass: bool
    passed: bool
    reasons: list[str]


def evaluate_decoder_diagnostic(
    control: dict[str, float],
    treatment: dict[str, float],
    treatment_parameters: int,
    parameter_limit: int = 9623,
    minimum_improvement: float = 0.05,
    required_updates: int = 300,
) -> DecoderDiagnosticVerdict:
    loss_improvement = (
        control["validation_total"] - treatment["validation_total"]
    ) / control["validation_total"]
    loss_pass = loss_improvement >= minimum_improvement
    parameter_pass = treatment_parameters <= parameter_limit
    updates_pass = (
        control["updates"] == required_updates
        and treatment["updates"] == required_updates
    )
    finite_pass = all(
        math.isfinite(float(value))
        for metrics in (control, treatment)
        for key, value in metrics.items()
        if key.startswith("validation_")
    )
    passed = loss_pass and parameter_pass and updates_pass and finite_pass
    return DecoderDiagnosticVerdict(
        loss_improvement=loss_improvement,
        loss_pass=loss_pass,
        parameter_pass=parameter_pass,
        updates_pass=updates_pass,
        finite_pass=finite_pass,
        passed=passed,
        reasons=[
            f"loss_pass={loss_pass}",
            f"parameter_pass={parameter_pass}",
            f"updates_pass={updates_pass}",
            f"finite_pass={finite_pass}",
        ],
    )
