from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PreventiveEatingVerdict:
    preventive_eating_improvement: float
    preventive_eating_pass: bool
    survival_pass: bool
    invalid_eat_pass: bool
    updates_pass: bool
    finite_pass: bool
    passed: bool
    reasons: list[str]


def evaluate_preventive_eating(
    control: dict[str, float],
    treatment: dict[str, float],
    required_updates: int = 8,
    minimum_improvement: float = 0.20,
) -> PreventiveEatingVerdict:
    control_rate = control["preventive_eating_rate"]
    treatment_rate = treatment["preventive_eating_rate"]
    if control_rate == 0:
        improvement = treatment_rate
        preventive_pass = treatment_rate >= minimum_improvement
    else:
        improvement = (treatment_rate - control_rate) / control_rate
        preventive_pass = (
            improvement >= minimum_improvement
            or math.isclose(improvement, minimum_improvement)
        )
    survival_pass = treatment["survival"] >= control["survival"]
    invalid_eat_pass = (
        treatment["eat_invalid_action_rate"]
        <= control["eat_invalid_action_rate"]
    )
    updates_pass = (
        control["updates"] == required_updates
        and treatment["updates"] == required_updates
    )
    finite_pass = all(
        math.isfinite(float(value))
        for metrics in (control, treatment)
        for value in metrics.values()
    )
    passed = (
        preventive_pass
        and survival_pass
        and invalid_eat_pass
        and updates_pass
        and finite_pass
    )
    return PreventiveEatingVerdict(
        preventive_eating_improvement=improvement,
        preventive_eating_pass=preventive_pass,
        survival_pass=survival_pass,
        invalid_eat_pass=invalid_eat_pass,
        updates_pass=updates_pass,
        finite_pass=finite_pass,
        passed=passed,
        reasons=[
            f"preventive_eating_pass={preventive_pass}",
            f"survival_pass={survival_pass}",
            f"invalid_eat_pass={invalid_eat_pass}",
            f"updates_pass={updates_pass}",
            f"finite_pass={finite_pass}",
        ],
    )
