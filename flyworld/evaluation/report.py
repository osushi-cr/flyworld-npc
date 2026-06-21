from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class AggregateSummary:
    mean: float
    variance: float
    ci95_low: float
    ci95_high: float


@dataclass(frozen=True)
class PhaseGateVerdict:
    survival_pass: bool
    compact_survival_pass: bool
    efficiency_conditions_met: int
    unseen_rule_pass: bool
    phase2_ready: bool
    reasons: list[str]


def aggregate_seeds(values: list[float]) -> AggregateSummary:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return AggregateSummary(0.0, 0.0, 0.0, 0.0)
    mean = float(array.mean())
    variance = float(array.var(ddof=1)) if len(array) > 1 else 0.0
    margin = (
        1.96 * float(array.std(ddof=1)) / np.sqrt(len(array))
        if len(array) > 1
        else 0.0
    )
    return AggregateSummary(mean, variance, mean - margin, mean + margin)


def evaluate_success_criteria(
    matched: dict[str, float],
    compact: dict[str, float],
    baseline: dict[str, float],
    rule_survival: float,
) -> PhaseGateVerdict:
    survival_pass = matched["survival"] >= 0.95 * baseline["survival"]
    compact_survival_pass = (
        compact["survival"] >= 0.95 * baseline["survival"]
    )
    efficiency = [
        compact["ops"] <= 0.5 * baseline["ops"],
        compact["params"] <= 0.3 * baseline["params"],
        compact["adapt_steps"] <= 0.5 * baseline["adapt_steps"],
    ]
    unseen_rule_pass = compact.get(
        "unseen_survival", compact["survival"]
    ) >= rule_survival
    count = sum(efficiency)
    phase2_ready = (
        survival_pass
        and compact_survival_pass
        and count >= 2
        and unseen_rule_pass
    )
    reasons = [
        f"matched_survival_pass={survival_pass}",
        f"compact_survival_pass={compact_survival_pass}",
        f"efficiency_conditions_met={count}",
        f"unseen_rule_pass={unseen_rule_pass}",
    ]
    return PhaseGateVerdict(
        survival_pass=survival_pass,
        compact_survival_pass=compact_survival_pass,
        efficiency_conditions_met=count,
        unseen_rule_pass=unseen_rule_pass,
        phase2_ready=phase2_ready,
        reasons=reasons,
    )


def write_report(
    output: Path,
    models: dict,
    verdict: PhaseGateVerdict,
    metadata: dict,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    summary = {"models": models, "metadata": metadata}
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    (output / "phase-gate.json").write_text(
        json.dumps(asdict(verdict), indent=2)
    )
    lines = [
        "# FlyWorld Phase 1 Evaluation",
        "",
        "| Model | Survival | Return | Ops | Params | Latency ms | Memory B | Train steps | Adapt steps |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in models.items():
        lines.append(
            f"| {name} | {result['survival']['mean']:.2f} | "
            f"{result['return']['mean']:.3f} | {result['operations']} | "
            f"{result['parameters']} | {result['latency_ms']:.3f} | "
            f"{result['peak_memory_bytes']} | "
            f"{result['training_environment_steps']} | "
            f"{result['adaptation_steps']} |"
        )
    lines.extend(
        [
            "",
            "## Scenario survival",
            "",
            "| Model | Scenario | Mean | Variance | 95% CI |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for name, result in models.items():
        for scenario, scenario_result in result.get("scenarios", {}).items():
            survival = scenario_result["survival"]
            lines.append(
                f"| {name} | {scenario} | {survival['mean']:.2f} | "
                f"{survival['variance']:.2f} | "
                f"{survival['ci95_low']:.2f}–{survival['ci95_high']:.2f} |"
            )
    lines.extend(
        [
            "",
            f"Phase 2 ready: **{verdict.phase2_ready}**",
            "",
            *[f"- {reason}" for reason in verdict.reasons],
        ]
    )
    (output / "report.md").write_text("\n".join(lines) + "\n")
    (output / "failures.jsonl").touch(exist_ok=True)
