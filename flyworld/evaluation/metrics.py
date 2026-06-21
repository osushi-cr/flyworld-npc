from dataclasses import dataclass
from math import log

from flyworld.types import Action


@dataclass(frozen=True)
class EpisodeTrace:
    positions: list[tuple[int, int]]
    actions: list[Action]
    events: list[dict]


@dataclass(frozen=True)
class BehaviorMetrics:
    preventive_eating_rate: float
    post_hazard_route_change_rate: float
    remembered_resource_return_rate: float
    two_point_loop_rate: float
    purposeless_wait_rate: float
    action_entropy: float
    eat_invalid_action_rate: float


def _rate(matches: int, opportunities: int) -> float:
    return matches / opportunities if opportunities else 0.0


def summarize_behavior(trace: EpisodeTrace) -> BehaviorMetrics:
    eating_events = [
        event
        for action, event in zip(trace.actions, trace.events)
        if action == Action.EAT and event.get("recovered")
    ]
    preventive = sum(
        0.5 <= event.get("hunger_before", 0.0) < 0.8
        for event in eating_events
    )
    hazard_events = [event for event in trace.events if event.get("hazard_encounter")]
    route_changes = sum(event.get("route_changed", False) for event in hazard_events)
    memory_events = [event for event in trace.events if event.get("resource_memory_test")]
    memory_returns = sum(event.get("returned", False) for event in memory_events)
    wait_events = [
        event
        for action, event in zip(trace.actions, trace.events)
        if action == Action.WAIT
    ]
    purposeless = sum(event.get("purposeless_wait", False) for event in wait_events)
    eat_events = [
        event
        for action, event in zip(trace.actions, trace.events)
        if action == Action.EAT
    ]
    invalid_eats = sum(event.get("invalid_action", False) for event in eat_events)

    recent = trace.positions[-20:]
    loop_rate = 0.0
    if len(recent) >= 2:
        first = recent[0]
        second = recent[1]
        alternating = sum(
            position == (first if index % 2 == 0 else second)
            for index, position in enumerate(recent)
        )
        loop_rate = alternating / len(recent)

    entropy = 0.0
    if trace.actions:
        for action in Action:
            probability = trace.actions.count(action) / len(trace.actions)
            if probability:
                entropy -= probability * log(probability)
    return BehaviorMetrics(
        preventive_eating_rate=_rate(preventive, len(eating_events)),
        post_hazard_route_change_rate=_rate(route_changes, len(hazard_events)),
        remembered_resource_return_rate=_rate(memory_returns, len(memory_events)),
        two_point_loop_rate=loop_rate,
        purposeless_wait_rate=_rate(purposeless, len(wait_events)),
        action_entropy=entropy,
        eat_invalid_action_rate=_rate(invalid_eats, len(eat_events)),
    )
