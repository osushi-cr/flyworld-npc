import numpy as np

from flyworld.environment import Observation
from flyworld.evaluation.metrics import EpisodeTrace, summarize_behavior
from flyworld.policies import RuleBasedPolicy
from flyworld.types import Action, AgentState, Tile


def test_two_point_loop_metric_uses_last_twenty_steps():
    positions = [(0, 0), (0, 1)] * 10
    metrics = summarize_behavior(
        EpisodeTrace(positions=positions, actions=[], events=[])
    )
    assert metrics.two_point_loop_rate == 1.0


def test_preventive_eating_counts_before_critical_hunger():
    trace = EpisodeTrace(
        positions=[(0, 0)],
        actions=[Action.EAT],
        events=[{"hunger_before": 0.65, "recovered": True}],
    )
    metrics = summarize_behavior(trace)
    assert metrics.preventive_eating_rate == 1.0


def test_rule_policy_flees_adjacent_hazard():
    view = np.zeros((5, 5), dtype=np.int8)
    view[1, 2] = int(Tile.HAZARD)
    observation = Observation(
        view,
        AgentState(0.2, 0.8, 0.0, 0.1, int(Action.WAIT)),
    )
    assert RuleBasedPolicy(seed=0).act(observation) == Action.MOVE_DOWN


def test_rule_policy_eats_needed_food_underfoot():
    view = np.zeros((5, 5), dtype=np.int8)
    view[2, 2] = int(Tile.FOOD)
    observation = Observation(
        view,
        AgentState(0.6, 0.8, 0.0, 0.1, int(Action.WAIT)),
    )
    assert RuleBasedPolicy(seed=0).act(observation) == Action.EAT
