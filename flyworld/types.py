from dataclasses import dataclass
from enum import IntEnum


class Action(IntEnum):
    MOVE_UP = 0
    MOVE_DOWN = 1
    MOVE_LEFT = 2
    MOVE_RIGHT = 3
    EAT = 4
    DRINK = 5
    REST = 6
    WAIT = 7


class Tile(IntEnum):
    EMPTY = 0
    FOOD = 1
    WATER = 2
    SAFE = 3
    HAZARD = 4
    OBSTACLE = 5
    AGENT = 6


@dataclass(frozen=True)
class AgentState:
    hunger: float
    energy: float
    injury: float
    time_phase: float
    previous_action: int
