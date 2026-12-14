"""lanesim: the V2 lane simulator.

The engine is C++ (v2/engine/core). This package is its Python face: one game that can be
stepped, snapshotted and restored, a recorder that saves replays, and a player that checks them.
"""

from lanesim._core import (
    MAX_TICK,
    MECHANICS_VERSION,
    MINIONS_PER_TEAM,
    STATE_SIZE,
    TICKS_PER_SECOND,
    Command,
    Failure,
    Game,
    MinionKind,
    Player,
    Recorder,
    Ruleset,
    place_minion,
)
from lanesim.files import load_ruleset, read_replay, read_ruleset_text, verify_replay, write_replay

__all__ = [
    "MAX_TICK",
    "MECHANICS_VERSION",
    "MINIONS_PER_TEAM",
    "STATE_SIZE",
    "TICKS_PER_SECOND",
    "Command",
    "Failure",
    "Game",
    "MinionKind",
    "Player",
    "Recorder",
    "Ruleset",
    "load_ruleset",
    "place_minion",
    "read_replay",
    "read_ruleset_text",
    "verify_replay",
    "write_replay",
]
