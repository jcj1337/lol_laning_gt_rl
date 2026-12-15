"""lanesim: the V2 lane simulator.

The engine is C++ (v2/engine/core). This package is its Python face: one game that can be
stepped, snapshotted and restored, a recorder that saves replays, and a player that checks them.

A game is read through three NumPy structured arrays: `minions()`, `towers()` and
`projectiles()`. HP and damage are whole hundredths of a point (`HP_SCALE`), and timers are
sub-ticks (`SUBTICKS_PER_TICK` to a tick).
"""

from lanesim._core import (
    HP_SCALE,
    INNER_TOWER,
    MAX_TICK,
    MECHANICS_VERSION,
    MINIONS_PER_TEAM,
    OUTER_TOWER,
    PROJECTILES_PER_TEAM,
    REPLAY_FORMAT_VERSION,
    SHARE_SCALE,
    STATE_SIZE,
    SUBTICKS_PER_TICK,
    TICKS_PER_SECOND,
    TOWERS_PER_TEAM,
    Action,
    Command,
    CommandTag,
    Failure,
    Game,
    MinionKind,
    Player,
    ProjectileSource,
    Recorder,
    RefKind,
    Ruleset,
    damage_minion,
    place_minion,
    remove_minion,
)
from lanesim.files import load_ruleset, read_replay, read_ruleset_text, verify_replay, write_replay

__all__ = [
    "HP_SCALE",
    "INNER_TOWER",
    "MAX_TICK",
    "MECHANICS_VERSION",
    "MINIONS_PER_TEAM",
    "OUTER_TOWER",
    "PROJECTILES_PER_TEAM",
    "REPLAY_FORMAT_VERSION",
    "SHARE_SCALE",
    "STATE_SIZE",
    "SUBTICKS_PER_TICK",
    "TICKS_PER_SECOND",
    "TOWERS_PER_TEAM",
    "Action",
    "Command",
    "CommandTag",
    "Failure",
    "Game",
    "MinionKind",
    "Player",
    "ProjectileSource",
    "Recorder",
    "RefKind",
    "Ruleset",
    "damage_minion",
    "load_ruleset",
    "place_minion",
    "read_replay",
    "read_ruleset_text",
    "remove_minion",
    "verify_replay",
    "write_replay",
]
