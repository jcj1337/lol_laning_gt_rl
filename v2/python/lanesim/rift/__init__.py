"""The full map: three lanes, ten champions, jungle, objectives and sight (docs/v2/full_map.md).

`load_setup` reads the rules once, and every game shares them. `RiftGame` is one game, `RiftRecorder`
one that can be saved as a replay, and `RiftVecEnv` many games for a learner. A game is measured by two
arrays, `champions()` and `teams()`, whose columns are named in CHAMPION_FIELDS and TEAM_FIELDS.
`lanesim.rift.rewards` turns two such measurements into a reward.
"""

from collections.abc import Mapping
from pathlib import Path

from lanesim._core import (
    CHAMPION_FIELDS,
    JOB_CHOICES,
    RIFT_HEAD_SIZES,
    RIFT_MASK_SIZE,
    RIFT_MECHANICS_VERSION,
    RIFT_OBS_SIZE,
    RIFT_SEATS,
    RIFT_SECTIONS,
    RIFT_STATE_SIZE,
    ROLES,
    TEAM_FIELDS,
    Control,
    RiftCommand,
    RiftEnd,
    RiftGame,
    RiftRecorder,
    RiftSetup,
    RiftTag,
    RiftVecEnv,
    Style,
    Task,
    verify_rift_replay,
)

CAMP_NAMES = tuple(f"{side}_{kind}" for side in ("blue_side", "red_side") for kind in ("blue", "gromp", "wolves", "raptors", "red", "krugs"))
CAMP_NAMES += ("top_scuttler", "bot_scuttler", "dragon", "pit")
"""The camps in the engine's order. The first six belong to team 0 and the next six to team 1."""

DRAGON = CAMP_NAMES.index("dragon")
PIT = CAMP_NAMES.index("pit")
TOP, MID, BOT = 0, 1, 2


def load_setup(data: str | Path, overrides: Mapping[str, int] | None = None) -> RiftSetup:
    """Reads the rules of the full map from the directory `v2/data`.

    `overrides` replaces single values, such as {"game.fog": 0, "game.champion_jungle": 0}.
    """
    root = Path(data)
    texts = [(root / name).read_bytes().decode("utf-8") for name in ("ruleset.toml", "rift/rules.toml", "rift/map.toml", "rift/terrain.txt")]
    lines = "".join(f"{key} = {int(value)}\n" for key, value in (overrides or {}).items())
    return RiftSetup(*texts, overrides=lines)


__all__ = [
    "BOT",
    "CAMP_NAMES",
    "CHAMPION_FIELDS",
    "DRAGON",
    "JOB_CHOICES",
    "MID",
    "PIT",
    "RIFT_HEAD_SIZES",
    "RIFT_MASK_SIZE",
    "RIFT_MECHANICS_VERSION",
    "RIFT_OBS_SIZE",
    "RIFT_SEATS",
    "RIFT_SECTIONS",
    "RIFT_STATE_SIZE",
    "ROLES",
    "TEAM_FIELDS",
    "TOP",
    "Control",
    "RiftCommand",
    "RiftEnd",
    "RiftGame",
    "RiftRecorder",
    "RiftSetup",
    "RiftTag",
    "RiftVecEnv",
    "Style",
    "Task",
    "load_setup",
    "verify_rift_replay",
]
