"""Shared by the scripts of the F0 pilots (docs/v2/f0_pilots.md). They use the installed lanesim package."""

from pathlib import Path

import lanesim

REPOSITORY = Path(__file__).resolve().parents[3]
RULESET_PATH = REPOSITORY / "v2" / "data" / "ruleset.toml"
RULES = lanesim.load_ruleset(RULESET_PATH)
VALUES = RULES.values

SUBTICKS = lanesim.SUBTICKS_PER_TICK
WINDING_UP = int(lanesim.Action.WINDING_UP)
ON_CHAMPION = int(lanesim.RefKind.CHAMPION)
ON_MINION = int(lanesim.RefKind.MINION)
FIELD = {name: index for index, name in enumerate(lanesim.info_fields())}

KIND_NAMES = {lanesim.MinionKind.MELEE: "melee", lanesim.MinionKind.CASTER: "caster", lanesim.MinionKind.SIEGE: "siege"}


def reach(kind: lanesim.MinionKind) -> float:
    """How far apart the centres of a champion and a minion of this kind may be for the champion's attack to begin."""
    return float(VALUES["champion.attack_range"] + VALUES["champion.radius"] + VALUES[KIND_NAMES[kind] + ".radius"])
