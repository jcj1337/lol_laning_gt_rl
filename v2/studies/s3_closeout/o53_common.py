"""Shared helpers for the O-53 measurements: a quiet game, and a counter of minion attacks that complete."""
from __future__ import annotations

import re
from pathlib import Path

import lanesim

RULESET_TEXT = (Path(__file__).resolve().parents[2] / "data" / "ruleset.toml").read_text(encoding="utf-8")
KINDS = {"melee": lanesim.MinionKind.MELEE, "caster": lanesim.MinionKind.CASTER, "siege": lanesim.MinionKind.SIEGE}
KIND_NAME = {int(v): k for k, v in KINDS.items()}
WINDING_UP = int(lanesim.Action.WINDING_UP)
CHAMPION = int(lanesim.RefKind.CHAMPION)
MINION = int(lanesim.RefKind.MINION)
SUBTICKS = lanesim.SUBTICKS_PER_TICK


def quiet_rules(overrides: dict[str, int] | None = None) -> lanesim.Ruleset:
    """The base ruleset with no wave for an hour, so a game holds only what a script places."""
    text = RULESET_TEXT
    for key, value in ({"waves.first_spawn_ms": 3_600_000} | (overrides or {})).items():
        text, count = re.subn(rf"(\[{re.escape(key)}\]\nvalue = )-?\d+", rf"\g<1>{value}", text)
        if count != 1:
            raise KeyError(key)
    return lanesim.Ruleset.parse(text)


def hit_on_champion(values: dict, kind: str, armor_thousandths: int = 25_000) -> int:
    """What one hit of a minion of `kind` takes from a level-1 champion, in hundredths (combat.cpp lines 17, 60 to 62)."""
    after_armor = values[f"{kind}.ad"] * 100_000 // (100_000 + armor_thousandths)
    return after_armor * values["minion.champion_damage_share"] // lanesim.SHARE_SCALE


class Tally:
    """Counts, per step, what the minions of one team did.

    A windup that ends in a hit or a launch leaves the attack timer alone. A cancelled one puts the timer back
    (targeting.cpp lines 166 to 170). That difference tells the two apart from outside the engine.
    """

    def __init__(self, team: int) -> None:
        self.team = team
        self.completed = {(k, t): 0 for k in KINDS for t in ("champion", "minion")}
        self.cancelled = {k: 0 for k in KINDS}
        self.targeting_ticks = {k: 0 for k in KINDS}
        self.died_mid_windup = 0
        self.last_targeted_tick = -1
        self._before = None
        self._tick = 0

    def before(self, game: lanesim.Game) -> None:
        minions = game.minions()
        self._before = minions[minions["team"] == self.team].copy()
        self._tick = game.tick
        for m in self._before:
            if int(m["target_kind"]) == CHAMPION:
                self.targeting_ticks[KIND_NAME[int(m["kind"])]] += 1
                self.last_targeted_tick = game.tick

    def after(self, game: lanesim.Game) -> None:
        minions = game.minions()
        mine = {int(m["serial"]): m for m in minions[minions["team"] == self.team]}
        for b in self._before:
            if int(b["action"]) != WINDING_UP:
                continue
            kind = KIND_NAME[int(b["kind"])]
            target = "champion" if int(b["target_kind"]) == CHAMPION else "minion"
            a = mine.get(int(b["serial"]))
            if a is None:
                if int(b["windup_ends_at"]) <= self._tick * SUBTICKS:
                    self.died_mid_windup += 1
                continue
            if int(a["action"]) == WINDING_UP and int(a["windup_ends_at"]) == int(b["windup_ends_at"]):
                continue
            if int(a["attack_ready_at"]) == int(b["attack_ready_at"]):
                self.completed[(kind, target)] += 1
            elif target == "champion":
                self.cancelled[kind] += 1
