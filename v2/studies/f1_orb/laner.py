"""The scripted players of the F1 study (docs/v2/f1_orb.md section 3): one way to play the lane, and four rules for the Orb.

The way to play is the same in every arm, so that two arms differ in the casts alone. It
last-hits, walks home when it is low on HP, and attacks an enemy champion that is low.
"""

import sys
from pathlib import Path

import numpy as np

import lanesim

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / folder) for folder in ("f0_decisions", "f0_pilots")]
import scripts  # noqa: E402
from scripts import ATTACK, CHAMPION_UNIT, REACH_ON_CHAMPION, SECTION, VALUES, RecallAfter, Script, View, farm, legal, order  # noqa: E402

CAST_AT_UNIT = int(lanesim.Verb.CAST_AT_UNIT)
ORB_RANGE, ORB_RADIUS = float(VALUES["orb.range"]), float(VALUES["orb.radius"])
LOW = 0.25  # of HP: below it a champion goes home, and an enemy below it is attacked
RULES_FOR_THE_ORB = ("off", "wave", "champion", "mixed")


def cast(v: View, actions: np.ndarray, rule: str) -> np.ndarray:
    """Replaces an action by a cast where the rule wants one. A cast disturbs neither a walk nor a windup.

    wave: at the minion with the most minions around it, if it hits three or kills two.
    champion: at the enemy champion whenever it is in range, unless a tower would answer.
    mixed: at the champion if possible, otherwise at the wave while more than half the mana is left.
    """
    if rule == "off":
        return actions
    games = len(actions)
    own = v.obs[:, SECTION["private"]]
    ready = (v.mask[:, CAST_AT_UNIT] > 0) & v.alive & ~v.recalling
    there = v.theirs[..., 0] > 0
    places = v.theirs[..., 4:6] * 1000.0
    hit = there[:, None] & (np.hypot(*np.moveaxis(places[:, :, None] - places[:, None], -1, 0)) <= ORB_RADIUS + VALUES["caster.radius"])
    kills = (hit & (v.theirs[:, None, :, 7] <= own[:, 16, None, None])).sum(2)
    worth = np.where(there & (np.hypot(places[..., 0], places[..., 1]) <= ORB_RANGE) & ((hit.sum(2) >= 3) | (kills >= 2)), hit.sum(2) + 2 * kills, 0)
    at_wave = ready & (worth.max(1) > 0)
    at_champion = ready & (v.foe_away <= ORB_RANGE) & ~v.unsafe(np.zeros((games, 2), dtype=np.float32))
    if rule == "wave":
        at_champion[:] = False
    elif rule == "champion":
        at_wave[:] = False
    else:
        at_wave &= own[:, 12] > 0.5
    out = np.where(at_wave[:, None], order(games, CAST_AT_UNIT, worth.argmax(1)), actions)
    return np.where(at_champion[:, None], order(games, CAST_AT_UNIT, CHAMPION_UNIT), out).astype(np.int32)


class Laner:
    """Plays every row of a batch, with one rule for the Orb per row or one for all."""

    def __init__(self, rows: int, rule: str | list[str]):
        self.rules = [rule] * rows if isinstance(rule, str) else rule
        self.home = RecallAfter(rows)
        self.home.leaving[:] = False

    def act(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        v = View(obs, mask)
        self.home.leaving |= v.alive & (v.hp < LOW) & ~self.home.healing
        out = self.home.choose(1, v)
        stands = v.foe * np.maximum(0.0, 1.0 - REACH_ON_CHAMPION / np.maximum(np.hypot(*v.foe.T), 1.0))[:, None]
        punish = v.foe_alive & (v.foe_away <= 900.0) & (v.foe_hp < LOW) & (v.hp > v.foe_hp) & ~v.unsafe(stands) & ~self.home.leaving
        out = legal(v, np.where((punish & ~v.winding)[:, None], order(len(v.x), ATTACK, CHAMPION_UNIT), out))
        for rule in set(self.rules):
            if rule != "off":
                out = np.where((np.array(self.rules) == rule)[:, None], cast(v, out, rule), out)
        return out.astype(np.int32)


class PushAndLastHit(Script):
    """Take a last hit when there is one, otherwise attack the nearest minion."""

    def choose(self, step, v):
        last_hit = farm(v)
        return np.where((last_hit[:, 0] == ATTACK)[:, None], last_hit, farm(v, kills_only=False))


class Casting:
    """An alternative of the window, with a rule for the Orb on top of it."""

    def __init__(self, script: Script, rule: str):
        self.script, self.rule = script, rule

    def act(self, step: int, v: View) -> np.ndarray:
        return cast(v, self.script.act(step, v), self.rule)


# Per decision: alternative A, alternative B, and the window in seconds.
ALTERNATIVES = {
    "wave": (("Push and last-hit", PushAndLastHit), ("Last-hit only", scripts.LastHit), 30),
    "contest": (("Contest", scripts.Contest), ("Concede", scripts.Concede), 30),
    "trade": (("Trade", scripts.Trade), ("Keep farming", scripts.LastHit), 30),
}
