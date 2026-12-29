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
from scripts import ATTACK, CHAMPION_UNIT, CONTINUE, REACH_ON_CHAMPION, SECTION, STOP, TOWER_DANGER, VALUES, RecallAfter, Script, View, farm, legal, order  # noqa: E402

CAST_AT_UNIT = int(lanesim.Verb.CAST_AT_UNIT)
ORB_RANGE, ORB_RADIUS = float(VALUES["orb.range"]), float(VALUES["orb.radius"])
LOW = 0.25  # of HP: below it a champion goes home, and an enemy below it is attacked
RULES_FOR_THE_ORB = ("off", "wave", "champion", "mixed")


def tower_answers(v: View, spots: np.ndarray) -> np.ndarray:
    """Whether an enemy tower reaches these spots, (games, 2). It turns to whoever hits its champion, however many minions stand in front."""
    away = np.hypot(*np.moveaxis(spots[:, None] - v.enemy_towers, -1, 0))
    return ((away < TOWER_DANGER) & v.enemy_towers_stand).any(1)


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
    worth = np.zeros((games, 16), dtype=int)
    if rule != "champion" and ready.any():
        theirs = v.theirs[ready]
        there, places = theirs[..., 0] > 0, theirs[..., 4:6] * 1000.0
        hit = there[:, None] & (np.hypot(*np.moveaxis(places[:, :, None] - places[:, None], -1, 0)) <= ORB_RADIUS + VALUES["caster.radius"])
        kills = (hit & (theirs[:, None, :, 7] <= own[ready, 16, None, None])).sum(2)
        worth[ready] = np.where(there & (np.hypot(places[..., 0], places[..., 1]) <= ORB_RANGE) & ((hit.sum(2) >= 3) | (kills >= 2)), hit.sum(2) + 2 * kills, 0)
    answered = tower_answers(v, np.zeros((games, 2)))
    # Under a tower a circle that catches the champion by accident is answered as well.
    beside = v.foe_alive & (np.hypot(*(v.theirs[np.arange(games), worth.argmax(1), 4:6] * 1000.0 - v.foe).T) < 2 * ORB_RADIUS)
    at_wave = (worth.max(1) > 0) & ~(answered & beside)
    at_champion = ready & (v.foe_away <= ORB_RANGE) & ~answered
    if rule == "wave":
        at_champion[:] = False
    elif rule == "mixed":
        at_wave &= own[:, 12] > 0.5
    out = np.where(at_wave[:, None], order(games, CAST_AT_UNIT, worth.argmax(1)), actions)
    return np.where(at_champion[:, None], order(games, CAST_AT_UNIT, CHAMPION_UNIT), out).astype(np.int32)


def may_attack(v: View, within: float) -> np.ndarray:
    """Whether the enemy champion is this near and no tower would answer an attack on it."""
    stands = v.foe * np.maximum(0.0, 1.0 - REACH_ON_CHAMPION / np.maximum(np.hypot(*v.foe.T), 1.0))[:, None]
    return v.foe_alive & (v.foe_away <= within) & ~tower_answers(v, stands) & ~tower_answers(v, np.zeros((len(v.x), 2)))


class Laner:
    """Plays every row of a batch, with one rule for the Orb per row or one for all."""

    def __init__(self, rows: int, rule: str | list[str]):
        self.rules = [rule] * rows if isinstance(rule, str) else rule
        self.home = RecallAfter(rows)
        self.home.leaving[:] = False
        self.hunting = np.zeros(rows, dtype=bool)

    def act(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        v = View(obs, mask)
        self.home.leaving |= v.alive & (v.hp < LOW) & ~self.home.healing
        out = self.home.choose(1, v)
        punish = may_attack(v, 900.0) & (v.foe_hp < LOW) & (v.hp > v.foe_hp) & ~self.home.leaving
        out = np.where((punish & ~v.winding)[:, None], order(len(v.x), ATTACK, CHAMPION_UNIT), out)
        # An attack under way would go on, and follow the champion under its tower.
        out = legal(v, np.where((self.hunting & ~punish & (out[:, 0] == CONTINUE))[:, None], order(len(v.x), STOP), out))
        self.hunting = punish
        for rule in set(self.rules):
            if rule != "off":
                out = np.where((np.array(self.rules) == rule)[:, None], cast(v, out, rule), out)
        return out.astype(np.int32)


class PushAndLastHit(Script):
    """Take a last hit when there is one, otherwise attack the nearest minion."""

    def choose(self, step, v):
        last_hit = farm(v)
        return np.where((last_hit[:, 0] == ATTACK)[:, None], last_hit, farm(v, kills_only=False))


class Trade(scripts.Trade):
    """The trade of F0, which also stops where a tower would answer."""

    def __init__(self, games):
        super().__init__(games)
        self.hunting = np.zeros(games, dtype=bool)

    def choose(self, step, v):
        out = super().choose(step, v)
        at_champion = (out[:, 0] == ATTACK) & (out[:, 3] == CHAMPION_UNIT)
        go = at_champion & may_attack(v, 1100.0)
        out = np.where((at_champion & ~go)[:, None], farm(v), out)
        out = np.where((self.hunting & ~go & (out[:, 0] == CONTINUE))[:, None], order(len(v.x), STOP), out)
        self.hunting = go
        return out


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
    "trade": (("Trade", Trade), ("Keep farming", scripts.LastHit), 30),
}
