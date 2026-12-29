"""The scripted alternatives of the decision experiment (docs/v2/f0_decisions.md section 3).

A script sees what an agent sees: the delayed observation, once per decision interval. It
answers with the agent's own actions. It works on many games at once and at either seat,
because an observation is always written from the seat's own side.
"""

import numpy as np

import lanesim

from common import VALUES

SECTION = {name: slice(start, start + rows * size) for name, start, rows, size, _ in lanesim.obs_sections()}
CONTINUE, STOP, MOVE, ATTACK, RECALL = (int(getattr(lanesim.Verb, name)) for name in ("CONTINUE", "STOP", "MOVE", "ATTACK", "RECALL"))
CHAMPION_UNIT = 16
STEPS = np.array([50.0, 150.0, 400.0, 1000.0])
STEPS_PER_SECOND = 7.5

RANGE = float(VALUES["champion.attack_range"] + VALUES["champion.radius"])
REACH_ON_MINION = RANGE + float(VALUES["melee.radius"])
REACH_ON_CHAMPION = RANGE + float(VALUES["champion.radius"])
TOWER_DANGER = float(VALUES["tower.attack_range"] + VALUES["champion.radius"]) + 150.0
CROWD = 4  # with this many minions on the champion, every script walks back
OUT_OF_THREAT = REACH_ON_CHAMPION + 40.0  # the enemy champion walks 44 units in a decision


class View:
    """The named parts of a batch of observations, in units and relative to the champion. Forward is positive x."""

    def __init__(self, obs: np.ndarray, mask: np.ndarray):
        own, foe = obs[:, SECTION["private"]], obs[:, SECTION["enemy_champion"]]
        self.obs, self.mask = obs, mask
        self.attacking, self.recalling, self.winding, self.alive = (own[:, i] > 0 for i in (5, 6, 7, 10))
        me = obs[:, SECTION["self"]]
        self.x, self.y = me[:, 0] * VALUES["lane.fountain_x"], me[:, 1] * VALUES["lane.half_width"]
        self.hp, self.damage = me[:, 2], me[:, 5]  # the damage in hundreds of HP
        self.foe_alive, self.foe = foe[:, 0] > 0, foe[:, 1:3] * 1000.0
        self.foe_hp = foe[:, 3]
        self.foe_away = np.where(self.foe_alive, np.hypot(*self.foe.T), np.inf)
        towers = obs[:, SECTION["towers"]].reshape(-1, 4, 6)
        self.own_outer, self.enemy_towers, self.enemy_towers_stand = towers[:, 0, 1:3] * 1000.0, towers[:, 2:, 1:3] * 1000.0, towers[:, 2:, 0] > 0
        self.own_outer_stands = towers[:, 0, 0] > 0
        self.ours, self.theirs = (obs[:, SECTION[name]].reshape(-1, 16, 10) for name in ("ally_minions", "enemy_minions"))
        self.on_us = (self.theirs[..., 0] * self.theirs[..., 9]).sum(1)
        near = np.hypot(*(self.ours[:, None, :, 4:6] * 1000.0 - self.enemy_towers[:, :, None]).transpose(3, 0, 1, 2)) <= VALUES["tower.attack_range"]
        # A tower shoots our minions first. With only one left in range, its next target could be the champion.
        self.shooting = self.enemy_towers_stand & ((near & (self.ours[:, None, :, 0] > 0)).sum(2) < 2)

    def unsafe(self, spots: np.ndarray) -> np.ndarray:
        """Whether a champion at these spots, (games, ..., 2), would be shot at by a tower."""
        extra = (1,) * (spots.ndim - 2)
        towers = self.enemy_towers.reshape(-1, *extra, 2, 2)
        away = np.hypot(*np.moveaxis(spots[..., None, :] - towers, -1, 0))
        return ((away < TOWER_DANGER) & self.shooting.reshape(-1, *extra, 2)).any(-1)


def order(games: int, verb: int = CONTINUE, unit=0) -> np.ndarray:
    out = np.zeros((games, 4), dtype=np.int32)
    out[:, 0], out[:, 3] = verb, unit
    return out


def walk(to: np.ndarray) -> np.ndarray:
    """A move toward these points, by the nearest of 16 directions and the longest step that does not pass them."""
    away = np.hypot(*to.T)
    out = order(len(to), MOVE)
    out[:, 1] = np.round(np.arctan2(to[:, 1], to[:, 0]) / (np.pi / 8)).astype(int) % 16
    out[:, 2] = np.clip(np.searchsorted(STEPS, away + 25.0) - 1, 0, 3)
    out[away < 60.0] = 0
    return out


def farm(v: View, kills_only: bool = True, extra: float = 300.0, forward: bool = False, avoid: bool = False) -> np.ndarray:
    """Take minions from behind our own wave.

    `kills_only` attacks a minion only when one attack removes its HP, the weakest first,
    and otherwise it attacks the nearest one. `extra` is how far it walks for a minion
    beyond its reach. `forward` waits within reach of their foremost minion and not behind
    our own. `avoid` gives up every minion and every spot inside the enemy champion's reach.
    """
    games = len(v.x)
    places, there = v.theirs[..., 4:6] * 1000.0, v.theirs[..., 0] > 0
    away = np.hypot(places[..., 0], places[..., 1])
    stands = places * np.maximum(0.0, 1.0 - REACH_ON_MINION / np.maximum(away, 1.0))[..., None]
    fit = there & (away <= REACH_ON_MINION + extra) & ~v.unsafe(stands)
    if kills_only:
        fit &= v.theirs[..., 7] <= v.damage[:, None]
    if avoid:
        fit &= ~v.foe_alive[:, None] | (np.hypot(*np.moveaxis(stands - v.foe[:, None], -1, 0)) > OUT_OF_THREAT)
    best = np.where(fit, v.theirs[..., 7] if kills_only else away, np.inf).argmin(1)
    any_fit = fit.any(1)

    def foremost(rows: np.ndarray, sign: float) -> np.ndarray:
        return sign * np.where(rows[..., 0] > 0, sign * rows[..., 4] * 1000.0, -np.inf).max(1)

    ours, theirs = foremost(v.ours, 1.0), foremost(v.theirs, -1.0)
    home = np.where(v.own_outer_stands, v.own_outer[:, 0], v.own_outer[:, 0] - 1500.0) - 200.0
    x = np.maximum(ours - 250.0, home)
    if forward:
        x = np.where(np.isfinite(theirs), np.maximum(x, theirs - 450.0), x)
    spot = np.stack([x, -v.y], axis=1)
    if avoid:
        close = v.foe_alive & (np.hypot(*(spot - v.foe).T) < OUT_OF_THREAT)
        spot[:, 0] = np.where(close, np.minimum(spot[:, 0], v.foe[:, 0] - OUT_OF_THREAT), spot[:, 0])
    out = np.where((~v.unsafe(spot))[:, None], walk(spot), order(games))
    out[v.attacking] = CONTINUE  # an attack under way goes on until its target dies
    if avoid:
        out = np.where((v.foe_away < OUT_OF_THREAT)[:, None], walk(spot), out)
    out = np.where(any_fit[:, None], order(games, ATTACK, best), out)
    danger = v.unsafe(np.zeros((games, 2), dtype=np.float32)) | (v.on_us >= CROWD)
    back = np.zeros((games, 2)) + [-400.0, 0.0]
    out = np.where(danger[:, None], walk(back), out)
    out[v.winding & ~danger] = CONTINUE
    return out


def legal(v: View, actions: np.ndarray) -> np.ndarray:
    allowed = v.mask[np.arange(len(actions)), actions[:, 0]] > 0
    return np.where((allowed & v.alive)[:, None], actions, 0).astype(np.int32)


class Script:
    """One alternative in a batch of games. `act` is called once per decision, `step` counting from the start of the window."""

    def __init__(self, games: int):
        self.leaving = np.ones(games, dtype=bool)
        self.healing = np.zeros(games, dtype=bool)

    def act(self, step: int, v: View) -> np.ndarray:
        return legal(v, self.choose(step, v))

    def choose(self, step: int, v: View) -> np.ndarray:
        raise NotImplementedError


class LastHit(Script):
    def choose(self, step, v):
        return farm(v)


class Push(Script):
    def choose(self, step, v):
        return farm(v, kills_only=False)


class Contest(Script):
    def choose(self, step, v):
        return farm(v, extra=600.0, forward=True)


class Concede(Script):
    def choose(self, step, v):
        return farm(v, extra=600.0, avoid=True)


class Trade(Script):
    """Attack the enemy champion for 8 s or until our HP falls under 25%, then last-hit."""

    STEPS = 60
    LEAST_HP = 0.25

    def __init__(self, games):
        super().__init__(games)
        self.trading = np.ones(games, dtype=bool)

    def choose(self, step, v):
        ends = self.trading & ((step >= self.STEPS) | (v.hp < self.LEAST_HP))
        self.trading &= ~ends
        stands = v.foe * np.maximum(0.0, 1.0 - REACH_ON_CHAMPION / np.maximum(np.hypot(*v.foe.T), 1.0))[:, None]
        go = v.foe_alive & (v.foe_away <= 1100.0) & ~v.unsafe(stands)
        out = np.where((go & self.trading)[:, None], order(len(v.x), ATTACK, CHAMPION_UNIT), farm(v))
        return np.where(ends[:, None], order(len(v.x), STOP), out)


class RecallAfter(Script):
    """Last-hit for some decisions, walk clear of the enemy, recall, wait for full HP, walk back and last-hit."""

    farm_steps = 0

    def choose(self, step, v):
        out = farm(v)
        if step < self.farm_steps:
            return out
        at_home = v.x < 850.0 - VALUES["lane.fountain_x"]
        self.healing |= self.leaving & (at_home | ~v.alive)
        self.leaving &= ~self.healing
        self.healing &= v.hp < 0.95
        minions = np.where(v.theirs[..., 0] > 0, np.hypot(v.theirs[..., 4], v.theirs[..., 5]) * 1000.0, np.inf).min(1)
        clear = (v.foe_away > 1200.0) & (minions > 900.0) & ~v.unsafe(np.zeros((len(v.x), 2), dtype=np.float32))
        start = np.where(v.recalling[:, None], 0, order(len(v.x), RECALL))
        retreat = walk(np.stack([np.full(len(v.x), -1000.0), -v.y], axis=1))
        out = np.where(self.healing[:, None], order(len(v.x)), out)
        return np.where(self.leaving[:, None], np.where((clear | v.recalling)[:, None], start, retreat), out)


class RecallNow(RecallAfter):
    pass


class FarmThenRecall(RecallAfter):
    farm_steps = 225  # 30 s, one wave


# Per decision: alternative A, alternative B, and the window in seconds.
ALTERNATIVES = {
    "recall": (("Recall now", RecallNow), ("Farm the next wave, then recall", FarmThenRecall), 100),
    "wave": (("Push", Push), ("Last-hit only", LastHit), 30),
    "contest": (("Contest", Contest), ("Concede", Concede), 30),
    "trade": (("Trade", Trade), ("Keep farming", LastHit), 30),
}


class FarmPlayer:
    """The scripted last-hitter as a player of both seats of every game."""

    def act(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        v = View(obs, mask)
        return legal(v, farm(v))
