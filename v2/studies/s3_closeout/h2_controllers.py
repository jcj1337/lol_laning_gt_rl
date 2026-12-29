"""Python controllers for champion 0. Each issues only move, attack and stop orders, from what the views show.

The words freeze, thin and tank are the study's. The engine knows none of them.
"""
from __future__ import annotations

import lanesim
import numpy as np

MOVE, ATTACK = 1, 2  # lanesim Order values
MELEE = 0


def dist(me, group):
    return np.hypot(group["x"] - me["x"], group["y"] - me["y"])


class Hold:
    """Stands at a spot outside or inside its own tower's reach and decides which enemy minions to attack.

    spot_x        where it stands. Enemy melee minions that target it stop 223 units short of it.
    last_hit      attack a minion that one attack kills.
    keep          thin (attack minions at any HP) while more than `keep` enemy minions are near and no allied minion is.
    surplus       thin while enemy minions near outnumber allied minions near by more than this. None: never.
    retreat_hp    walk back to x = -2400 below this HP (in HP), until the enemy minions near have let go.
    kite          with only casters near and no allied minion, pace across the lane so no caster completes an attack.
    """

    def __init__(self, spot_x=-1280.0, last_hit=True, keep=None, surplus=None, retreat_hp=0, kite=False, melee_first=True):
        self.spot_x, self.last_hit, self.keep, self.surplus = spot_x, last_hit, keep, surplus
        self.retreat_hp, self.kite, self.melee_first = retreat_hp, kite, melee_first
        self.kite_y = 450.0

    def walk(self, me, x, y):
        if me["order"] == MOVE and abs(me["destination_x"] - x) < 1 and abs(me["destination_y"] - y) < 1:
            return None
        if me["order"] != MOVE and abs(me["x"] - x) < 20 and abs(me["y"] - y) < 20:
            return None
        return lanesim.move(0, x, y)

    def attack(self, me, m):
        if me["order"] == ATTACK and me["target_serial"] == m["serial"]:
            return None
        return lanesim.attack_minion(0, int(m["serial"]))

    def __call__(self, obs):
        me, v = obs.me, obs.values
        if me["alive"] == 0:
            return None
        if me["action"] == 1:
            return None  # a windup finishes
        foe = obs.foe[obs.foe["x"] < 0.0]
        own = obs.own[obs.own["x"] > -2600.0]
        if me["hp"] < self.retreat_hp * 100 and foe.size:
            return self.walk(me, -2400.0, 0.0)
        if me["x"] < -3000.0 or foe.size == 0:
            return self.walk(me, self.spot_x, 0.0)
        reach = v["champion.attack_range"] + v["champion.radius"] + v["melee.radius"] - 15
        in_reach = foe[dist(me, foe) <= reach]
        if self.last_hit and in_reach.size:
            killable = in_reach[in_reach["hp"] <= me["attack_damage"]]
            if killable.size:
                return self.attack(me, killable[np.argmin(killable["hp"])])
        thin = (self.surplus is not None and own.size and foe.size - own.size > self.surplus) or \
               (self.keep is not None and own.size == 0 and foe.size > self.keep)
        if thin and in_reach.size:
            pool = in_reach
            if self.melee_first and (in_reach["kind"] == MELEE).any():
                pool = in_reach[in_reach["kind"] == MELEE]
            return self.attack(me, pool[np.lexsort((pool["serial"], pool["hp"]))[0]])
        if self.kite and own.size == 0 and not (foe["kind"] == MELEE).any():
            if abs(me["y"] - self.kite_y) < 30:
                self.kite_y = -self.kite_y
            return self.walk(me, self.spot_x, self.kite_y)
        if me["order"] == ATTACK:
            return lanesim.stop(0)
        return self.walk(me, self.spot_x, 0.0)
