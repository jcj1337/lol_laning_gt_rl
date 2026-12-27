"""Shared harness for the H-2 cause study. Read-only use of the installed lanesim package.

A controller is a function (obs) -> command or None, called once per tick for champion 0.
It sees only what the engine's views show, and issues move, attack and stop orders.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import lanesim
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "s3_lane"))
from lane_book import WAVE, line  # noqa: E402
from lane_run import command  # noqa: E402

TICKS = 30
RULESET_TEXT = (Path(__file__).resolve().parents[2] / "data" / "ruleset.toml").read_text(encoding="utf-8")
HOLD_RULES = {"waves.first_spawn_ms": 5000, "minion.upgrade_first_ms": 0}
BAND_OUT = -400.0  # farther out than this the fight is no longer near the tower (this study's choice; S2 used -700 for the midpoint)


def rules(overrides: dict[str, int]):
    text = RULESET_TEXT
    for key, value in overrides.items():
        text, count = re.subn(rf"(\[{re.escape(key)}\]\nvalue = )-?\d+", rf"\g<1>{value}", text)
        assert count == 1, key
    return lanesim.Ruleset.parse(text)


class Obs:
    def __init__(self, game, values, reach_x):
        self.tick = game.tick
        minions = game.minions()
        self.own = minions[minions["team"] == 0]
        self.foe = minions[minions["team"] == 1]
        self.me = game.champions()[0]
        self.values = values
        self.reach_x = reach_x  # a unit on the centre line is in tower 0's reach when x <= -reach_x

    def near(self, group, x_max=0.0):
        """Minions of a group on team 0's half, the ones that belong to the fight at the tower."""
        return group[group["x"] < x_max]


def run(extra: int, controller=None, bot=None, champ_x: float | None = -1500.0, own_x: float = -1180.0, foe_x: float = -974.0,
        seconds: int = 240, own_kinds=None, overrides: dict[str, int] | None = None) -> dict:
    r = rules(HOLD_RULES | (overrides or {}))
    v = r.values
    reach = v["tower.attack_range"] + v["melee.radius"]
    reach_x = v["lane.outer_tower_x"] - float(np.sqrt(reach**2 - v["lane.outer_tower_y"] ** 2))
    game = lanesim.Game(r)
    setup = line(0, own_x, WAVE if own_kinds is None else own_kinds) + line(1, foe_x, WAVE + ["caster"] * extra)
    if champ_x is not None:
        setup.append({"tick": 0, "op": "place_champion", "team": 0, "x": champ_x, "y": 0.0})
    front0, front1, n0, n1, cs, hp, alive, cx = [], [], [], [], [], [], [], []
    for tick in range(seconds * TICKS + 1):
        obs = Obs(game, v, reach_x)
        if tick % TICKS == 0:
            own, foe = obs.own[obs.own["x"] > -2600.0], obs.foe[obs.foe["x"] < 0.0]
            front0.append(float(own["x"].max()) if own.size else None)
            front1.append(float(obs.foe["x"].min()) if obs.foe.size else None)
            n0.append(int(own.size))
            n1.append(int(foe.size))
        cs.append(int(obs.me["creep_score"]))
        hp.append(int(obs.me["hp"]))
        alive.append(int(obs.me["alive"]))
        cx.append(float(obs.me["x"]))
        commands = [command(c) for c in setup] if tick == 0 else []
        if tick > 0 and controller is not None:
            c = controller(obs)
            if c is not None:
                commands.append(c)
        done = game.step(commands, 1, (bot, None))
        assert done == 1, (tick, game.failure)
    return {"front0": front0, "front1": front1, "n0": n0, "n1": n1, "cs": cs, "hp": hp, "alive": alive, "cx": cx, "reach_x": reach_x}


def measure(r: dict, horizon: int = 90) -> dict:
    """entered: the lane book's measure, the first second team 1's foremost minion is in tower 0's reach.
    left_out: the first second that minion is farther out than the S2 band's edge, or team 1 has none on this half.
    held: the first second either happened. A hold needs neither for the whole horizon."""
    reach = r["reach_x"]
    entered = next((s for s, x in enumerate(r["front1"]) if x is not None and x <= -reach), None)
    left_out = next((s for s, x in enumerate(r["front1"]) if s > 0 and (x is None or x > BAND_OUT)), None)
    ends = [s for s in (entered, left_out) if s is not None]
    t = horizon * TICKS
    hp = r["hp"][: t + 1]
    alive = r["alive"][: t + 1]
    in_band = sum(1 for x in r["front1"][: horizon + 1] if x is not None and -reach < x <= BAND_OUT)
    return {"entered_s": entered, "left_out_s": left_out, "held_s": min(ends) if ends else None, "in_band_s": in_band,
            "cs": r["cs"][t], "hp_lost": round(sum(max(a - b, 0) for a, b in zip(hp, hp[1:])) / 100, 1),
            "deaths": sum(1 for a, b in zip(alive, alive[1:]) if a == 1 and b == 0)}


def row(name: str, m: dict) -> str:
    def f(x):
        return " none" if x is None else f"{x:5d}"
    return (f"{name:<34} entered {f(m['entered_s'])}  left_out {f(m['left_out_s'])}  held {f(m['held_s'])}  "
            f"in_band_of_91 {m['in_band_s']:3d}  cs90 {m['cs']:3d}  hp_lost90 {m['hp_lost']:6.1f}  deaths90 {m['deaths']}")


def trace(r: dict, every: int = 5, upto: int = 120) -> str:
    out = []
    for s in range(0, upto + 1, every):
        f0, f1 = r["front0"][s], r["front1"][s]
        out.append(f"  t={s:3d}  own_front {'-' if f0 is None else round(f0):>6}  foe_front {'-' if f1 is None else round(f1):>6}  "
                   f"own {r['n0'][s]:2d}  foe {r['n1'][s]:2d}  champ_x {round(r['cx'][s * TICKS]):6d}  hp {r['hp'][s * TICKS] // 100:4d}")
    return "\n".join(out)
