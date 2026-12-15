"""Runs a scenario of the book in the engine, through the lanesim Python package."""
from __future__ import annotations

import re
from pathlib import Path

import lanesim
import numpy as np

from book import TICKS, Scenario, by_tick

RULESET_TEXT = (Path(__file__).resolve().parents[2] / "data" / "ruleset.toml").read_text(encoding="utf-8")
KIND = {"melee": lanesim.MinionKind.MELEE, "caster": lanesim.MinionKind.CASTER, "siege": lanesim.MinionKind.SIEGE}


def ruleset_text(overrides: dict[str, int]) -> str:
    """The base ruleset with some values replaced. An unknown key is an error."""
    text = RULESET_TEXT
    for key, value in overrides.items():
        text, count = re.subn(rf"(\[{re.escape(key)}\]\nvalue = )-?\d+", rf"\g<1>{value}", text)
        if count != 1:
            raise KeyError(key)
    return text


def command(c: dict):
    if c["op"] == "place":
        return lanesim.place_minion(c["team"], KIND[c["kind"]], c["x"], c["y"])
    if c["op"] == "remove":
        return lanesim.remove_minion(c["team"], c["serial"])
    return lanesim.damage_minion(c["team"], c["serial"], c["amount"])


def run(scenario: Scenario, overrides: dict[str, int] | None = None, seconds: int | None = None) -> dict:
    """The scenario's history, one sample per second. `overrides` come on top of the scenario's own."""
    rules = lanesim.Ruleset.parse(ruleset_text(scenario.ruleset | (overrides or {})))
    values = rules.values
    spawn_x = values["lane.minion_spawn_x"]
    game = lanesim.Game(rules)
    script = by_tick(scenario)
    seconds = scenario.start_s + scenario.duration_s if seconds is None else seconds
    h = {"front0": [], "front1": [], "count0": [], "count1": [], "hp0": [], "hp1": [], "tower0": [], "tower1": []}
    last_death, issued, living = None, 0, 0
    for tick in range(seconds * TICKS + 1):
        minions = game.minions()
        now_issued = int(minions["serial"].size)
        if tick % TICKS == 0:
            for team in (0, 1):
                mine = minions[minions["team"] == team]
                xs = mine["x"]
                edge = (-spawn_x if team == 0 else spawn_x) if xs.size == 0 else float(xs.max() if team == 0 else xs.min())
                h[f"front{team}"].append(round(edge, 1))
                h[f"count{team}"].append(int(xs.size))
                h[f"hp{team}"].append(int(mine["hp"].sum()) // 100)
            towers = game.towers()
            for team in (0, 1):
                outer = towers[(towers["team"] == team) & (towers["slot"] == 0)][0]
                h[f"tower{team}"].append(int(outer["hp"]) // 100 if outer["alive"] else 0)
        if now_issued < living:
            last_death = round(tick / TICKS, 1)
        living = now_issued
        done = game.step([command(c) for c in script.get(tick, [])], 1)
        if done != 1:
            raise RuntimeError(f"{scenario.id}: the game failed at tick {tick}: {game.failure!r}")
    h["tower_hp0"], h["tower_hp1"] = h["tower0"][-1], h["tower1"][-1]
    h["end_hp0"], h["end_hp1"] = h["hp0"][-1], h["hp1"][-1]
    h["last_death_s"] = last_death
    reach = values["tower.attack_range"] + values["melee.radius"]
    h["tower_reach_x"] = values["lane.outer_tower_x"] - float(np.sqrt(reach**2 - values["lane.outer_tower_y"] ** 2))
    h["digest"] = game.digest().hex()
    return h
