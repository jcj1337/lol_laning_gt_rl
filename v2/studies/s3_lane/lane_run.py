"""Runs a scenario of the lane book in the engine, through the lanesim Python package."""
from __future__ import annotations

import re
from pathlib import Path

import lanesim
import numpy as np

from lane_book import TICKS, Scenario, by_tick

RULESET_TEXT = (Path(__file__).resolve().parents[2] / "data" / "ruleset.toml").read_text(encoding="utf-8")
KIND = {"melee": lanesim.MinionKind.MELEE, "caster": lanesim.MinionKind.CASTER, "siege": lanesim.MinionKind.SIEGE}
BOT = {None: None, "still": lanesim.BotKind.STILL, "passive": lanesim.BotKind.PASSIVE, "last_hitter": lanesim.BotKind.LAST_HITTER,
       "pusher": lanesim.BotKind.PUSHER}


def ruleset_text(overrides: dict[str, int]) -> str:
    """The base ruleset with some values replaced. An unknown key is an error."""
    text = RULESET_TEXT
    for key, value in overrides.items():
        text, count = re.subn(rf"(\[{re.escape(key)}\]\nvalue = )-?\d+", rf"\g<1>{value}", text)
        if count != 1:
            raise KeyError(key)
    return text


def command(c: dict):
    op, team = c["op"], c["team"]
    if op == "place":
        return lanesim.place_minion(team, KIND[c["kind"]], c["x"], c["y"])
    if op == "remove":
        return lanesim.remove_minion(team, c["serial"])
    if op == "damage":
        return lanesim.damage_minion(team, c["serial"], c["amount"])
    if op == "place_champion":
        return lanesim.place_champion(team, c["x"], c["y"])
    if op == "level":
        return lanesim.set_champion_level(team, c["level"])
    if op == "move":
        return lanesim.move(team, c["x"], c["y"])
    if op == "stop":
        return lanesim.stop(team)
    if op == "recall":
        return lanesim.recall(team)
    if op == "attack":
        if c["target"] == "minion":
            return lanesim.attack_minion(team, c["serial"])
        return lanesim.attack_tower(team, c["serial"]) if c["target"] == "tower" else lanesim.attack_champion(team)
    raise KeyError(op)


def run(scenario: Scenario, overrides: dict[str, int] | None = None) -> dict:
    """The scenario's history. Lane samples are one per second, champion samples one per tick."""
    rules = lanesim.Ruleset.parse(ruleset_text(scenario.ruleset | (overrides or {})))
    values = rules.values
    spawn_x = values["lane.minion_spawn_x"]
    game = lanesim.Game(rules)
    script = by_tick(scenario)
    bots = (BOT[scenario.bots[0]], BOT[scenario.bots[1]])
    seconds = scenario.start_s + scenario.duration_s
    h = {"front0": [], "front1": [], "count0": [], "count1": [], "hp0": [], "hp1": [], "tower0": [], "tower1": []}
    champ = {key: [[], []] for key in ("x", "hp", "cs", "gold", "xp", "level", "alive")}
    tower_target_kind: list[int] = []  # team 0's and team 1's outer tower, packed as 10 * a + b
    created = [0, 0]
    for tick in range(seconds * TICKS + 1):
        minions = game.minions()
        champions = game.champions()
        towers = game.towers()
        for team in (0, 1):
            mine = minions[minions["team"] == team]
            if mine.size:
                created[team] = max(created[team], int(mine["serial"].max()))
            c = champions[team]
            champ["x"][team].append(round(float(c["x"]), 1))
            champ["hp"][team].append(int(c["hp"]))
            champ["cs"][team].append(int(c["creep_score"]))
            champ["gold"][team].append(int(c["gold"]))
            champ["xp"][team].append(int(c["xp"]))
            champ["level"][team].append(int(c["level"]))
            champ["alive"][team].append(int(c["alive"]))
        outers = [towers[(towers["team"] == team) & (towers["slot"] == 0)][0] for team in (0, 1)]
        tower_target_kind.append(10 * int(outers[0]["target_kind"]) + int(outers[1]["target_kind"]))
        if tick % TICKS == 0:
            for team in (0, 1):
                mine = minions[minions["team"] == team]
                xs = mine["x"]
                edge = (-spawn_x if team == 0 else spawn_x) if xs.size == 0 else float(xs.max() if team == 0 else xs.min())
                h[f"front{team}"].append(round(edge, 1))
                h[f"count{team}"].append(int(xs.size))
                h[f"hp{team}"].append(int(mine["hp"].sum()) // 100)
                h[f"tower{team}"].append(int(outers[team]["hp"]) // 100 if outers[team]["alive"] else 0)
        done = game.step([command(c) for c in script.get(tick, [])], 1, bots)
        if done != 1:
            raise RuntimeError(f"{scenario.id}: the game failed at tick {tick}: {game.failure!r}")
    living = [int((game.minions()["team"] == team).sum()) for team in (0, 1)]
    reach = values["tower.attack_range"] + values["melee.radius"]
    return {"lane": h, "champ": champ, "tower_target_kind": tower_target_kind, "created": created,
            "died": [created[0] - living[0], created[1] - living[1]],
            "tower_reach_x": values["lane.outer_tower_x"] - float(np.sqrt(reach**2 - values["lane.outer_tower_y"] ** 2)),
            "digest": game.digest().hex()}


def first_second(values: list, test) -> int | None:
    for second, value in enumerate(values):
        if test(value):
            return second
    return None


def summarize(r: dict) -> dict:
    """The numbers the predictions are judged against."""
    champ, lane, reach = r["champ"], r["lane"], r["tower_reach_x"]
    out: dict = {"died0": r["died"][0], "died1": r["died"][1]}
    for team in (0, 1):
        alive = champ["alive"][team]
        hp = champ["hp"][team]
        out[f"cs{team}"] = champ["cs"][team][-1]
        out[f"gold{team}"] = champ["gold"][team][-1] // 100
        out[f"level{team}"] = champ["level"][team][-1]
        out[f"xp{team}"] = champ["xp"][team][-1] // 100
        out[f"deaths{team}"] = sum(1 for a, b in zip(alive, alive[1:]) if a == 1 and b == 0)
        out[f"hp_lost{team}"] = round(sum(max(a - b, 0) for a, b in zip(hp, hp[1:])) / 100, 1)
        out[f"end_x{team}"] = champ["x"][team][-1]
    out["cs_share0"] = round(out["cs0"] / r["died"][1], 3) if r["died"][1] else None
    out["cs_share1"] = round(out["cs1"] / r["died"][0], 3) if r["died"][0] else None
    # A front is "at a tower" when its foremost minion is inside that tower's reach along the centre line.
    out["team1_wave_at_tower0_s"] = first_second(list(zip(lane["front1"], lane["count1"])), lambda v: v[1] > 0 and v[0] <= -reach)
    out["team0_wave_at_tower1_s"] = first_second(list(zip(lane["front0"], lane["count0"])), lambda v: v[1] > 0 and v[0] >= reach)
    out["tower_hp0"], out["tower_hp1"] = lane["tower0"][-1], lane["tower1"][-1]
    out["fight_x_last"] = round((lane["front0"][-1] + lane["front1"][-1]) / 2, 1) if lane["count0"][-1] and lane["count1"][-1] else None
    return out
