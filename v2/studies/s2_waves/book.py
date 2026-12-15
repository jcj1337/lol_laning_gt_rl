"""The wave validation book of stage S2: scripted scenarios with no champions.

One list of scenarios serves three readers: the coarse model (coarse.py) that predicts
them, the engine (run_book.py) that measures them, and the viewer, which loads
v2/data/scenarios.json. A scenario is a set of ruleset overrides and a script of sandbox
commands by tick. Serials follow spawn order per team, so a script can name a minion:
wave 1 is serials 1 to 6 (melee 1 to 3, casters 4 to 6), wave 2 is 7 to 12, and wave 3
is 13 to 19 with the siege minion at 16.
"""
from __future__ import annotations

from dataclasses import dataclass, field

TICKS = 30
SPAWN_X = 7632
NO_WAVES = {"waves.first_spawn_ms": 3_600_000}
WAVE = ["melee"] * 3 + ["caster"] * 3
SIEGE_WAVE = ["melee"] * 3 + ["siege"] + ["caster"] * 3
SPACING_TICKS = 24  # 0.8 s between the minions of a wave


@dataclass
class Scenario:
    id: str
    group: str
    title: str
    setup: str
    watch: str
    ruleset: dict[str, int] = field(default_factory=dict)
    start_s: int = 0
    duration_s: int = 600
    commands: list[dict] = field(default_factory=list)
    compare_with: str | None = None


def place(tick: int, team: int, kind: str, x: float, y: float = 0.0) -> dict:
    return {"tick": tick, "op": "place", "team": team, "kind": kind, "x": x, "y": y}


def remove(tick: int, team: int, serial: int) -> dict:
    return {"tick": tick, "op": "remove", "team": team, "serial": serial}


def damage(tick: int, team: int, serial: int, hp: float) -> dict:
    return {"tick": tick, "op": "damage", "team": team, "serial": serial, "amount": round(hp * 100)}


def wave_at_spawn(tick: int, team: int, kinds: list[str]) -> list[dict]:
    """A wave walking out of the team's spawn point, as the spawner would send it."""
    x = -SPAWN_X if team == 0 else SPAWN_X
    return [place(tick + i * SPACING_TICKS, team, kind, x) for i, kind in enumerate(kinds)]


def line(team: int, front_x: float, kinds: list[str]) -> list[dict]:
    """A group standing at tick 0: melee in front, the others behind, staggered across the lane."""
    back = -1 if team == 0 else 1
    commands = []
    melee = [k for k in kinds if k == "melee"]
    others = [k for k in kinds if k != "melee"]
    for i, kind in enumerate(melee):
        commands.append(place(0, team, kind, front_x + back * 20 * (i % 2), (i - (len(melee) - 1) / 2) * 110))
    for i, kind in enumerate(others):
        row, col = divmod(i, 4)
        commands.append(place(0, team, kind, front_x + back * (420 + 110 * row), (col - 1.5) * 110))
    return commands


def freeze(extra_casters: int) -> Scenario:
    # The fight stands just outside the reach of team 0's outer tower. Team 0's waves reach
    # it about 6 s before team 1's.
    return Scenario(
        id=f"hold-{extra_casters}",
        group="Near a tower",
        title=f"Fight outside team 0's tower, team 1 has {extra_casters} extra casters",
        setup=(f"At 0:00 a team 0 wave stands at x = -1180 and a team 1 wave at x = -974, just outside the reach of team 0's "
               f"outer tower. Team 1 has {extra_casters} extra caster minions. Waves spawn every 30 s from 0:05, so team 0's "
               "next wave arrives about 6 s before team 1's."),
        watch="Whether the fight stays where it is, moves into the tower, or moves back toward the lane, and how fast.",
        ruleset={"waves.first_spawn_ms": 5000, "minion.upgrade_first_ms": 0},
        duration_s=360,
        commands=line(0, -1180, WAVE) + line(1, -974, WAVE + ["caster"] * extra_casters),
    )


def scripted_waves(first_s: float, team: int, count: int) -> list[dict]:
    commands = []
    for n in range(count):
        kinds = SIEGE_WAVE if (n + 1) % 3 == 0 else WAVE
        commands += wave_at_spawn(round((first_s + 30 * n) * TICKS), team, kinds)
    return commands


CONTACT_1 = 1560  # tick: 0:52, just after the first waves meet
SCENARIOS: list[Scenario] = [
    Scenario("neutral", "Baseline", "Standard game, equal waves",
             "The standard game from 0:00. Both teams spawn the same waves at the same times.",
             "The game is an exact mirror, so the fight cannot leave the lane's midpoint. Watch how long each fight lasts, "
             "how many minions are left when the next wave arrives, and how the siege waves change that.",
             start_s=45, duration_s=1200),
    Scenario("nudge", "Baseline", "One melee minion starts 100 HP down",
             "The standard game. At 0:52, as the first waves meet, team 0's first melee minion loses 100 HP.",
             "Whether this small disadvantage dies out or grows from wave to wave.",
             start_s=45, duration_s=900, commands=[damage(CONTACT_1, 0, 1, 100)], compare_with="neutral"),
    Scenario("fight-6v6", "One fight", "One wave against one wave, no reinforcements",
             "No wave spawning. Three melee and three casters a side, 1,000 units apart.",
             "How long an even fight takes. It ends with both sides dead on the same tick.",
             ruleset=NO_WAVES | {"minion.upgrade_first_ms": 0}, duration_s=90, commands=line(0, -500, WAVE) + line(1, 500, WAVE)),
    Scenario("fight-7v6", "One fight", "One extra caster, no reinforcements",
             "No wave spawning. Team 0 has three melee and four casters against three melee and three casters.",
             "How many of team 0 survive, and with how much HP. This is the size of the advantage one caster gives.",
             ruleset=NO_WAVES | {"minion.upgrade_first_ms": 0}, duration_s=90, commands=line(0, -500, WAVE + ["caster"]) + line(1, 500, WAVE),
             compare_with="fight-6v6"),
    Scenario("fight-9v6", "One fight", "Three extra casters, no reinforcements",
             "No wave spawning. Team 0 has three melee and six casters against three melee and three casters.",
             "How many of team 0 survive.",
             ruleset=NO_WAVES | {"minion.upgrade_first_ms": 0}, duration_s=90, commands=line(0, -500, WAVE + ["caster"] * 3) + line(1, 500, WAVE),
             compare_with="fight-6v6"),
    Scenario("plus-1-caster", "Surplus", "Team 0 gets one extra caster with wave 2",
             "The standard game. One extra caster walks out of team 0's spawn behind its second wave, at 1:04.8.",
             "Whether the one-minion advantage grows, where the fight goes, and when it first reaches a tower.",
             start_s=75, duration_s=900, commands=[place(1944, 0, "caster", -SPAWN_X)], compare_with="neutral"),
    Scenario("plus-3-casters", "Surplus", "Team 0 gets three extra casters with wave 2",
             "The standard game. Three extra casters follow team 0's second wave.",
             "How much faster this pushes than one extra caster.",
             start_s=75, duration_s=900, commands=[place(1944 + 24 * i, 0, "caster", -SPAWN_X) for i in range(3)], compare_with="plus-1-caster"),
    Scenario("plus-wave", "Surplus", "Team 0 gets a whole extra wave with wave 2",
             "The standard game. A second full wave follows team 0's second wave out of its spawn.",
             "A large advantage: how fast it reaches team 1's tower and what is left when it gets there.",
             start_s=75, duration_s=900, commands=wave_at_spawn(1944, 0, WAVE), compare_with="plus-1-caster"),
    Scenario("thin-casters", "Surplus", "Team 1's three casters of wave 2 are removed in the fight",
             "The standard game. At 1:22, just after the second waves meet, team 1's three casters of that wave are removed, "
             "as if a champion had killed them.",
             "The same size of advantage as three extra casters, made by removing instead of adding.",
             start_s=75, duration_s=900, commands=[remove(2460, 1, s) for s in (10, 11, 12)], compare_with="plus-3-casters"),
    Scenario("crash-1-wave", "Crash and bounce", "One wave walks into the tower",
             "The standard game. At 0:52 team 1's whole first wave is removed, so team 0's first wave walks on alone to team 1's outer tower.",
             "How long the tower takes to kill the wave, where the next fight forms, and which way the lane moves afterwards.",
             start_s=45, duration_s=900, commands=[remove(CONTACT_1, 1, s) for s in range(1, 7)], compare_with="neutral"),
    Scenario("crash-3-waves", "Crash and bounce", "A stack of three waves walks into the tower",
             "The standard game, but team 0's first wave is three waves strong: 9 melee and 9 casters against 3 and 3.",
             "The stack against the tower and team 1's following waves, the damage to the tower, and what the lane does after the stack dies.",
             start_s=45, duration_s=900, commands=wave_at_spawn(900 + 144, 0, WAVE) + wave_at_spawn(900 + 288, 0, WAVE), compare_with="crash-1-wave"),
    Scenario("siege-surplus", "Siege waves", "Team 1's first siege minion is removed as it spawns",
             "The standard game. Team 1's siege minion of wave 3 is removed when it spawns at 1:32.4, so team 0's third wave has a siege minion and team 1's has none.",
             "What one siege minion is worth compared with one caster.",
             start_s=105, duration_s=900, commands=[remove(2773, 1, 16)], compare_with="plus-1-caster"),
    Scenario("siege-crash", "Siege waves", "A siege wave walks into the tower",
             "The standard game. At 1:52 team 1's whole third wave is removed, so team 0's siege wave walks on to the tower. "
             "The tower shoots the siege minion first and needs 8 shots for it.",
             "How much longer a siege wave lasts under the tower than a plain wave, and the tower's HP afterwards.",
             start_s=105, duration_s=900, commands=[remove(3360, 1, s) for s in range(13, 20)], compare_with="crash-1-wave"),
    freeze(0), freeze(2), freeze(3), freeze(4), freeze(6),
    Scenario("late-waves", "Timing", "Team 1's waves start 4 s late",
             "The spawner is off and both teams' first ten waves are scripted. Team 0's start at 0:30 and team 1's at 0:34, "
             "so equal waves meet about 700 units on team 1's side, and both reach that point at the same moment.",
             "Whether an even fight stays where the timing puts it.",
             ruleset=NO_WAVES, start_s=45, duration_s=420, commands=scripted_waves(30, 0, 10) + scripted_waves(34, 1, 10), compare_with="neutral"),
    Scenario("after-14", "Timing", "Equal waves from 13:00 to 18:00",
             "The standard game, shown from 13:00. At 14:00 waves start to come every 25 s, a siege minion comes with every "
             "second wave, and those waves have two melee minions. Minions walk faster from 10:00 and again from 15:00.",
             "How the later schedule changes the size of the fights at the midpoint.",
             start_s=780, duration_s=1080, compare_with="neutral"),
]
for s in SCENARIOS:
    s.commands.sort(key=lambda c: c["tick"])
BY_ID = {s.id: s for s in SCENARIOS}


def by_tick(scenario: Scenario) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for c in scenario.commands:
        out.setdefault(c["tick"], []).append(c)
    return out


def summarize(history: dict, tower_reach_x: float) -> dict:
    """Numbers that the predictions and the measurements are both stated in."""
    f0, f1, c0, c1 = history["front0"], history["front1"], history["count0"], history["count1"]
    n = len(f0)
    rows = []
    for t in range(0, n, 30):
        both = c0[t] > 0 and c1[t] > 0
        rows.append({"t": t, "count0": c0[t], "count1": c1[t],
                     "fight_x": round((f0[t] + f1[t]) / 2) if both and f1[t] - f0[t] < 900 else None,
                     "front0": round(f0[t]), "front1": round(f1[t])})
    first = lambda cond: next((t for t in range(n) if cond(t)), None)
    fights = [(f0[t] + f1[t]) / 2 for t in range(n) if c0[t] > 0 and c1[t] > 0 and f1[t] - f0[t] < 900]
    return {
        "every_30s": rows,
        "team0_reaches_tower_s": first(lambda t: c0[t] > 0 and f0[t] >= tower_reach_x),
        "team1_reaches_tower_s": first(lambda t: c1[t] > 0 and f1[t] <= -tower_reach_x),
        "fight_x_min": round(min(fights)) if fights else None,
        "fight_x_max": round(max(fights)) if fights else None,
        "max_count0": max(c0), "max_count1": max(c1),
        "final_count0": c0[-1], "final_count1": c1[-1],
        "tower_hp0": history.get("tower_hp0"), "tower_hp1": history.get("tower_hp1"),
        "end_hp0": history.get("end_hp0"), "end_hp1": history.get("end_hp1"),
        "last_death_s": history.get("last_death_s"),
    }
