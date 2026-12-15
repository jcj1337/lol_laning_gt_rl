"""The lane book of stage S3: scripted scenarios with champions.

Each scenario names the scripted controller of each champion (or none), a script of
commands by tick, and an expectation that was written before the engine ran it. The
viewer loads the same list from v2/data/scenarios_s3.json, where the owner can take a
champion over by hand.

The words used here for what a scenario is about (farming, trading, holding a wave) are
the study's. The engine knows none of them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

TICKS = 30
NO_WAVES = {"waves.first_spawn_ms": 3_600_000}
WAVE = ["melee"] * 3 + ["caster"] * 3


@dataclass
class Scenario:
    id: str
    group: str
    title: str
    setup: str
    watch: str
    prediction: str
    bots: tuple[str | None, str | None] = (None, None)
    play_as: int | None = None
    ruleset: dict[str, int] = field(default_factory=dict)
    start_s: int = 0
    duration_s: int = 300
    commands: list[dict] = field(default_factory=list)


def place(tick: int, team: int, kind: str, x: float, y: float = 0.0) -> dict:
    return {"tick": tick, "op": "place", "team": team, "kind": kind, "x": x, "y": y}


def place_champion(tick: int, team: int, x: float, y: float = 0.0) -> dict:
    return {"tick": tick, "op": "place_champion", "team": team, "x": x, "y": y}


def level(tick: int, team: int, value: int) -> dict:
    return {"tick": tick, "op": "level", "team": team, "level": value}


def move(tick: int, team: int, x: float, y: float = 0.0) -> dict:
    return {"tick": tick, "op": "move", "team": team, "x": x, "y": y}


def attack_champion(tick: int, team: int) -> dict:
    return {"tick": tick, "op": "attack", "team": team, "target": "champion", "serial": 0}


def stop(tick: int, team: int) -> dict:
    return {"tick": tick, "op": "stop", "team": team}


def recall(tick: int, team: int) -> dict:
    return {"tick": tick, "op": "recall", "team": team}


def line(team: int, front_x: float, kinds: list[str]) -> list[dict]:
    """A group standing at tick 0: melee in front, the others 420 behind, spread across the lane."""
    back = -1 if team == 0 else 1
    melee = [k for k in kinds if k == "melee"]
    others = [k for k in kinds if k != "melee"]
    commands = [place(0, team, k, front_x + back * 20 * (i % 2), (i - (len(melee) - 1) / 2) * 110) for i, k in enumerate(melee)]
    for i, k in enumerate(others):
        row, col = divmod(i, 4)
        commands.append(place(0, team, k, front_x + back * (420 + 110 * row), (col - 1.5) * 110))
    return commands


def both_at_towers() -> list[dict]:
    return [place_champion(0, 0, -1800.0), place_champion(0, 1, 1800.0)]


def trade(with_wave: bool) -> Scenario:
    # Champion 0 attacks champion 1 three times and then walks away. With waves, the two
    # waves are already fighting at the lane, so every minion has a minion to attack.
    minions = line(0, -103.0, WAVE) + line(1, 103.0, WAVE) if with_wave else []
    return Scenario(
        id="trade-into-wave" if with_wave else "trade-alone",
        group="Trading",
        title="Three attacks on the enemy champion" + (" beside two fighting waves" if with_wave else ", no minions near"),
        setup=("No wave spawning. " + ("Two waves of three melee and three caster minions fight at the lane. " if with_wave else "") +
               "Champion 1 stands still at (400, 200). Champion 0 stands at (-150, 200), attacks champion 1 at 0:01, and after its third "
               "attack has left walks back to x = -900."),
        watch="How much HP each champion loses, which minions turn on champion 0, and when they give up.",
        prediction=("The three attacks deal 3 x 43.2 = 129.6 HP to champion 1. " +
                    ("Each team 1 minion that has champion 0 inside its acquisition range answers the call for help as soon as it is between "
                     "attacks: from the positions, the three melee minions and one or two casters. They keep at it until 2.5 s after the last "
                     "attack began and then until their next look for a better target, 6 to 9 s in all. We expect champion 0 to lose between "
                     "80 and 200 HP, the same order as what it deals. Team 0's minions do not answer: champion 1 attacks nobody."
                     if with_wave else "Champion 0 loses no HP.")),
        bots=(None, None),
        play_as=None,
        ruleset=NO_WAVES | {"minion.upgrade_first_ms": 3_600_000},
        duration_s=30,
        commands=[place_champion(0, 0, -150.0, 200.0), place_champion(0, 1, 400.0, 200.0)] + minions +
                 [attack_champion(30, 0), move(30 + 105, 0, -900.0, 200.0)],
    )


def hold(extra_casters: int, controller: str | None) -> Scenario:
    who = "the last-hitting controller" if controller else "no champion"
    return Scenario(
        id=f"hold-{extra_casters}-{'lasthit' if controller else 'empty'}",
        group="Holding a wave",
        title=f"Fight outside team 0's tower, team 1 has {extra_casters} extra casters, {who}",
        setup=(f"The S2 scenario hold-{extra_casters}: at 0:00 a team 0 wave stands at x = -1180 and a team 1 wave at x = -974, just outside the "
               f"reach of team 0's outer tower, and team 1 has {extra_casters} extra caster minions. Waves spawn every 30 s from 0:05. "
               + ("Team 0's champion stands behind its wave under the last-hitting controller. " if controller else "Team 0's champion stays at its fountain. ")
               + "Team 1's champion stays at its fountain."),
        watch="How long the fight stays outside the tower's reach, and which way it leaves.",
        prediction=("Hypothesis H-2: with the last-hitting controller the fight stays outside the reach of team 0's tower for at least 90 s. "
                    "We expect it to hold: a last hit removes a minion slightly earlier than its wave would have, which can only help team 0's wave. "
                    "We do not expect the champion to change by much where the fight goes, because it attacks only minions that are about to die."
                    if controller else
                    "The S2 result for this scenario, measured again as the comparison for the run with a champion."),
        bots=(controller, None),
        play_as=None,
        ruleset={"waves.first_spawn_ms": 5000, "minion.upgrade_first_ms": 0},
        duration_s=240,
        commands=line(0, -1180.0, WAVE) + line(1, -974.0, WAVE + ["caster"] * extra_casters) +
                 ([place_champion(0, 0, -1500.0)] if controller else []),
    )


SCENARIOS: list[Scenario] = [
    Scenario(
        id="farm-lasthit",
        group="Farming",
        title="Last-hitting against an empty lane",
        setup="The standard game. Team 0's champion starts beside its outer tower under the last-hitting controller. Team 1's champion stays at its fountain.",
        watch="How many of the enemy minions that die are credited to the champion, and where the fight goes.",
        prediction=("The controller attacks a minion once one attack would kill it (54 HP at level 1). Its hit lands about half a second later, "
                    "and in that time an allied minion can kill the target first. We expect between 50% and 75% of the enemy minions that die in "
                    "5 minutes to be credited to it. The fight should drift toward team 1's side, slowly. (Written after the benchmark had shown "
                    "104 credited minions in 20 minutes for this controller against the pushing one, which is a different pairing.)"),
        bots=("last_hitter", None),
        duration_s=300,
        commands=both_at_towers()[:1],
    ),
    Scenario(
        id="farm-push",
        group="Farming",
        title="Attacking without pause against an empty lane",
        setup="The standard game. Team 0's champion starts beside its outer tower under the pushing controller. Team 1's champion stays at its fountain.",
        watch="How soon team 0's wave reaches team 1's tower, and how many kills the champion gets compared with last-hitting.",
        prediction=("A champion's 54 damage every 1.52 s is about as much as three melee minions deal. With that added to every fight, team 0's "
                    "wave should reach team 1's tower before 3:00. The champion is credited with fewer than half of the minions that die, because it "
                    "spends attacks on minions at full HP."),
        bots=("pusher", None),
        duration_s=300,
        commands=both_at_towers()[:1],
    ),
    Scenario(
        id="farm-mirror",
        group="Farming",
        title="Two last-hitting champions",
        setup="The standard game. Both champions start beside their outer towers under the last-hitting controller.",
        watch="Whether the game stays a mirror image of itself, and how the creep score compares with the empty-lane run.",
        prediction=("The game is an exact mirror: equal creep score, gold and level at every second, and the fight never leaves x = 0. Each "
                    "champion's creep score is within a few minions of the farm-lasthit run."),
        bots=("last_hitter", "last_hitter"),
        duration_s=300,
        commands=both_at_towers(),
    ),
    Scenario(
        id="lasthit-vs-push",
        group="Farming",
        title="Last-hitting against a champion that attacks without pause",
        setup="The standard game. Team 0's champion last-hits and team 1's attacks without pause. Neither attacks the other champion.",
        watch="Where the fight goes, whether team 0 ends up farming under its tower, and who has more gold at 5:00.",
        prediction=("Team 1's wave pushes into team 0's tower within 3 minutes. Under the tower the last-hitting controller loses minions to tower "
                    "shots, so its share of credited minions falls below its empty-lane share. Team 1's champion follows its wave into the tower's "
                    "range only while minions take the shots. We do not predict who has more gold."),
        bots=("last_hitter", "pusher"),
        duration_s=300,
        commands=both_at_towers(),
    ),
    Scenario(
        id="under-tower",
        group="Farming",
        title="Last-hitting under the tower against a double wave",
        setup=("No wave spawning. Two team 1 waves (six melee, six casters) walk into team 0's outer tower with no team 0 minions on the lane. "
               "Team 0's champion stands at its tower under the last-hitting controller."),
        watch="Which minions the tower leaves for one champion attack, and how many of the twelve the champion is credited with.",
        prediction=("A tower shot removes 45% of a melee minion's HP and 70% of a caster's. After two shots a melee minion has 10% of 430 HP = 43 HP, "
                    "which one attack of 54 kills. After one shot a caster has 82.5 HP, which one attack does not kill, and the second shot kills it. "
                    "So the controller, which never attacks a minion it cannot kill, is credited with most of the six melee minions and almost none "
                    "of the six casters: between 4 and 7 of 12."),
        bots=("last_hitter", None),
        ruleset=NO_WAVES | {"minion.upgrade_first_ms": 3_600_000},
        duration_s=90,
        commands=[place_champion(0, 0, -1864.0, 0.0)] + line(1, -700.0, WAVE + WAVE),
    ),
    hold(1, "last_hitter"),
    hold(1, None),
    hold(3, "last_hitter"),
    hold(3, None),
    trade(with_wave=True),
    trade(with_wave=False),
    Scenario(
        id="tower-dive",
        group="Trading",
        title="Attacking a champion under its tower",
        setup=("No wave spawning. Champion 1 stands 236 units behind its own outer tower, so champion 0 must enter the tower's range to reach it. "
               "A team 0 melee minion stands in the tower's range, so the tower shoots the minion. Champion 0 walks in and attacks champion 1 "
               "from 0:01 until it dies."),
        watch="The tick the tower turns from the minion to champion 0, and how many shots champion 0 survives.",
        prediction=("The tower turns to champion 0 on the tick after its first attack lands, not when the attack begins. Its shots deal 145.6, "
                    "218.4 and 291.2 HP, so champion 0 (583 HP, less what champion 1 does not deal because it stands still) dies to the third "
                    "shot, about 2.4 s after the tower's first shot at it. It lands three or four attacks first."),
        bots=(None, None),
        ruleset=NO_WAVES | {"minion.upgrade_first_ms": 3_600_000, "melee.tower_shot_share": 0, "melee.hp": 1_000_000, "melee.hp_max": 1_000_000},
        duration_s=20,
        commands=[place_champion(0, 0, 1000.0, -321.0), place_champion(0, 1, 2100.0, -321.0), place(0, 0, "melee", 1500.0, -100.0),
                  attack_champion(30, 0)],
    ),
    Scenario(
        id="recall-return",
        group="Recall",
        title="Recall from the lane and walk back",
        setup="No wave spawning. Champion 0 stands at x = -1000, recalls at 0:01, and at 0:10 is ordered to walk back to x = -1000.",
        watch="When the recall completes and when the champion is back.",
        prediction=("The recall completes 8.0 s after the order, at 0:09.0. The walk back covers 8800 units at 330 per second, 26.7 s, so the "
                    "champion is back at x = -1000 at 0:36.7, 35.7 s after it left. Homeguard is not modelled, so the reference game would be faster."),
        bots=(None, None),
        ruleset=NO_WAVES,
        duration_s=45,
        commands=[place_champion(0, 0, -1000.0), recall(30, 0), move(300, 0, -1000.0)],
    ),
]


def by_tick(s: Scenario) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for c in s.commands:
        out.setdefault(c["tick"], []).append(c)
    return out
