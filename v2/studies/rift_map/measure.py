"""Distances, times and capacities of the full map, measured in the engine (docs/v2/full_map.md section 9).

These numbers check the map against the reference game and tell a reader how large it is. None of them
sets a rule.

    "$LANESIM_PY" studies/rift_map/measure.py             # from v2/, about a minute
    "$LANESIM_PY" studies/rift_map/measure.py --check     # compares with the record instead of writing it
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from lanesim import rift
from lanesim.rift import CAMP_NAMES, DRAGON, PIT, RiftCommand, RiftGame, RiftTag, Task
from lanesim.rift.rewards import CHAMPION, TEAM

V2 = Path(__file__).resolve().parents[2]
QUIET = {"game.lane_top": 0, "game.lane_mid": 0, "game.lane_bot": 0, "game.jungle": 0, "game.objectives": 0}
NO_CHAMPIONS = {f"game.champion_{role}": 0 for role in rift.ROLES}


def walk_seconds(setup: rift.RiftSetup, start: tuple[float, float], goal: tuple[float, float]) -> float:
    """Seconds a champion without boots needs, measured by walking."""
    game = RiftGame(setup, 1)
    x, y = setup.nearest_open(*start)
    game.step([RiftCommand(RiftTag.PLACE_CHAMPION, 0, 2, x=x, y=y)])
    game.step([RiftCommand(RiftTag.MOVE, 0, 2, x=goal[0], y=goal[1])])
    goal = setup.nearest_open(*goal)
    while game.tick < 120 * 30:
        me = game.champions()[2]
        if np.hypot(me[CHAMPION["x"]] - goal[0], me[CHAMPION["y"]] - goal[1]) < 1.0:
            break
        game.step(ticks=3)
    return (game.tick - 2) / 30.0


def path_length(path: list[tuple[float, float]]) -> float:
    return float(np.hypot(*np.diff(np.array(path), axis=0).T).sum())


def distances(out: dict) -> None:
    setup = rift.load_setup(V2 / "data", QUIET)
    places = {"fountain": setup.fountains[0], "middle of the top lane": (-4787.0, 5594.0), "middle of the mid lane": (0.0, 0.0), "middle of the bottom lane": (4787.0, -5594.0),
              "dragon": setup.camps[DRAGON], "pit": setup.camps[PIT], "own blue camp": setup.camps[0], "own red camp": setup.camps[4], "their red camp": setup.camps[10], "own outer mid tower": setup.structures(0)[3],
              "own outer bottom tower": setup.structures(0)[6]}
    walks = [("fountain", "middle of the top lane"), ("fountain", "middle of the mid lane"), ("fountain", "middle of the bottom lane"), ("middle of the mid lane", "middle of the bottom lane"),
             ("middle of the mid lane", "middle of the top lane"), ("middle of the mid lane", "dragon"), ("middle of the mid lane", "pit"), ("middle of the bottom lane", "dragon"), ("middle of the top lane", "pit"),
             ("middle of the top lane", "dragon"), ("own red camp", "dragon"), ("own blue camp", "pit"), ("own blue camp", "own red camp"), ("own red camp", "middle of the bottom lane")]
    rows = []
    for a, b in walks:
        units = setup.walking_distance(places[a], places[b])
        rows.append({"from": a, "to": b, "units": round(units), "seconds": round(walk_seconds(setup, places[a], places[b]), 1)})
        print(f"  {a:26s} to {b:26s} {units:7.0f} units {rows[-1]['seconds']:6.1f} s")
    out["walks"] = rows
    out["lanes"] = {name: round(path_length(setup.lane_path(0, lane))) for lane, name in enumerate(("top", "mid", "bottom"))}
    print("  lane paths of the minions:", out["lanes"])


def waves(out: dict) -> None:
    """Lanes without champions: when the first waves meet, and how many minions stand at most in an hour."""
    setup = rift.load_setup(V2 / "data", NO_CHAMPIONS)
    game = RiftGame(setup, 1)
    met: dict[int, float] = {}
    most = np.zeros((2, 3), dtype=int)
    while game.tick < 60 * 60 * 30:
        game.step(ticks=15 if len(met) < 3 else 300)
        m = game.minions()
        for lane in range(3):
            of_lane = m[m[:, 1] == lane]
            if lane not in met and len(of_lane) and len(np.unique(of_lane[:, 0])) == 2:
                a, b = of_lane[of_lane[:, 0] == 0], of_lane[of_lane[:, 0] == 1]
                if np.hypot(a[:, None, 3] - b[None, :, 3], a[:, None, 4] - b[None, :, 4]).min() < 600.0:
                    met[lane] = game.tick / 30.0
            for team in range(2):
                most[team, lane] = max(most[team, lane], int((of_lane[:, 0] == team).sum()))
    teams = game.teams()
    out["waves"] = {"meet_at": {n: met[k] for k, n in enumerate(("top", "mid", "bottom"))}, "most_minions": most.tolist(), "structures_lost_in_an_hour": int(teams[:, TEAM["towers_taken"]].sum()), "failure": str(game.failure)}
    print("  first waves meet at", {n: round(v, 1) for n, v in out["waves"]["meet_at"].items()}, "s. Most minions of a team in a lane in an hour:", int(most.max()), ". Towers lost:", out["waves"]["structures_lost_in_an_hour"])


def kill_time(setup: rift.RiftSetup, camp: int, seats: tuple[int, ...], minute: int, level: int, gold: int) -> dict:
    """How long some champions of a level and with some gold in items need for a camp, and whether they live."""
    game = RiftGame(setup, 1)
    commands = [RiftCommand(RiftTag.SET_CHAMPION_LEVEL, 0, s, amount=level) for s in range(5)] + [RiftCommand(RiftTag.GIVE_GOLD, 0, s, amount=gold * 100) for s in range(5)]
    commands += [RiftCommand(RiftTag.SET_CHAMPION_LEVEL, 1, s, amount=level) for s in range(5)]
    game.step(commands)
    idle = [(Task.REST, 0, 0.0, 0.0)] * 10
    game.play(minute * 1800, idle)
    x, y = setup.camps[camp]
    side = np.array(setup.fountains[0]) - (x, y)
    side = side / np.hypot(*side) * 500
    game.step([RiftCommand(RiftTag.PLACE_CHAMPION, 0, s, x=float(x + side[0]), y=float(y + side[1])) for s in seats])
    jobs = list(idle)
    for s in seats:
        jobs[s] = (Task.CLEAR, camp, 0.0, 0.0)
    start = game.tick
    hp = float(game.camps()[camp, 1])
    while game.camps()[camp, 0] > 0 and game.tick - start < 180 * 30 and (game.champions()[list(seats), CHAMPION["alive"]] > 0).any():
        game.play(8, jobs)
    champions = game.champions()[list(seats)]
    killed = bool(game.camps()[camp, 0] == 0)
    return {"camp": CAMP_NAMES[camp], "champions": len(seats), "minute": minute, "level": level, "gold": gold, "hp": round(hp), "killed": killed, "seconds": round((game.tick - start) / 30.0, 1),
            "died": int((champions[:, CHAMPION["alive"]] == 0).sum()), "hp_left": round(float((champions[:, CHAMPION["hp"]] / champions[:, CHAMPION["max_hp"]]).mean()), 2)}


def objectives(out: dict) -> None:
    setup = rift.load_setup(V2 / "data", {**QUIET, "game.jungle": 1, "game.objectives": 1})
    cases = [(DRAGON, (1,), 6, 6, 1500), (DRAGON, (1, 2), 6, 6, 1500), (DRAGON, (1, 2, 3, 4), 6, 6, 1500), (PIT, (0, 1, 2), 9, 8, 2500), (PIT, (0, 1, 2), 16, 10, 5000), (PIT, (0, 1, 2, 3, 4), 21, 13, 8000), (PIT, (0, 1, 2, 3, 4), 30, 16, 11000)]
    with ThreadPoolExecutor(7) as pool:
        rows = list(pool.map(lambda c: kill_time(setup, *c), cases))
    for r in rows:
        print(f"  {r['camp']:7s} at {r['minute']:2d}:00, {r['hp']:6d} HP, {r['champions']} champions of level {r['level']} with {r['gold']} gold: {'killed in' if r['killed'] else 'not killed,'} {r['seconds']} s, {r['died']} died, {r['hp_left']:.0%} HP left")
    out["objectives"] = rows


def long_game(out: dict) -> None:
    """Two hours in which nobody touches a structure: the largest crowd, and that nothing fails."""
    setup = rift.load_setup(V2 / "data", NO_CHAMPIONS)
    game = RiftGame(setup, 5)
    # Every inhibitor and its towers fall on both sides at once, so that super minions walk in every wave.
    game.step([RiftCommand(RiftTag.REMOVE_STRUCTURE, team, serial=slot) for team in (0, 1) for slot in range(9)])
    most = 0
    while game.winner is None and game.tick < 2 * 60 * 60 * 30:
        for team in (0, 1):
            for slot in (11, 12, 13):
                if game.teams()[team, TEAM["inhibitors_standing"]] == 3:
                    game.step([RiftCommand(RiftTag.REMOVE_STRUCTURE, team, serial=slot)])
        game.step(ticks=300)
        m = game.minions()
        most = max(most, int((m[:, 0] == 0).sum()), int((m[:, 0] == 1).sum()))
    out["long_game"] = {"minutes": game.tick / 1800, "most_minions_of_a_team": most, "failure": str(game.failure), "winner": game.winner}
    print(f"  {game.tick / 1800:.0f} minutes, at most {most} minions of a team, failure {game.failure}, winner {game.winner}")


def main() -> None:
    out: dict = {}
    print("Walks of a champion without boots")
    distances(out)
    print("Lanes without champions")
    waves(out)
    print("Objectives")
    objectives(out)
    print("Two hours with open bases")
    long_game(out)
    target = V2 / "studies" / "rift_map" / "results.json"
    if "--check" in sys.argv:
        same = json.loads(json.dumps(out)) == json.loads(target.read_text(encoding="utf-8"))
        print("every number is the one on record" if same else f"FAILED: the numbers differ from {target.name}")
        sys.exit(0 if same else 1)
    target.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
