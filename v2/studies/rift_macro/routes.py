"""Every order of the first jungle clear, played in the engine (docs/v2/macro_curriculum.md, MC1).

A small allocation problem that can be solved exactly. One jungler, six camps of its own, nobody else
on the map: 720 orders. Each is played once and the running total is kept, so one pass answers the
question for every deadline: what is the best order if the jungler has to be somewhere else at 2:30,
at 3:00 or at 3:30? Simple rules are then judged against the exact best.

    "$LANESIM_PY" studies/rift_macro/routes.py            # from v2/, about twenty seconds
    "$LANESIM_PY" studies/rift_macro/routes.py --check    # compares with the record instead of writing it
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
from pathlib import Path

import numpy as np

from lanesim import rift
from lanesim.rift.rewards import CHAMPION, XP_IN_GOLD

V2 = Path(__file__).resolve().parents[2]
ALONE = {"game.champion_top": 0, "game.champion_mid": 0, "game.champion_carry": 0, "game.champion_support": 0, "game.lane_top": 0, "game.lane_mid": 0, "game.lane_bot": 0}
JUNGLER = 1
OWN = range(6)
END = 240.0
DEADLINES = (105.0, 120.0, 135.0, 150.0, 165.0, 180.0, 195.0, 210.0, 225.0, 240.0)


def play_order(setup: rift.RiftSetup, order: tuple[int, ...]) -> list[dict[str, float]]:
    """Clears the camps in this order and returns the jungler's state after each."""
    game = rift.RiftGame(setup, 1)
    stops = []
    for camp in order:
        jobs = [None] * 10
        jobs[JUNGLER] = (rift.Task.CLEAR, camp, 0.0, 0.0)
        jobs[5 + JUNGLER] = (rift.Task.REST, 0, 0.0, 0.0)
        seen = False
        while game.tick < END * 30:
            game.play(8, jobs)
            alive = game.camps()[camp, 0] > 0
            if seen and not alive:
                break
            seen = seen or alive
        else:
            break
        me = game.champions()[JUNGLER]
        if me[CHAMPION["deaths"]] > 0:
            break
        stops.append({"camp": camp, "seconds": game.tick / 30.0, "gold": float(me[CHAMPION["gold"]]), "xp": float(me[CHAMPION["xp"]]),
                      "hp": float(me[CHAMPION["hp"]] / me[CHAMPION["max_hp"]]), "level": int(me[CHAMPION["level"]])})
    return stops


def worth(stop: dict[str, float]) -> float:
    return stop["gold"] + XP_IN_GOLD * stop["xp"]


def value_by(stops: list[dict[str, float]], deadline: float) -> float:
    """Gold and XP, in gold, from the camps that were finished by the deadline."""
    done = [worth(s) for s in stops if s["seconds"] <= deadline]
    return done[-1] if done else 0.0


def nearest_first(setup: rift.RiftSetup, start: int) -> tuple[int, ...]:
    """The rule that always walks to the nearest camp that is left."""
    order = [start]
    while len(order) < 6:
        here = setup.camps[order[-1]]
        order.append(min((c for c in OWN if c not in order), key=lambda c: setup.walking_distance(here, setup.camps[c])))
    return tuple(order)


def main() -> None:
    setup = rift.load_setup(V2 / "data", ALONE)
    orders = list(permutations(OWN))
    with ThreadPoolExecutor(10) as pool:
        played = dict(zip(orders, pool.map(lambda o: play_order(setup, o), orders), strict=True))
    names = rift.CAMP_NAMES

    def show(order: tuple[int, ...]) -> str:
        return " ".join(names[c].removeprefix("blue_side_") for c in order)

    alone = {names[c].removeprefix("blue_side_"): played[next(o for o in orders if o[0] == c)][0] for c in OWN}
    full = {o: s for o, s in played.items() if len(s) == 6}
    out: dict[str, object] = {"ruleset": setup.hash.hex(), "orders": len(orders), "finished_all_six": len(full), "first_camp": alone}
    fastest = min(full, key=lambda o: full[o][-1]["seconds"])
    slowest = max(full, key=lambda o: full[o][-1]["seconds"])
    times = np.array([s[-1]["seconds"] for s in full.values()])
    out["full_clear"] = {"fastest": show(fastest), "seconds": full[fastest][-1]["seconds"], "median": float(np.median(times)), "slowest": show(slowest), "slowest_seconds": full[slowest][-1]["seconds"]}
    print(f"{len(full)} of {len(orders)} orders finish all six. Fastest {full[fastest][-1]['seconds']:.1f} s ({show(fastest)}), median {np.median(times):.1f} s, slowest {full[slowest][-1]['seconds']:.1f} s ({show(slowest)}).")

    rules = {"blue side first": (0, 1, 2, 3, 4, 5), "red side first": (4, 5, 3, 2, 0, 1)}
    rules |= {f"nearest next, from {names[c].removeprefix('blue_side_')}": nearest_first(setup, c) for c in OWN}
    rules["the fastest full clear"] = fastest
    table = []
    print("deadline  best value  best order (first of the best)                 regret of each rule")
    for deadline in DEADLINES:
        values = {o: value_by(s, deadline) for o, s in played.items()}
        best = max(values.values())
        winners = [o for o in orders if values[o] >= best - 1e-9]
        regret = {name: best - values[o] for name, o in rules.items()}
        done = next(sum(s["seconds"] <= deadline for s in played[o]) for o in winners)
        table.append({"seconds": deadline, "best": best, "camps": done, "orders_that_reach_it": len(winners), "example": show(winners[0][:done]), "regret": regret, "median_regret": best - float(np.median(list(values.values())))})
        print(f"{deadline:6.0f} s {best:9.0f}  {done} camps: {show(winners[0][:done]):45s}", " ".join(f"{r:5.0f}" for r in regret.values()), f"| median order {table[-1]['median_regret']:.0f}")
    out["rules"] = {name: show(o) for name, o in rules.items()}
    out["by_deadline"] = table
    target = V2 / "studies" / "rift_macro" / "results" / "routes.json"
    if "--check" in sys.argv:
        same = json.loads(json.dumps(out)) == json.loads(target.read_text(encoding="utf-8"))
        print("every number is the one on record" if same else f"FAILED: the numbers differ from {target.name}")
        sys.exit(0 if same else 1)
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    for name, order in rules.items():
        print(f"  {name}: {show(order)}")


if __name__ == "__main__":
    main()
