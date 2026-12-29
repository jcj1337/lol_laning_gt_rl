"""A closer look at the finished runs of MC1b and MC2 (docs/v2/mc1_mc2.md sections 6, 7 and 9). It trains nothing.

Written after both runs were judged. So this is description, and none of it belongs to a pass line.

    "$LANESIM_PY" studies/rift_learning/closer.py chance      # what a policy is worth that names jobs by lot, on the final books
    "$LANESIM_PY" studies/rift_learning/closer.py both_books  # MC2's learner against the rule, on the validation book as well
    "$LANESIM_PY" studies/rift_learning/closer.py probes      # MC2's probes once more on new scenes, with intervals and with the rule beside the learner
    "$LANESIM_PY" studies/rift_learning/closer.py probes --network mc2_more    # the same for a later network, on the same scenes
    "$LANESIM_PY" studies/rift_learning/closer.py by_game     # the judgements after more training with intervals by saved game, and pushing first against farming first
    "$LANESIM_PY" studies/rift_learning/closer.py play_on     # do the values of MC2's plans depend on the scripts that play on after the two minutes?
"""

import argparse
import time
from dataclasses import replace

import crossroads
import numpy as np
import objective
from decide import load, value_on, write
from foresight import scenes_of
from learner import REST, SECTION, Chooser, agent, clear, farm, place, push
from mc2 import CHANGES, HELPED, REFERENCE
from scenes import CELLS, KEPT, MEASURES, V2, WINDOW, Problem, base_states, book_of, build_all, draw_book, measure, play_on
from values import interval, interval_by, price_of, read, score

from lanesim import rift
from lanesim.rift import DRAGON, MID, Style
from lanesim.rift.rewards import CHAMPION, TEAM

SCENES, FIRST = 128, 1_500_000
TRAVEL = {"where it stands, the dragon comes in 40 s": {name: HELPED | {"foes": 0, "dragon": 40, "stands": name} for name in ("forward", "before the tower", "behind the tower", "home")}}


def by_lot(problem: Problem) -> Chooser:
    """Every job with the same chance, whatever it sees. This is close to where training starts."""
    rng, jobs = np.random.default_rng([2026_12_29, 90]), np.array(problem.work.jobs)
    return lambda obs, left, look: rng.choice(jobs, len(obs))


def chance(setup: rift.RiftSetup) -> dict:
    out = {}
    for problem, final, reference, learner in ((crossroads.PROBLEM, "again", "script", "paid for the team"), (objective.PROBLEM, "final", REFERENCE, "the dragon at its price")):
        times, book, price = problem.books[final][1], book_of(setup, problem, final), price_of(problem)
        got = np.concatenate([measure(setup, problem, book[c.name][1], by_lot(problem), c.enemy).reshape(-1, times, len(MEASURES)) for c in CELLS])
        kept = np.load(KEPT / f"{final}_{problem.name}.npz")
        points = {n: score(kept[n], price).mean(1) for n in (reference, learner)}
        lot = score(got, price).mean(1)
        out[problem.name] = {"value": round(float(lot.mean()), 1), f"behind '{reference}'": interval(points[reference] - lot), f"behind '{learner}'": interval(points[learner] - lot)}
        print(problem.name, out[problem.name], flush=True)
    return out


def both_books(setup: rift.RiftSetup) -> dict:
    """MC2's learner against the rule on the validation book, on the final one, and on all scenes of both. The rule was chosen on the validation book, which favours it there."""
    problem, price = objective.PROBLEM, price_of(objective.PROBLEM)
    book, times = book_of(setup, problem, "validation"), problem.books["validation"][1]
    learner, rule = (score(value_on(setup, problem, book, choose, times), price).mean(1) for choose in (agent(problem.work, load(problem, "mc2_again")), objective.simple_rules(setup)[REFERENCE]))
    kept = np.load(KEPT / f"final_{problem.name}.npz")
    ahead = {"validation": learner - rule, "final": score(kept["the dragon at its price"], price).mean(1) - score(kept[REFERENCE], price).mean(1)}
    ahead["both"] = np.concatenate([ahead["validation"], ahead["final"]])
    out = {n: {"scenes": len(a), "ahead of the rule": [round(x, 1) for x in interval(a)]} for n, a in ahead.items()}
    print(out)
    return out


def looked_at(setup: rift.RiftSetup, choose: Chooser, scenes: list, bases: list[bytes]) -> dict[str, np.ndarray]:
    """For each scene the shares of the first 60 s, the second at which the dragon is first named, and what happened there: 120 stands for never.

    `at once` is whether its very first choice is the dragon. Nothing has happened by then, so only what it sees can change that.
    `known` is the largest number of enemies within 3,500 units of the dragon that the team saw in the last 15 s, over the first 30 s.
    """
    way, known, pit = [], [], np.array(setup.camps[DRAGON])

    def watched(obs: np.ndarray, left: np.ndarray, look: int) -> np.ndarray:
        if look == 0:
            way.append(np.hypot(*(place(obs) - pit).T))
        if look < 6:
            enemy = obs[:, SECTION["champions"] : SECTION["champions"] + 130].reshape(-1, 10, 13)[:, 5:]
            there = np.hypot(*(place(obs)[:, None] + enemy[:, :, 5:7] * 7000.0 - pit).transpose(2, 0, 1)) < 3500.0
            known.append(((enemy[:, :, 4] > 0) & (enemy[:, :, 7] < 0.25) & there).sum(1))
        return choose(obs, left, look)

    played = play_on(setup, objective.PROBLEM, build_all(setup, objective.PROBLEM, scenes, bases), watched, Style.REACTIVE, 0.0)
    names, dragon = played.jobs[:12], played.jobs == clear(DRAGON)
    taken = (dragons := played.teams[..., TEAM["dragons"]].sum(-1)) > dragons[0]
    seat = played.champions[:, :, objective.MIDDLE]
    return {"dragon": (names == clear(DRAGON)).mean(0), "home": (names == REST).mean(0), "the middle": np.isin(names, (farm(MID), push(MID))).mean(0), "push": (names == push(MID)).mean(0),
            "leaves at": np.where(dragon.any(0), dragon.argmax(0) * 5.0, WINDOW), "at once": dragon[0].astype(float), "units away": way[0], "known": np.max(known, axis=0),
            "dragon dead at": np.where(taken.any(0), taken.argmax(0) * 5.0, WINDOW), "dies": (seat[-1, :, CHAMPION["deaths"]] - seat[0, :, CHAMPION["deaths"]]).astype(float)}


def probes(setup: rift.RiftSetup, network: str = "mc2_again") -> dict:
    problem = objective.PROBLEM
    bases = base_states(setup, FIRST, 32, problem.minutes)
    scenes = draw_book(problem, False, SCENES // 2, FIRST, len(bases)) + draw_book(problem, True, SCENES // 2, FIRST, len(bases))
    out: dict = {}
    for who, choose in (("learner", agent(problem.work, load(problem, network))), ("rule", objective.simple_rules(setup)[REFERENCE])):
        out[who] = {}
        for what, values in (CHANGES | TRAVEL).items():
            seen = {name: looked_at(setup, choose, [replace(s, **change) for s in scenes], bases) for name, change in values.items()}
            base = next(iter(seen.values()))
            out[who][what] = {name: {k: round(float(v.mean()), 3) for k, v in row.items()} | {f"{k}, change": [round(x, 3) for x in interval(row[k] - base[k])] for k in ("dragon", "home", "push", "at once", "leaves at", "dragon dead at", "dies", "known")} for name, row in seen.items()}
            print(f"\n{who}: {what}")
            for name, row in out[who][what].items():
                d, h, o, t = (row[f"{k}, change"] for k in ("dragon", "home", "at once", "leaves at"))
                print(f"  {name:24s} dragon {row['dragon']:4.0%} ({d[0] * 100:+3.0f} ±{d[1] * 100:2.0f})  home {row['home']:4.0%} ({h[0] * 100:+3.0f} ±{h[1] * 100:2.0f})  the middle {row['the middle']:4.0%}, pushing {row['push']:4.0%}  at once {row['at once']:4.0%} ({o[0] * 100:+3.0f} ±{o[1] * 100:2.0f})  leaves at {row['leaves at']:4.0f} s ({t[0]:+4.0f} ±{t[1]:2.0f})  {row['units away']:5.0f} units away, the dragon dead at {row['dragon dead at']:3.0f} s, dies {row['dies']:.2f}, knows {row['known']:.1f} enemies there", flush=True)
    return {"scenes": SCENES} | out


def by_game(setup: rift.RiftSetup) -> dict:
    """288 scenes begin from 48 saved games, so they are not independent. Beside each interval by scene stands the one by saved game."""
    out: dict = {}
    pairs = {"crossroads": (("after more training", "script"), ("after more training", "paid for the team"), ("paid for the team", "best pay per second")),
             "objective": (("after more training", REFERENCE), ("after more training", "the dragon at its price"), ("after more training", "script"), ("push 45 s, dragon", "farm 45 s, dragon"), ("push 20 s, dragon", "farm 20 s, dragon"))}
    for problem in (crossroads.PROBLEM, objective.PROBLEM):
        game = np.array([s.base for s in scenes_of(problem, "more", problem.books["more"][0])])
        kept, price = np.load(KEPT / f"more_{problem.name}.npz"), price_of(problem)
        points = {n: score(kept[n], price).mean(1) for pair in pairs[problem.name] for n in pair}
        out[problem.name] = {f"{a} ahead of {b}": {"by scene": [round(x, 1) for x in interval(points[a] - points[b])], "by saved game": [round(x, 1) for x in interval_by(points[a] - points[b], game)]} for a, b in pairs[problem.name]}
        for name, row in out[problem.name].items():
            print(f"{name:70s}{row}")
    return out


LATER = {"quiet": (Style.QUIET, Style.QUIET), "aggressive": (Style.AGGRESSIVE, Style.AGGRESSIVE)}
PLANS = ("script", "farm", "farm 45 s, dragon", "push 45 s, dragon", "dragon at once")


def who_plays_on(setup: rift.RiftSetup) -> dict:
    """The first two minutes are the same in every column. Only the style of the nine scripts, and of the seat, in the three minutes afterwards differs."""
    problem, price = objective.PROBLEM, price_of(objective.PROBLEM)
    book, times, recorded = book_of(setup, problem, "validation"), problem.books["validation"][1], read(setup, problem, "validation")
    points = {"as recorded": {n: score(recorded[n], price) for n in PLANS}}
    for later, styles in LATER.items():
        points[later] = {}
        for plan in PLANS:
            parts = [measure(setup, problem, book[c.name][1], problem.plans(setup, book[c.name][0])[plan](), c.enemy, styles) for c in CELLS]
            points[later][plan] = score(np.concatenate(parts).reshape(-1, times, len(MEASURES)), price)
    out: dict = {"scenes": len(points["quiet"]["farm"])}
    for later, values in points.items():
        ahead = {n: values[n] - values["farm"] for n in PLANS if n != "farm"}
        now = {n: points["as recorded"][n] - points["as recorded"]["farm"] for n in ahead}
        out[later] = {"farm": round(float(values["farm"].mean()), 1)} | {n: {"ahead of farm": [round(x, 1) for x in interval(a.mean(1))], "more than as recorded": [round(x, 1) for x in interval((a - now[n]).mean(1))],
                      "agrees with as recorded": round(float(np.corrcoef(a.ravel(), now[n].ravel())[0, 1]), 2), "agrees with its other displacement": round(float(np.corrcoef(a[:, 0], a[:, 1])[0, 1]), 2)} for n, a in ahead.items()}
        print(f"\n{later}: farm {out[later]['farm']:+.0f}")
        for n in ahead:
            print(f"  {n:20s} {out[later][n]}", flush=True)
    return out


def main() -> None:
    parts = {"chance": chance, "both_books": both_books, "probes": probes, "by_game": by_game, "play_on": who_plays_on}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=tuple(parts))
    parser.add_argument("--network", default="mc2_again")
    args = parser.parse_args()
    setup, began = rift.load_setup(V2 / "data"), time.perf_counter()
    later = args.part == "probes" and args.network != "mc2_again"
    write(f"closer_{args.part}" + (f"_{args.network}" if later else ""), {"ruleset": setup.hash.hex()} | (probes(setup, args.network) if later else parts[args.part](setup)))
    print(f"{time.perf_counter() - began:.0f} s")


if __name__ == "__main__":
    main()
