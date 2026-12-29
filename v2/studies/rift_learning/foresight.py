"""Can the simulator name a better plan from what the player could know? (docs/v2/mc1_mc2_more.md section 6). It trains nothing.

For each scene the planner gets what the seat's team sees at the first moment. It draws hidden states that fit (belief.py), plays every
candidate in all of them, and names the candidate with the best mean. Then the scene's true game is looked at, once, in
displacements that the planner never had.

  Candidates   the 12 or 14 fixed plans, the simple rules and the network. Rules and network go on looking while they play, the plans do not
  planner      names the best candidate from 16 drawn states. Its mean for a candidate is pulled towards what the candidate is
               worth in general, by how much of the spread is luck (`Prior`). The prior comes from the validation book
  hindsight    the same planner with the true hidden state and the true style of the enemy, in 8 displacements of its own. It does not
               know the luck, so it is the most that anybody could plan for. It is stronger than "the best plan of each scene, tested" of the
               earlier report, which had one to three displacements to choose from
  fixed        always the plan that was best on the validation book

No scene that the network trained on is used, and the choices of this file were made on the validation book (`--try`).

    "$LANESIM_PY" studies/rift_learning/foresight.py objective --try          # a few scenes of the validation book: does the belief fit, how long does it take?
    "$LANESIM_PY" studies/rift_learning/foresight.py objective --play         # the fresh scenes, some minutes for each plan. It can be stopped and goes on
    "$LANESIM_PY" studies/rift_learning/foresight.py objective --read         # the results, seconds
"""

import argparse
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import crossroads
import numpy as np
import objective
from belief import Particles, library, particles, views, who_goes
from decide import load, value_on, write
from learner import Chooser, agent
from scenes import CELLS, DRAGONS, KEPT, MEASURES, V2, Built, Problem, base_states, book_of, build_all, draw_book, measure, shaken
from values import PROBLEMS, interval, price_of, read, score, tested_best

from lanesim import rift
from lanesim.rift import Style

DRAWN, AGAIN = 16, 8
"""Drawn states for each scene, and displacements of the true one for the planner in hindsight."""
EACH = {"crossroads": 32, "objective": 48}
"""Scenes of each cell, from the first of the book on."""
VIEWED, HINDSIGHT = 90, 100
"""The displacement that the planner looks at, and the first that the planner in hindsight plays. The true values are those of 0 and 1."""
BOOK = "more"
NETWORK = {"crossroads": "mc1b_more", "objective": "mc2_more"}


@dataclass(frozen=True)
class Study:
    problem: Problem
    scenes: list[Any]
    enemy: list[Style]
    drawn: Particles
    true: Built
    """`AGAIN` displacements of each scene, one scene after the other."""


def prepare(setup: rift.RiftSetup, problem: Problem, book: str, each: int, drawn: int, again: int) -> Study:
    count, _, first = problem.books[book]
    bases = base_states(setup, first, 48, problem.minutes)
    scenes, enemy = [], []
    for n, cell in enumerate(CELLS):
        scenes += draw_book(problem, cell.held, count, first + 10_000 * n, len(bases))[:each]
        enemy += [cell.enemy] * each
    view = views(setup, problem, build_all(setup, problem, [replace(s, shake=VIEWED) for s in scenes], bases).states)
    goes = who_goes(setup) if problem.name == "objective" else None
    true = [replace(s, shake=HINDSIGHT + s.shake) for s in shaken(scenes, again)]
    return Study(problem, scenes, enemy, particles(setup, problem, scenes, view, bases, drawn, library(setup), goes), build_all(setup, problem, true, bases))


def candidates(setup: rift.RiftSetup, problem: Problem, scenes: Sequence[Any], network: str) -> dict[str, Chooser]:
    rules = objective.simple_rules(setup) if problem.name == "objective" else crossroads.simple_rules(setup)
    return {n: make() for n, make in problem.plans(setup, scenes).items()} | rules | {"network": agent(problem.work, load(problem, network))}


def play_all(setup: rift.RiftSetup, study: Study, network: str, target: str | None) -> dict[str, np.ndarray]:
    """For each candidate its values in the drawn states and in the true one, shape (scenes, states, measures). Every candidate is written down as soon as it is played."""
    file = KEPT / f"{target}.npz"
    done = dict(np.load(file)) if target and file.exists() else {}
    count = len(study.scenes)
    again = len(study.true) // count
    worlds = {"drawn": (study.drawn.built, study.drawn.scenes, study.drawn.enemy), "true": (study.true, [s for s in study.scenes for _ in range(again)], [e for e in study.enemy for _ in range(again)])}
    names = list(candidates(setup, study.problem, study.scenes, network))
    for name in names:
        for world, (built, scenes, enemy) in worlds.items():
            key = f"{world}/{name}"
            if key in done:
                continue
            began = time.perf_counter()
            choose = candidates(setup, study.problem, scenes, network)[name]
            done[key] = measure(setup, study.problem, built, choose, enemy).reshape(count, -1, len(MEASURES)).astype(np.float32)
            if target:
                np.savez_compressed(file, **done)
            print(f"{key}: {len(built)} games, {time.perf_counter() - began:.0f} s", flush=True)
    return done


@dataclass(frozen=True)
class Prior:
    """What a candidate is worth in general, how much that differs from scene to scene, and how large the luck of one game is. All as leads over the fixed plan."""

    mean: np.ndarray
    scene: np.ndarray
    luck: np.ndarray

    def pull(self, seen: np.ndarray) -> np.ndarray:
        """The best guess of each candidate's lead in each scene, from its games there, shape (candidates, scenes, games)."""
        games = seen.shape[2]
        trust = self.scene / (self.scene + self.luck / games)
        return self.mean[:, None] + trust[:, None] * (seen.mean(2) - self.mean[:, None])


def prior_of(points: np.ndarray, fixed: int) -> Prior:
    """From the values of a book, shape (candidates, scenes, displacements)."""
    lead = points - points[fixed]
    luck = lead.var(2, ddof=1).mean(1)
    scene = np.maximum(lead.mean(2).var(1, ddof=1) - luck / lead.shape[2], 1.0)
    return Prior(lead.mean((1, 2)), scene, np.maximum(luck, 1.0))


def choose_by(prior: Prior, seen: np.ndarray, fixed: int) -> np.ndarray:
    """The candidate for each scene, from its values there, shape (candidates, scenes, games)."""
    return prior.pull(seen - seen[fixed]).argmax(0)


def gains(points: np.ndarray, chosen: np.ndarray, fixed: int) -> np.ndarray:
    """What each scene's choice gains over the fixed plan in the true game, from `points` of shape (candidates, scenes)."""
    scenes = np.arange(points.shape[1])
    return points[chosen, scenes] - points[fixed]


def by_games(prior: Prior, seen: np.ndarray, truth: np.ndarray, fixed: int, counts: Sequence[int], times: int = 200) -> dict[int, np.ndarray]:
    """The gain of each scene when the planner has only so many games, as a mean over random choices of them."""
    rng, out = np.random.default_rng(3), {}
    for count in counts:
        whole = count >= seen.shape[2]
        rounds = [gains(truth, choose_by(prior, seen if whole else seen[:, :, rng.choice(seen.shape[2], count, replace=False)], fixed), fixed) for _ in range(1 if whole else times)]
        out[count] = np.mean(rounds, axis=0)
    return out


def share_of(part: np.ndarray, whole: np.ndarray) -> list[float]:
    """The ratio of two means over the same scenes, and its 95% interval from drawing the scenes again."""
    picks = np.random.default_rng(4).integers(len(part), size=(4000, len(part)))
    ratios = part[picks].mean(1) / whole[picks].mean(1)
    return [round(float(x), 2) for x in (part.mean() / whole.mean(), *np.quantile(ratios, [0.025, 0.975]))]


def on_validation(setup: rift.RiftSetup, problem: Problem, network: str) -> dict[str, np.ndarray]:
    """Every candidate on the validation book, for the prior and the choice of the fixed plan. The plans are on record."""
    file = KEPT / f"foresight_{problem.name}_validation.npz"
    if file.exists() and str(np.load(file)["network"]) == network:
        return {n: v for n, v in np.load(file).items() if n != "network"}
    book, plans = book_of(setup, problem, "validation"), read(setup, problem, "validation")
    others = {n: value_on(setup, problem, book, c, problem.books["validation"][1]) for n, c in candidates(setup, problem, book[CELLS[0].name][0], network).items() if n not in plans}
    np.savez_compressed(file, network=network, **plans, **others)
    return plans | others


PRICES = {"none": 0.0, "mountain": 480.0, "ours": 1298.0, "hextech": 1875.0, "wins say": 2553.0}
COUNTS = (1, 2, 4, 8, 16)


def results(setup: rift.RiftSetup, problem: Problem, network: str) -> dict:
    """All that is read from the played games. The true values are those of the judged book, whose displacements no planner had."""
    played, judged, validation = dict(np.load(KEPT / f"foresight_{problem.name}.npz")), np.load(KEPT / f"{BOOK}_{problem.name}.npz"), on_validation(setup, problem, network)
    names, each, whole = list(validation), EACH[problem.name], problem.books[BOOK][0]
    rows = np.concatenate([np.arange(each) + n * whole for n in range(len(CELLS))])
    plans = [n for n, name in enumerate(names) if name in read(setup, problem, "validation")]
    raw = {"validation": np.stack([validation[n] for n in names]), "drawn": np.stack([played[f"drawn/{n}"] for n in names]), "hindsight": np.stack([played[f"true/{n}"] for n in names]),
           "true": np.stack([judged["after more training" if n == "network" else n][rows] for n in names])}

    def at(price: float) -> dict[str, np.ndarray]:
        return {k: score(v, price) for k, v in raw.items()}

    def planners(points: dict[str, np.ndarray], allowed: list[int]) -> tuple[int, dict[str, np.ndarray], Prior, dict[str, np.ndarray]]:
        """The fixed plan and the gain of each way to choose, over the scenes."""
        part = {k: v[allowed] for k, v in points.items()}
        fixed = int(part["validation"].mean((1, 2))[: len(plans)].argmax())
        prior, truth = prior_of(part["validation"], fixed), part["true"].mean(2)
        return fixed, {"planner": gains(truth, choose_by(prior, part["drawn"], fixed), fixed), "hindsight": gains(truth, choose_by(prior, part["hindsight"], fixed), fixed),
                       "planner, plain mean": gains(truth, part["drawn"].mean(2).argmax(0), fixed), "hindsight, plain mean": gains(truth, part["hindsight"].mean(2).argmax(0), fixed),
                       "best of each scene, tested": tested_best(part["true"]) - truth[fixed]}, prior, part

    price, everything, out = price_of(problem), list(range(len(names))), {"scenes": len(rows), "drawn": raw["drawn"].shape[2], "hindsight": raw["hindsight"].shape[2]}
    points = at(price)
    for label, allowed in (("plans", plans), ("all", everything)):
        fixed, gain, prior, part = planners(points, allowed)
        truth = part["true"].mean(2)
        chosen = choose_by(prior, part["drawn"], fixed)
        expected = prior.pull(part["drawn"] - part["drawn"][fixed]).max(0)
        halves = []
        for first in (slice(0, None, 2), slice(1, None, 2)):
            other = slice(1, None, 2) if first.start == 0 else slice(0, None, 2)
            pick = choose_by(prior, part["drawn"][:, :, first], fixed)
            halves.append(gains(part["drawn"][:, :, other].mean(2), pick, fixed))
        table = {n: rounded(truth[k] - truth[fixed]) for k, n in enumerate(names[a] for a in allowed)}
        order = expected.argsort()[::-1]
        third = len(order) // 3
        out[label] = {
            "fixed": names[allowed[fixed]], "gain": {k: rounded(v) for k, v in gain.items()}, "share of hindsight": share_of(gain["planner"], gain["hindsight"]), "planner against hindsight": rounded(gain["planner"] - gain["hindsight"]),
            "by games": {w: {str(c): rounded(g) for c, g in by_games(prior, part[w], truth, fixed, [c for c in COUNTS if c <= part[w].shape[2]]).items()} for w in ("drawn", "hindsight")},
            "what the planner expected": round(float(expected.mean()), 1), "gain in drawn states that it did not choose by": rounded(np.mean(halves, axis=0)),
            "by its own expectation": {k: {"expected": round(float(expected[part_].mean()), 1), "came": rounded(gain["planner"][part_])} for k, part_ in (("highest third", order[:third]), ("middle third", order[third:-third]), ("lowest third", order[-third:]))},
            "keeps the fixed plan": round(float((chosen == fixed).mean()), 3), "agrees with hindsight": round(float((chosen == choose_by(prior, part["hindsight"], fixed)).mean()), 3),
            "chosen": {names[allowed[k]]: int((chosen == k).sum()) for k in np.unique(chosen)}, "always": table, "planner against always": {n: rounded(gain["planner"] - (truth[k] - truth[fixed])) for k, n in enumerate(names[a] for a in allowed)},
            "by cell": [rounded(gain["planner"][n * each : (n + 1) * each]) for n in range(len(CELLS))]}
    if price > 0:
        _, _, prior, part = planners(points, plans)
        fixed = names[plans[int(part["validation"].mean((1, 2)).argmax())]]
        ours = choose_by(prior, part["drawn"], names.index(fixed))
        rows_ = {}
        for name, other in PRICES.items():
            there = at(other)
            best, gain, prior_there, part_there = planners(there, plans)
            truth = part_there["true"].mean(2)
            rows_[name] = {"price": other, "fixed": names[plans[best]], "planner": rounded(gain["planner"]), "hindsight": rounded(gain["hindsight"]), "same choice as at our price": round(float((choose_by(prior_there, part_there["drawn"], best) == ours).mean()), 3),
                           "our choices, valued at this price": rounded(gains(truth, ours, best)), "dragons ahead": round(float(raw["true"][[plans[c] for c in choose_by(prior_there, part_there["drawn"], best)], np.arange(len(rows)), :, DRAGONS].mean()), 3)}
        out["prices"] = rows_
    return out


def show(out: dict) -> None:
    for label in ("plans", "all"):
        part = out[label]
        print(f"\n{label}, {out['scenes']} scenes, against always '{part['fixed']}'")
        for key in ("gain", "share of hindsight", "planner against hindsight", "by games", "what the planner expected", "gain in drawn states that it did not choose by", "by its own expectation", "keeps the fixed plan", "agrees with hindsight", "chosen", "by cell"):
            print(f"  {key}: {part[key]}")
        for name, lead in sorted(part["always"].items(), key=lambda row: -row[1][0]):
            print(f"  always {name:32s}{lead[0]:+7.0f} ±{lead[1]:4.0f}   the planner is ahead of it by {part['planner against always'][name][0]:+6.0f} ±{part['planner against always'][name][1]:4.0f}")
    for name, row in out.get("prices", {}).items():
        print(f"  a dragon at {name}: {row}")


def rounded(x: np.ndarray) -> list[float]:
    return [round(v, 1) for v in interval(x)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("problem", choices=tuple(PROBLEMS))
    parser.add_argument("--try", dest="trial", action="store_true")
    parser.add_argument("--play", action="store_true")
    parser.add_argument("--read", action="store_true")
    args = parser.parse_args()
    setup, problem = rift.load_setup(V2 / "data"), PROBLEMS[args.problem]
    if args.trial:
        began = time.perf_counter()
        study = prepare(setup, problem, "validation", 24, DRAWN, 1)
        fits = study.drawn.fits.reshape(len(study.scenes), DRAWN)
        print(f"{len(study.scenes)} scenes, {fits.mean():.1%} of the drawn states look like the true one, all of them in {(fits.all(1)).mean():.0%} of the scenes, {time.perf_counter() - began:.0f} s")
        if problem.name == "objective":
            told(study)
    elif args.play:
        on_validation(setup, problem, NETWORK[problem.name])
        play_all(setup, prepare(setup, problem, BOOK, EACH[problem.name], DRAWN, AGAIN), NETWORK[problem.name], f"foresight_{problem.name}")
    else:
        out = results(setup, problem, NETWORK[problem.name])
        show(out)
        write(f"foresight_{problem.name}", {"ruleset": setup.hash.hex(), "network": NETWORK[problem.name], **out})


def told(study: Study) -> None:
    """How well the draws foresee what the team could not see: how many enemies go, against always saying what is usual."""
    true = np.array([s.foes for s in study.scenes])
    drawn = np.array([s.foes for s in study.drawn.scenes]).reshape(len(true), -1)
    kinds = np.array([0, 1, 2, 4])
    usual = np.array([0.3, 0.25, 0.25, 0.2])
    chance = ((drawn[:, :, None] == kinds).sum(1) + 4 * usual) / (drawn.shape[1] + 4)
    right = chance[np.arange(len(true)), np.searchsorted(kinds, true)]
    print(f"the chance that the draws give to the true number of enemies: {right.mean():.2f} on average, {usual[np.searchsorted(kinds, true)].mean():.2f} without looking. "
          f"Log score {np.log(right).mean():.2f} against {np.log(usual[np.searchsorted(kinds, true)]).mean():.2f}. Mean number drawn when none goes {drawn[true == 0].mean():.2f}, when four go {drawn[true == 4].mean():.2f}")


if __name__ == "__main__":
    main()
