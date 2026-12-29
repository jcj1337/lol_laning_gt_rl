"""Can the simulator name a better plan from what the player could know? (docs/v2/mc1_mc2_more.md section 6). It trains nothing.

For each scene the planner gets what the seat's team sees at the first moment. It draws hidden states that fit (belief.py), plays every
candidate in all of them, and names the candidate with the best mean. Then the scene's true game is looked at, once, in
displacements that the planner never had.

  Candidates   the 12 or 14 fixed plans, the simple rules and the network. Rules and network go on looking while they play, the plans do not
  planner      names the best candidate from 16 drawn states. Its mean for a candidate is pulled towards what the candidate is
               worth in general, by how much of the spread is luck (`Prior`). The prior comes from the validation book
  no fog       the same planner with the true hidden state and the true style of the enemy, in 8 displacements of its own, with other dice.
               It sees everything and does not know what anybody will feel like doing next
  hindsight    the same with the true dice as well. "The best plan of each scene, tested" of the earlier report knew them too, and had one to
               three displacements to choose from
  fixed        always the plan that was best on the validation book

The dice are the engine's seed: whether the scripts go for an objective, how bold they are, ties. All candidates are played with the same ones.
A review found that the first version of this file drew no new dice, before anything was played for the record.

No scene that the network trained on is used, and the choices of this file were made on the validation book (`--try`).

Written on 2026-12-29, before a game was played on the fresh book:

  Measure    what the planner gains over the fixed plan in the true game, choosing among the fixed plans alone, over 96 scenes of MC1b and
             144 of MC2, two displacements each. It counts as viable for a problem if the 95% interval leaves out zero.
  Beside it  the same against the script, each rule and the network. The share of what the two planners without fog gain. What 1, 2, 4, 8 and 16
             drawn states are worth. In MC2 all of it at five prices of a dragon. These are description.
  Expected   MC1b: hindsight 330, no fog 290, the planner 200, so it is viable at 85%. Little of the best plan depends on hidden enemies there.
             MC2: hindsight 430, no fog 300, the planner 150, viable at 55%. Who goes for the dragon is hidden, and a scene is noisier.
             What the planner expects to gain is more than what comes, because its belief is too simple and it picks the highest of 12 to 14 values.
             At a price of nothing for the dragon it farms, as in the values of the plans.

Added after MC1b was read and before MC2 was, as description: `spread`, which says what the lead of a plan depends on, and each choice
valued in the 8 games without fog, whose dice nobody had. That is more exact than the true game, which is one throw of the dice.
Added after both were read: `with_more_draws`, an estimate of what more computing would bring, and `made_up`, which says how good it is.
After a review of the report: both planners with 8 games, and intervals by saved game, because the scenes come from 48 of them.
Changed after the registration and before any planner's gain was read (commit c6e3df7): how much the two planners without fog trust their
games. The planner itself did not change.

    "$LANESIM_PY" studies/rift_learning/foresight.py objective --try          # a few scenes of the validation book: does the belief fit, how long does it take?
    "$LANESIM_PY" studies/rift_learning/foresight.py objective --play         # the fresh scenes, some minutes for each plan. It can be stopped and goes on
    "$LANESIM_PY" studies/rift_learning/foresight.py objective --read         # the results, seconds
"""

import argparse
import json
import time
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import crossroads
import numpy as np
import objective
from belief import Particles, dice_at, library, particles, views, who_goes, with_new_dice
from decide import load, value_on, write
from learner import Chooser, agent
from scenes import CELLS, DRAGONS, KEPT, MEASURES, RESULTS, V2, Built, Problem, base_states, book_of, build_all, draw_book, measure, shaken
from values import PROBLEMS, interval, interval_by, price_of, read, score, tested_best

from lanesim import rift
from lanesim.rift import Style

DRAWN, AGAIN = 16, 8
"""Drawn states for each scene, and displacements of the true one for each of the two planners that see through the fog."""
EACH = {"crossroads": 32, "objective": 48}
"""Scenes of each cell, from the first of the book on."""
VIEWED, HINDSIGHT = 90, 100
"""The displacement that the planner looks at, and the first that the planners without fog play. The true values are those of 0 and 1."""
BOOK, GAMES = "more", 48


@dataclass(frozen=True)
class Study:
    problem: Problem
    scenes: list[Any]
    enemy: list[Style]
    drawn: Particles
    true: Built
    """`AGAIN` displacements of each scene, one scene after the other."""
    other_dice: Built
    """The same with new dice."""


def scenes_of(problem: Problem, book: str, each: int) -> list[Any]:
    """The first scenes of each cell of a book. They begin from 48 saved games."""
    count, _, first = problem.books[book]
    return [s for n, cell in enumerate(CELLS) for s in draw_book(problem, cell.held, count, first + 10_000 * n, GAMES)[:each]]


def prepare(setup: rift.RiftSetup, problem: Problem, book: str, each: int, drawn: int, again: int) -> Study:
    bases = base_states(setup, problem.books[book][2], GAMES, problem.minutes)
    scenes, enemy = scenes_of(problem, book, each), [cell.enemy for cell in CELLS for _ in range(each)]
    view = views(setup, problem, build_all(setup, problem, [replace(s, shake=VIEWED) for s in scenes], bases).states)
    goes = who_goes(setup) if problem.name == "objective" else None
    true = [replace(s, shake=HINDSIGHT + s.shake) for s in shaken(scenes, again)]
    built, at, rng = build_all(setup, problem, true, bases), dice_at(setup), np.random.default_rng([2026_12_29, 97])
    return Study(problem, scenes, enemy, particles(setup, problem, scenes, view, bases, drawn, library(setup), goes), built, Built([with_new_dice(s, at, rng) for s in built.states], built.sent))


def network_of(problem: Problem) -> str:
    """The network that the judge of MC1b or MC2 read on this book."""
    return json.loads((RESULTS / f"{'mc1b' if problem.name == 'crossroads' else 'mc2'}_more_judged.json").read_text(encoding="utf-8"))["network"]


def candidates(setup: rift.RiftSetup, problem: Problem, scenes: Sequence[Any], network: str) -> dict[str, Chooser]:
    rules = objective.simple_rules(setup) if problem.name == "objective" else crossroads.simple_rules(setup)
    return {n: make() for n, make in problem.plans(setup, scenes).items()} | rules | {"network": agent(problem.work, load(problem, network))}


def play_all(setup: rift.RiftSetup, study: Study, network: str) -> None:
    """For each candidate its values in the drawn states, shape (scenes, states, measures), and for each plan those in the true one. Every candidate is written down as soon as it is played."""
    file = KEPT / f"foresight_{study.problem.name}.npz"
    made_by = f"{setup.hash.hex()} {network} {len(study.scenes)} {zlib.crc32(b''.join(study.drawn.built.states))} {zlib.crc32(b''.join(study.other_dice.states))}"
    done = dict(np.load(file)) if file.exists() else {}
    if done and str(done["made_by"]) != made_by:
        raise SystemExit(f"{file.name} was played from other states or with another network. Move it away first")
    done |= {"made_by": np.array(made_by), "fits": study.drawn.fits.reshape(len(study.scenes), -1), "marks": study.drawn.marks}
    count = len(study.scenes)
    again = len(study.true) // count
    there = [s for s in study.scenes for _ in range(again)], [e for e in study.enemy for _ in range(again)]
    worlds = {"drawn": (study.drawn.built, study.drawn.scenes, study.drawn.enemy), "no fog": (study.other_dice, *there), "hindsight": (study.true, *there)}
    plans = study.problem.plans(setup, study.scenes)
    for name in candidates(setup, study.problem, study.scenes, network):
        for world, (built, scenes, enemy) in worlds.items():
            key = f"{world}/{name}"
            if key in done or (world != "drawn" and name not in plans):
                continue
            began = time.perf_counter()
            choose = candidates(setup, study.problem, scenes, network)[name]
            done[key] = measure(setup, study.problem, built, choose, enemy).reshape(count, -1, len(MEASURES)).astype(np.float32)
            np.savez_compressed(file, **done)
            print(f"{key}: {len(built)} games, {time.perf_counter() - began:.0f} s", flush=True)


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


def prior_of_games(prior: Prior, points: np.ndarray, fixed: int) -> Prior:
    """The same mean, with the spreads of the planner's own games. Drawn states differ by what is hidden and by their dice, so their luck is larger than that of displacements. No true value goes in."""
    lead = points - points[fixed]
    luck = np.maximum(lead.var(2, ddof=1).mean(1), 1.0)
    return Prior(prior.mean, np.maximum(lead.mean(2).var(1, ddof=1) - luck / lead.shape[2], 1.0), luck)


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
    if file.exists() and str(np.load(file)["made_by"]) == network:
        return {n: v for n, v in np.load(file).items() if n != "made_by"}
    book, plans = book_of(setup, problem, "validation"), read(setup, problem, "validation")
    others = {n: value_on(setup, problem, book, c, problem.books["validation"][1]) for n, c in candidates(setup, problem, book[CELLS[0].name][0], network).items() if n not in plans}
    np.savez_compressed(file, made_by=np.array(network), **plans, **others)
    return plans | others


def spread(points: np.ndarray, fixed: int) -> dict[str, float]:
    """What the leads of the plans over the fixed one depend on, as standard deviations in gold: on the scene, and on what differs between its games. Shape (candidates, scenes, games)."""
    lead = np.delete(points - points[fixed], fixed, 0)
    within = float(lead.var(2, ddof=1).mean())
    scene = max(float(lead.mean(2).var(1, ddof=1).mean()) - within / lead.shape[2], 0.0)
    return {"between scenes": round(scene**0.5), "within a scene": round(within**0.5)}


def root(covariance: np.ndarray) -> np.ndarray:
    """A matrix that turns independent normal numbers into ones with this covariance. An estimate can have directions below zero, and they count as none."""
    size, axes = np.linalg.eigh(covariance)
    return axes * np.sqrt(np.maximum(size, 0.0))


def spreads(lead: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How the leads of all candidates vary together between scenes, and between the games of one scene. Shape of `lead` is (candidates, scenes, games)."""
    apart = lead - lead.mean(2, keepdims=True)
    luck = np.einsum("asg,bsg->ab", apart, apart) / (lead.shape[1] * (lead.shape[2] - 1))
    return np.cov(lead.mean(2)) - luck / lead.shape[2], luck


def with_more_draws(prior: Prior, points: np.ndarray, fixed: int, counts: Sequence[float], scenes: int = 40_000) -> dict[str, float]:
    """What the planner would gain with other numbers of games, if its belief were true and all leads were normal. An estimate from the spreads, no result.

    The spreads come from the planner's own games, shape (candidates, scenes, games). The gain is counted in the mean over the belief, not in one true game."""
    lead, rng = points - points[fixed], np.random.default_rng(5)
    between, luck = spreads(lead)
    worth = lead.mean((1, 2)) + rng.standard_normal((scenes, len(lead))) @ root(between).T
    noise = rng.standard_normal((scenes, len(lead))) @ root(luck).T
    out = {}
    for count in counts:
        seen = worth + noise / np.sqrt(count)
        chosen = (prior.mean + prior.scene / (prior.scene + prior.luck / count) * (seen - prior.mean)).argmax(1)
        out["no end" if np.isinf(count) else str(int(count))] = round(float((worth[np.arange(scenes), chosen] - worth[:, fixed]).mean()), 1)
    return out


def made_up(prior: Prior, points: np.ndarray, fixed: int, counts: Sequence[float], times: int = 30) -> dict[str, dict]:
    """How far `with_more_draws` can be trusted: books of the same size whose answer is known. In one the scenes differ as they seem to, in the other a plan is worth the same in every scene."""
    lead, out = points - points[fixed], {}
    between, luck = spreads(lead)
    usual, games = lead.mean((1, 2)), lead.shape[2]
    for name, scene in (("scenes differ as found", root(between)), ("scenes do not differ", np.zeros_like(between))):
        many = usual + np.random.default_rng(6).standard_normal((40_000, len(lead))) @ scene.T
        found = []
        for k in range(times):
            rng = np.random.default_rng([7, k])
            worth = usual + rng.standard_normal((lead.shape[1], len(lead))) @ scene.T
            book = (worth[:, None] + rng.standard_normal((lead.shape[1], games, len(lead))) @ root(luck).T).transpose(2, 0, 1)
            found.append(list(with_more_draws(prior_of_games(prior, book, fixed), book, fixed, counts, 8_000).values()))
        out[name] = {"no end, true": round(float((many.max(1) - many[:, fixed]).mean()), 1), "no end, found": round(float(np.mean(found, 0)[-1]), 1), "spread of what is found": round(float(np.std(found, 0)[-1]), 1)}
    return out


PRICES = {"none": 0.0, "mountain": 480.0, "ours": 1298.0, "hextech": 1875.0, "wins say": 2553.0}
COUNTS = (1, 2, 4, 8, 16)


def results(setup: rift.RiftSetup, problem: Problem, network: str) -> dict:
    """All that is read from the played games. The true values are those of the judged book, whose displacements no planner had."""
    played, judged, validation = dict(np.load(KEPT / f"foresight_{problem.name}.npz")), np.load(KEPT / f"{BOOK}_{problem.name}.npz"), on_validation(setup, problem, network)
    names, each, whole = list(validation), EACH[problem.name], problem.books[BOOK][0]
    rows = np.concatenate([np.arange(each) + n * whole for n in range(len(CELLS))])
    plans = list(range(len(read(setup, problem, "validation"))))
    everything = list(range(len(names)))
    raw = {"validation": np.stack([validation[n] for n in names]), "drawn": np.stack([played[f"drawn/{n}"] for n in names]), "true": np.stack([judged["after more training" if n == "network" else n][rows] for n in names])}
    game = np.array([s.base for s in scenes_of(problem, BOOK, each)])
    raw |= {world: np.stack([played[f"{world}/{names[n]}"] for n in plans]) for world in ("no fog", "hindsight")}

    def planners(price: float, allowed: list[int]) -> tuple[int, dict[str, np.ndarray], np.ndarray, dict[str, Prior], dict[str, np.ndarray]]:
        """The fixed plan, the choice of each planner, the true values, and what the planners went by. The two without fog choose among the plans only."""
        points = {k: score(v if k in ("no fog", "hindsight") else v[allowed], price) for k, v in raw.items()}
        fixed = int(points["validation"].mean((1, 2))[: len(plans)].argmax())
        prior = prior_of(points["validation"], fixed)
        some = Prior(prior.mean[: len(plans)], prior.scene[: len(plans)], prior.luck[: len(plans)])
        priors = {"drawn": prior_of_games(prior, points["drawn"], fixed)} | {w: prior_of_games(some, points[w], fixed) for w in ("no fog", "hindsight")}
        return fixed, {w: choose_by(priors[w], points[w], fixed) for w in priors}, points["true"].mean(2), priors, points

    price, out = price_of(problem), {"scenes": len(rows), "drawn": raw["drawn"].shape[2], "without fog": raw["no fog"].shape[2], "draws that look like the true game": round(float(played["fits"].mean()), 3)}
    gone, fit = (played["marks"] == 1).any(1), played["fits"].all(1)
    for label, allowed in (("plans", plans), ("all", everything)):
        fixed, chosen, truth, priors, points = planners(price, allowed)
        gain = {w: gains(truth, c, fixed) for w, c in chosen.items()}
        expected = priors["drawn"].pull(points["drawn"] - points["drawn"][fixed]).max(0)
        halves = [gains(points["drawn"][:, :, 1 - first :: 2].mean(2), choose_by(priors["drawn"], points["drawn"][:, :, first::2], fixed), fixed) for first in (0, 1)]
        lead, there = truth - truth[fixed], points["no fog"]
        equal = by_games(priors["drawn"], points["drawn"], truth, fixed, [there.shape[2]])[there.shape[2]]
        turns = [gains(there[:, :, 1 - first :: 2].mean(2), choose_by(priors["no fog"], there[:, :, first::2], fixed), fixed) for first in (0, 1)]
        order = expected.argsort()[::-1]
        third = len(order) // 3
        out[label] = {
            "fixed": names[fixed], "gain": {w: rounded(g) for w, g in gain.items()} | {"plain mean of the draws": rounded(gains(truth, points["drawn"].mean(2).argmax(0), fixed)), "best of each scene, tested": rounded(tested_best(points["true"]) - truth[fixed])},
            "share of hindsight": share_of(gain["drawn"], gain["hindsight"]), "share of no fog": share_of(gain["drawn"], gain["no fog"]), "behind no fog": rounded(gain["no fog"] - gain["drawn"]), "what the dice add": rounded(gain["hindsight"] - gain["no fog"]),
            "behind no fog, both with 8 games": rounded(gain["no fog"] - equal), "gain, counted by saved game": {w: [round(v, 1) for v in interval_by(g, game)] for w, g in gain.items()},
            "over the script in the drawn states": {names[k]: rounded((points["drawn"][k] - points["drawn"][names.index("script")]).mean(1)) for k in allowed},
            "by games": {w: {str(c): rounded(g) for c, g in by_games(priors[w], points[w], truth, fixed, [c for c in COUNTS if c <= points[w].shape[2]]).items()} for w in priors},
            "what the planner expected": round(float(expected.mean()), 1), "gain in drawn states that it did not choose by": rounded(np.mean(halves, axis=0)),
            "valued over new dice": {"no fog, by half of the games": rounded(np.mean(turns, axis=0)), "hindsight": rounded(gains(there.mean(2), chosen["hindsight"], fixed))} | ({"drawn": rounded(gains(there.mean(2), chosen["drawn"], fixed))} if label == "plans" else {}),
            "with more draws, estimated": with_more_draws(priors["drawn"], points["drawn"], fixed, (4, 16, 64, 256, np.inf)), "how good that estimate is": made_up(priors["drawn"], points["drawn"], fixed, (16, np.inf)),
            **({"without fog, with more games, estimated": with_more_draws(priors["no fog"], points["no fog"], fixed, (4, 16, 64, 256, np.inf))} if label == "plans" else {}),
            "what a lead depends on": {w: spread(points[w][: len(plans)], fixed) for w in ("drawn", "no fog", "hindsight")},
            "by its own expectation": {k: {"expected": round(float(expected[part].mean()), 1), "came": rounded(gain["drawn"][part])} for k, part in (("highest third", order[:third]), ("middle third", order[third:-third]), ("lowest third", order[-third:]))},
            "keeps the fixed plan": round(float((chosen["drawn"] == fixed).mean()), 3), "agrees with no fog": round(float((chosen["drawn"] == chosen["no fog"]).mean()), 3), "chosen": {names[k]: int((chosen["drawn"] == k).sum()) for k in np.unique(chosen["drawn"])},
            "always": {names[k]: rounded(lead[k]) for k in range(len(lead))}, "planner against always": {names[k]: rounded(gain["drawn"] - lead[k]) for k in range(len(lead))},
            "by cell": [rounded(gain["drawn"][n * each : (n + 1) * each]) for n in range(len(CELLS))],
            "scenes in which somebody has just gone out of sight": [int(gone.sum()), *(rounded(gain["drawn"][g]) for g in (gone, ~gone) if g.sum() > 5)], "scenes whose draws all fit": [int(fit.sum()), rounded(gain["drawn"][fit])]}
    if price > 0:
        ours_fixed, ours = (planners(price, plans)[k] for k in (0, 1))
        out["prices"] = {}
        for name, other in PRICES.items():
            fixed, chosen, truth, _, _ = planners(other, plans)
            gain = {w: gains(truth, c, fixed) for w, c in chosen.items()}
            out["prices"][name] = {"price": other, "fixed": names[fixed], **{w: rounded(g) for w, g in gain.items()}, "same choice as at our price": round(float((chosen["drawn"] == ours["drawn"]).mean()), 3),
                                   "our choices, valued at this price": rounded(gains(truth, ours["drawn"], fixed)), "our fixed plan, valued at this price": rounded(truth[ours_fixed] - truth[fixed]),
                                   "dragons ahead": round(float(raw["true"][chosen["drawn"], np.arange(len(rows)), :, DRAGONS].mean()), 3)}
    return out


def show(out: dict) -> None:
    for label in ("plans", "all"):
        part = out[label]
        print(f"\n{label}, {out['scenes']} scenes, against always '{part['fixed']}'")
        for key in part:
            if key not in ("always", "planner against always", "fixed"):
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
        on_validation(setup, problem, network_of(problem))
        play_all(setup, prepare(setup, problem, BOOK, EACH[problem.name], DRAWN, AGAIN), network_of(problem))
    else:
        out = results(setup, problem, network_of(problem))
        show(out)
        write(f"foresight_{problem.name}", {"ruleset": setup.hash.hex(), "network": network_of(problem), **out})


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
