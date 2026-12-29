"""Values of every fixed plan on the scenes of MC1b or MC2, before anything is trained (docs/v2/mc1_mc2.md).

    "$LANESIM_PY" studies/rift_learning/values.py crossroads --look     # a few scenes, to see whether they work, half a minute
    "$LANESIM_PY" studies/rift_learning/values.py crossroads            # the validation and the final book, 5 to 10 minutes
    "$LANESIM_PY" studies/rift_learning/values.py crossroads --table    # the validation book again
    "$LANESIM_PY" studies/rift_learning/values.py objective
    "$LANESIM_PY" studies/rift_learning/values.py crossroads --book again    # one book alone

A final book is only written here and never printed. mc1b.py and mc2.py read it once, after training.

The best plan of a scene is not known exactly, because a value contains luck. Two numbers bound it. "In
hindsight" takes the highest mean of a scene, so it counts luck as skill and is too high. "Tested" picks the
plan on all displacements of the scene but one, and reads its value on that one, for each in turn. It is too
low when the pick is wrong. Regrets are measured against the tested one.
"""

import argparse
import time

import crossroads
import numpy as np
import objective
from scenes import CELLS, DEATHS, DRAGONS, KEPT, MEASURES, OWN_VALUE, TEAM_VALUE, TEAM_XP, V2, Problem, base_states, book_of, build_all, draw_book, measure, shaken

from lanesim import rift
from lanesim.rift import Style
from lanesim.rift.rewards import XP_IN_GOLD

PROBLEMS = {"crossroads": crossroads.PROBLEM, "objective": objective.PROBLEM}


def price_of(problem: Problem) -> float:
    """What a dragon counts besides its gold and XP. The crossroads have no dragon."""
    return objective.dragon_price() if problem.name == "objective" else 0.0


def score(values: np.ndarray, price: float, xp: float = XP_IN_GOLD) -> np.ndarray:
    """The team's gain in gold and XP, and the price of the dragons it took more than the enemy. `xp` is the gold that one XP counts."""
    return values[..., TEAM_VALUE] + (xp - XP_IN_GOLD) * values[..., TEAM_XP] + price * values[..., DRAGONS]


def tested_best(values: np.ndarray) -> np.ndarray:
    """From (plans, scenes, displacements) the value of each scene's best plan, chosen without the displacement it is read on."""
    out = []
    for k in range(values.shape[2]):
        chosen = np.delete(values, k, axis=2).mean(2).argmax(0)
        out.append(values[chosen, np.arange(values.shape[1]), k])
    return np.mean(out, axis=0)


def interval(difference: np.ndarray) -> tuple[float, float]:
    """The mean over scenes and half of its 95% interval."""
    return float(difference.mean()), float(1.98 * difference.std(ddof=1) / np.sqrt(len(difference)))


def interval_by(difference: np.ndarray, group: np.ndarray) -> tuple[float, float]:
    """The same when scenes of one group are not independent, such as those that begin from one saved game and share its seed."""
    apart = difference - difference.mean()
    sums = np.array([apart[group == g].sum() for g in np.unique(group)])
    return float(difference.mean()), float(1.98 * np.sqrt((sums**2).sum() * len(sums) / (len(sums) - 1)) / len(difference))


def read(setup: rift.RiftSetup, problem: Problem, book: str) -> dict[str, np.ndarray]:
    """For each plan its values over the scenes of all cells, shape (scenes, displacements, measures)."""
    kept = np.load(KEPT / f"values_{problem.name}_{book}.npz")
    if str(kept["ruleset"]) != setup.hash.hex():
        raise SystemExit("the plans were valued under other rules")
    return {key: kept[key] for key in kept.files if key != "ruleset"}


def print_table(values: dict[str, np.ndarray], price: float) -> None:
    names = list(values)
    points = np.stack([score(values[n], price) for n in names])
    order = points.mean((1, 2)).argsort()[::-1]
    size = points.shape[1] // len(CELLS)
    print(f"{'':30s}{'value':>7s}{'gold+XP':>9s}{'own':>7s}{'dragons':>9s}{'deaths':>8s}{'best in':>9s}   by cell")
    for n in order:
        v = values[names[n]]
        cells = "  ".join(f"{points[n, k * size : (k + 1) * size].mean():+6.0f}" for k in range(len(CELLS)))
        print(f"{names[n]:30s}{points[n].mean():+7.0f}{v[..., TEAM_VALUE].mean():+9.0f}{v[..., OWN_VALUE].mean():7.0f}{v[..., DRAGONS].mean():+9.2f}{v[..., DEATHS].mean():8.2f}{(points.mean(2).argmax(0) == n).mean():9.0%}   {cells}")
    leader, tested, hindsight = order[0], tested_best(points), points.mean(2).max(0)
    gain, half = interval(tested - points[leader].mean(1))
    print(f"best plan of each scene: {tested.mean():+.0f} when tested, {hindsight.mean():+.0f} in hindsight. The luck of one displacement is {np.sqrt(points.var(2, ddof=1).mean()):.0f} (root mean square).")
    print(f"choosing by scene is worth {gain:+.0f} ±{half:.0f} over always '{names[leader]}'")
    own = np.stack([values[n][..., OWN_VALUE] for n in names])
    # The plan that pays the seat itself best, chosen and read on different displacements.
    selfish = np.mean([points[np.delete(own, k, axis=2).mean(2).argmax(0), np.arange(points.shape[1]), k] for k in range(points.shape[2])], axis=0)
    print("choosing what pays the seat itself best costs the team {:.0f} ±{:.0f} against choosing for the team".format(*interval(tested - selfish)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("problem", choices=tuple(PROBLEMS))
    parser.add_argument("--look", action="store_true")
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--book")
    args = parser.parse_args()
    setup, problem, began = rift.load_setup(V2 / "data"), PROBLEMS[args.problem], time.perf_counter()
    if args.look:
        bases = base_states(setup, 900_000, 12, problem.minutes)
        scenes = shaken(draw_book(problem, False, 24, 900_000, len(bases)), 2)
        states = build_all(setup, problem, scenes, bases)
        got = {name: measure(setup, problem, states, make(), Style.REACTIVE).reshape(24, 2, -1) for name, make in problem.plans(setup, scenes).items()}
        print_table(got, 0.0)
    elif args.table:
        print_table(read(setup, problem, "validation"), price_of(problem))
    else:
        KEPT.mkdir(parents=True, exist_ok=True)
        for book in [args.book] if args.book else problem.books:
            cells = {}
            for name, (scenes, states) in book_of(setup, problem, book).items():
                enemy = next(c.enemy for c in CELLS if c.name == name)
                cells[name] = {plan: measure(setup, problem, states, make(), enemy).reshape(-1, problem.books[book][1], len(MEASURES)) for plan, make in problem.plans(setup, scenes).items()}
                print(f"{book}, {name}: {len(states)} states, {time.perf_counter() - began:.0f} s", flush=True)
            kept = {plan: np.concatenate([cells[c.name][plan] for c in CELLS]).astype(np.float32) for plan in cells[CELLS[0].name]}
            np.savez_compressed(KEPT / f"values_{problem.name}_{book}.npz", ruleset=setup.hash.hex(), **kept)
    print(f"{time.perf_counter() - began:.0f} s")


if __name__ == "__main__":
    main()
