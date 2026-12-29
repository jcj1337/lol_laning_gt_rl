"""Do the circumstances of a scene say which plan is best there? (docs/v2/mc1_mc2.md sections 6 and 7)

Playing every plan from one moment finds a plan that is clearly better than the best single plan. That gain
can come from what a player could name, such as "the laner is at home" or "35% HP", or from particulars of the
moment, such as who stands where. Here a linear model predicts each plan's lead over the best single plan from the
circumstances that were drawn for the scene, and names the plan with the highest prediction. It is fitted on seven eighths of the
scenes and read on the rest, for each eighth in turn, 20 times. If it gains little, no rule of thumb in these
words can gain much, and a moment has to be played to be judged. A larger model or more scenes could find more.

Written after MC1b was judged, because its learner ignored most circumstances. It reads the plans' values of
both books, so it runs only when a problem has been judged.

    "$LANESIM_PY" studies/rift_learning/circumstances.py crossroads     # a second
    "$LANESIM_PY" studies/rift_learning/circumstances.py objective
"""

import sys

import numpy as np
from decide import write
from scenes import CELLS, V2, draw_book
from values import PROBLEMS, interval, price_of, read, score, tested_best

from lanesim import rift

BASES, FOLDS, TIMES = 48, 8, 20


def crossroads(s) -> list[float]:
    own, theirs = np.array(s.camps[:6]), np.array(s.camps[6:12])
    home, none_there = s.laner == "at home", not (own == 0).any()
    return [*(s.stands == k for k in ("home", "raptors", "blue", "tower")), s.health < 0.5, s.health > 0.9, s.purse, (own == 0).sum(), ((own > 0) & (own < 60)).sum(), (theirs == 0).sum(), sum(t == 0 for t in s.camps[12:]),
            *(s.lane == k for k in range(3)), home, s.wave, abs(s.wave), home * s.wave, home and s.wave < 0, none_there, home and none_there]


def objective(s) -> list[float]:
    joins = s.jungler != "busy"
    return [*(s.stands == k for k in ("behind the tower", "before the tower", "forward", "home")), s.health < 0.5, s.health > 0.9, s.purse, s.wave, abs(s.wave), s.wave < 0, s.dragon, s.dragon == 0, s.foes, s.foes == 0, s.foes == 4, s.foes > 0 and s.place == "at it",
            s.foes > 0 and s.place == "at home", joins, s.jungler == "near", joins * s.foes, joins and s.foes in (1, 2), joins and s.foes in (1, 2) and s.health > 0.5, s.raptors == 0]


def main() -> None:
    problem, describe = PROBLEMS[sys.argv[1]], globals()[sys.argv[1]]
    setup, price = rift.load_setup(V2 / "data"), price_of(problem)
    scenes, points, tested = [], [], []
    for book in ("validation", "final"):
        count, _, first = problem.books[book]
        values = read(setup, problem, book)
        names = list(values)
        scenes += [s for n, c in enumerate(CELLS) for s in draw_book(problem, c.held, count, first + 10_000 * n, BASES)]
        each = np.stack([score(values[n], price) for n in names])
        points.append(each.mean(2))
        tested.append(tested_best(each))
    y = np.concatenate(points, axis=1).T
    single = int(y.mean(0).argmax())
    ahead = y - y[:, [single]]
    x = np.array([describe(s) for s in scenes], dtype=float)
    x = np.c_[np.ones(len(x)), (x - x.mean(0)) / (x.std(0) + 1e-9)]
    gain = interval(np.concatenate(tested) - y[:, single])
    print(f"{len(x)} scenes. Playing every plan there finds one that is {gain[0]:+.0f} ±{gain[1]:.0f} ahead of '{names[single]}'.")
    rng, out = np.random.default_rng(0), {"scenes": len(x), "single": names[single], "playing_every_plan": [round(v, 1) for v in gain], "from_circumstances": {}}
    for ridge in (10.0, 30.0, 100.0, 300.0):
        got = np.zeros((TIMES, len(x)))
        for again in range(TIMES):
            fold = rng.permutation(len(x)) % FOLDS
            for f in range(FOLDS):
                fit, held = fold != f, fold == f
                weights = np.linalg.solve(x[fit].T @ x[fit] + ridge * np.eye(x.shape[1]), x[fit].T @ ahead[fit])
                got[again, held] = ahead[held, (x[held] @ weights).argmax(1)]
        mean, half = interval(got.mean(0))
        out["from_circumstances"][f"{ridge:.0f}"] = [round(mean, 1), round(half, 1)]
        print(f"a plan chosen by the circumstances, ridge {ridge:3.0f}: {mean:+.0f} ±{half:.0f}")
    write(f"circumstances_{problem.name}", out)


if __name__ == "__main__":
    main()
