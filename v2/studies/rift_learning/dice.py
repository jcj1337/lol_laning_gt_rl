"""Did the learners of MC1b and MC2 learn their starts' dice by heart? (docs/v2/mc1_mc2_more.md section 5). It trains nothing.

A training start is one saved game, and its seed is saved with it. The scripts decide by that seed whether they go for an objective and
how bold they are. So every time that a start came round, the other nine were in the same mood at the same second. A policy that plays
1,536 starts more than twenty times each could learn what worked in each of them.

Every contestant plays all training starts as they were, and once with a new seed. The same starts, the same hidden state, only other dice.

  Control   rules and plans cannot learn. What their lead changes by is the luck of these seeds. So a learner has learned
            something by heart only as far as it loses more than they do
  Intervals the starts come from 96 saved games with one seed each, so they are counted by saved game (`interval_by`)

The first version had no control and counted the starts as independent. It had been read for all four networks when a review asked for both.

    "$LANESIM_PY" studies/rift_learning/dice.py crossroads     # a quarter of an hour
    "$LANESIM_PY" studies/rift_learning/dice.py objective
    "$LANESIM_PY" studies/rift_learning/dice.py objective --gained     # 3 minutes: the later learner against the earlier one, with new dice

`--gained` was added when the table of the control showed the two learners far apart with new dice. 1,536 starts see more than the 288
scenes of a final book. But these are the training starts, so it says nothing about combinations that training never had.
"""

import sys

import numpy as np
from belief import dice_at, with_new_dice
from decide import OPPONENTS, TRAINING_GAMES, TRAINING_SCENES, load, write
from foresight import candidates
from learner import agent
from scenes import V2, Built, base_states, build_all, draw_book, measure
from values import PROBLEMS, interval_by, price_of, score

from lanesim import rift

LEARNERS = {"crossroads": ("mc1b_again", "mc1b_more"), "objective": ("mc2_again", "mc2_more")}
FIXED = {"crossroads": ("own camps", "nearest", "best pay per second"), "objective": ("farm", "dragon at once", "the same, home when hurt")}


def main() -> None:
    setup = rift.load_setup(V2 / "data")
    problem = PROBLEMS[sys.argv[1]]
    learners, fixed = LEARNERS[problem.name], FIXED[problem.name]
    price, bases = price_of(problem), base_states(setup, 0, TRAINING_GAMES, problem.minutes)
    book = draw_book(problem, False, TRAINING_SCENES, 0, len(bases))
    game = np.array([scene.base for scene in book])
    starts, at, rng = build_all(setup, problem, book, bases), dice_at(setup), np.random.default_rng([2026_12_29, 98])
    worlds = {"their own dice": starts, "new dice": Built([with_new_dice(s, at, rng) for s in starts.states], starts.sent)}
    enemy = [OPPONENTS[n % len(OPPONENTS)][1] for n in range(len(book))]
    contestants = candidates(setup, problem, book, learners[-1]) | {n: agent(problem.work, load(problem, n)) for n in learners}

    def rounded(x: np.ndarray) -> list[float]:
        return [round(v, 1) for v in interval_by(x, game)]

    if "--gained" in sys.argv:
        before, after = (score(measure(setup, problem, worlds["new dice"], contestants[n], enemy), price) for n in learners)
        out = {"starts": len(book), "value": dict(zip(learners, (round(float(v.mean()), 1) for v in (before, after)), strict=True)), "gained": rounded(after - before)}
        print(out)
        write(f"dice_{problem.name}_gained", {"ruleset": setup.hash.hex(), **out})
        return
    value: dict[str, dict[str, np.ndarray]] = {}
    for name in ("script", *fixed, *learners):
        value[name] = {world: score(measure(setup, problem, there, contestants[name], enemy), price) for world, there in worlds.items()}
        print(f"{name:28s}" + "".join(f"  {world} {v.mean():+7.0f}" for world, v in value[name].items()), flush=True)
    unlearned = {world: np.mean([value[n][world] for n in ("script", *fixed)], axis=0) for world in worlds}
    out: dict = {"starts": len(book), "saved games": len(np.unique(game)), "value": {n: {w: round(float(v.mean()), 1) for w, v in row.items()} for n, row in value.items()}, "ahead of the script": {}, "ahead of all that cannot learn": {}}
    for name in (*fixed, *learners):
        for against, reference in (("ahead of the script", value["script"]), ("ahead of all that cannot learn", unlearned)):
            lead = {world: value[name][world] - reference[world] for world in worlds}
            out[against][name] = {world: rounded(v) for world, v in lead.items()} | {"lost with new dice": rounded(lead["their own dice"] - lead["new dice"])}
            print(f"{against:32s}{name:28s}{out[against][name]}")
    write(f"dice_{problem.name}", {"ruleset": setup.hash.hex(), **out})


if __name__ == "__main__":
    main()
