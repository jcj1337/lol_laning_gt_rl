"""Did the learners of MC1b and MC2 learn their starts' dice by heart? (docs/v2/mc1_mc2_more.md section 5). It trains nothing.

A training start is one saved game, and its seed is saved with it. The scripts decide by that seed whether they go for an objective and
how bold they are. So every time that a start came round, the other nine were in the same mood at the same second. foresight.py found that
most of what makes one plan better than another in a scene of MC1b is exactly this, and no player can see it. A policy that sees 1,536 starts
some dozen times each could learn what worked in each of them.

The network and the script play all training starts once as they were, and once with a new seed. The same starts, the same hidden state,
only other dice. What the network's lead over the script loses by that is what it had learned by heart.

    "$LANESIM_PY" studies/rift_learning/dice.py crossroads mc1b_more     # five minutes
    "$LANESIM_PY" studies/rift_learning/dice.py objective mc2_more
"""

import sys

import numpy as np
from belief import dice_at, with_new_dice
from decide import OPPONENTS, TRAINING_GAMES, TRAINING_SCENES, load, write
from learner import agent
from scenes import V2, Built, base_states, build_all, draw_book, measure
from values import PROBLEMS, interval, price_of, score

from lanesim import rift


def main() -> None:
    setup = rift.load_setup(V2 / "data")
    problem, network = PROBLEMS[sys.argv[1]], sys.argv[2]
    price, bases = price_of(problem), base_states(setup, 0, TRAINING_GAMES, problem.minutes)
    book = draw_book(problem, False, TRAINING_SCENES, 0, len(bases))
    starts, at, rng = build_all(setup, problem, book, bases), dice_at(setup), np.random.default_rng([2026_12_29, 98])
    enemy = [OPPONENTS[n % len(OPPONENTS)][1] for n in range(len(book))]
    leads, out = {}, {"network": network, "starts": len(book)}
    for name, there in (("their own dice", starts), ("new dice", Built([with_new_dice(s, at, rng) for s in starts.states], starts.sent))):
        got, script = (score(measure(setup, problem, there, choose, enemy), price) for choose in (agent(problem.work, load(problem, network)), problem.plans(setup, book)["script"]()))
        leads[name] = got - script
        out[name] = {"ahead of the script": [round(x, 1) for x in interval(leads[name])], "the script": round(float(script.mean()), 1)}
        print(name, out[name], flush=True)
    out["learned by heart"] = [round(x, 1) for x in interval(leads["their own dice"] - leads["new dice"])]
    print(out["learned by heart"])
    write(f"dice_{network}", {"ruleset": setup.hash.hex(), **out})


if __name__ == "__main__":
    main()
