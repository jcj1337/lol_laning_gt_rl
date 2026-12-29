"""How a run of MC1b or MC2 improved, on the final book of the run before it, which is used up (docs/v2/mc1_mc2_more.md section 4).

The checks inside a run use the small validation book, whose noise is as large as the progress of some minutes. This plays the
policy of every check on 288 scenes instead, and compares it scene by scene with the network that the run began from. It
trains nothing and decides whether more training is worth its minutes. It is no judgement.

    "$LANESIM_PY" studies/rift_learning/curve.py crossroads mc1b_again mc1b_more      # half a minute for each check
    "$LANESIM_PY" studies/rift_learning/curve.py objective mc2_again mc2_more
"""

import sys

import numpy as np
from decide import load, value_on, write
from learner import agent
from scenes import KEPT, V2, book_of
from values import PROBLEMS, interval, price_of, score

from lanesim import rift

BOOK = {"crossroads": ("again", "script"), "objective": ("final", "the same, home when hurt")}


def main() -> None:
    setup = rift.load_setup(V2 / "data")
    problem, first, name = PROBLEMS[sys.argv[1]], sys.argv[2], sys.argv[3]
    (final, reference), price = BOOK[problem.name], price_of(problem)
    book, times = book_of(setup, problem, final), problem.books[final][1]

    def points(network: str) -> np.ndarray:
        return score(value_on(setup, problem, book, agent(problem.work, load(problem, network)), times), price).mean(1)

    base, rule = points(first), score(np.load(KEPT / f"{final}_{problem.name}.npz")[reference], price).mean(1)
    rows, earlier = [], []
    checks = [f"{name}_check{n}" for n in range(1, 99) if (KEPT / f"{name}_check{n}.pt").exists()]
    for network in [*checks, name]:
        got = points(network)
        earlier.append(got)
        rows.append({"network": network, "value": round(float(got.mean()), 1), "ahead of the first": [round(x, 1) for x in interval(got - base)], "ahead of the reference": [round(x, 1) for x in interval(got - rule)]})
        print(rows[-1], flush=True)
    last = np.mean(earlier[-3:], axis=0)
    out = {"first": first, "value of the first": round(float(base.mean()), 1), "reference": reference, "first against the reference": [round(x, 1) for x in interval(base - rule)], "checks": rows,
           "the last three together, ahead of the first": [round(x, 1) for x in interval(last - base)]}
    print({k: v for k, v in out.items() if k != "checks"})
    write(f"curve_{name}", {"ruleset": setup.hash.hex(), "book": final, **out})


if __name__ == "__main__":
    main()
