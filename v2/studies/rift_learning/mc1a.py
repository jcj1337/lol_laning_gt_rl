"""MC1a, trains the jungler's next camp and judges it once on starts that differ in kind (docs/v2/mc1_mc2.md).

The problem, the best orders and the simple rules are in sequence.py. Written before any training:

  Question   Does a learner find the order of the camps that the clock asks for, also with sets of camps,
             deadlines and places that it never met?
  Pay        the gold and 0.42 of the XP that the jungler earns, divided by 100. Nothing else, and no discount,
             because the deadline is the end of the problem. The seconds that are left are in its input.
  Pass line  over the 128 final starts it loses at most 5% of the best order's value, and less than the best
             of the simple rules, with a 95% interval of the difference that leaves out zero.
  Stop       every 1.5 minutes it plays the 48 validation starts. It stops at the second check in a row that
             meets the same two numbers there (without the interval), or after 10 minutes. One seed.
  Expected   it passes. The hard groups are "other camps" and "from their side". We expect 2 to 4% there
             and 1 to 3% like training.

  --orders   the same problem with an order every 8 ticks and no jobs. At most 15 minutes, one seed, the same
             pass line, checked every 3 minutes. We expect it to miss by a wide margin (more than 30% lost),
             because it has to learn to walk around walls and to kill a camp before it can learn which.
             If it comes within 10%, jobs are not worth what they give away on this problem.

    "$LANESIM_PY" studies/rift_learning/sequence.py; "$LANESIM_PY" studies/rift_learning/sequence.py --validation    # first
    "$LANESIM_PY" studies/rift_learning/mc1a.py            # at most 10 minutes of training
    "$LANESIM_PY" studies/rift_learning/mc1a.py --orders   # at most 15 minutes of training
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import orders
import torch
from learner import OBS, EXTRAS, Settings, agent, layers, play, train
from ledger import training
from sequence import ALONE, GROUPS, RESULTS, V2, WORK, build, draw, held_out, worth

from lanesim import rift

KEPT = V2.parent / "runs" / "v2" / "rift_learning"
RULES = ("nearest that is there", "nearest in time", "richest", "best pay per second", "best pay per second that fits", "script")
TRAINING_STARTS = 2048


def pay(champions: np.ndarray, teams: np.ndarray, champions_after: np.ndarray, teams_after: np.ndarray) -> np.ndarray:
    return (worth(champions_after) - worth(champions)) / 100.0


def book(name: str, setup: rift.RiftSetup, each: int, first: int, pool: ThreadPoolExecutor) -> tuple[list, list[bytes], dict]:
    record = json.loads((RESULTS / f"sequence_{name}.json").read_text(encoding="utf-8"))
    if record["ruleset"] != setup.hash.hex():
        raise SystemExit("the best orders were searched under other rules")
    starts = held_out(setup, each, first)
    return starts, list(pool.map(lambda s: build(setup, s), starts)), record["starts"]


def lost(best: np.ndarray, got: np.ndarray) -> float:
    return float((best - got).sum() / best.sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--orders", action="store_true")
    args = parser.parse_args()
    setup = rift.load_setup(V2 / "data", ALONE)
    with ThreadPoolExecutor(8) as pool:
        check_starts, check_states, check_rows = book("validation", setup, 12, 10_000, pool)
        final_starts, final_states, final_rows = book("final", setup, 32, 0, pool)
        drawn = [draw(setup, "like training", 100_000 + n) for n in range(TRAINING_STARTS)]
        states = list(pool.map(lambda s: build(setup, s), drawn))
    seconds = [s.seconds for s in drawn]
    column = {name: np.array([row[name] for row in check_rows]) for name in ("best", *RULES)}
    best_rule = min(lost(column["best"], column[r]) for r in RULES)

    def value(actor: torch.nn.Module, starts: list, states: list[bytes]) -> np.ndarray:
        deadlines = [s.seconds for s in starts]
        if args.orders:
            first, last = orders.play(setup, WORK, states, deadlines, actor)
            return worth(last) - worth(first)
        played = play(setup, WORK, states, deadlines, agent(WORK, actor))
        return worth(played.at(deadlines)) - worth(played.champions[0])

    checks: list[dict] = []

    def stop(actor: torch.nn.Module, iteration: int) -> bool:
        behind = lost(column["best"], value(actor, check_starts, check_states))
        checks.append({"iteration": iteration, "lost": round(behind, 4), "met": behind <= 0.05 and behind < best_rule})
        print(f"  check {len(checks)}: loses {behind:.1%} on the validation starts, the best simple rule {best_rule:.1%}", flush=True)
        return len(checks) >= 2 and checks[-1]["met"] and checks[-2]["met"]

    name = "mc1a_orders" if args.orders else "mc1a_jobs"
    untrained = lost(np.array([r["best"] for r in final_rows]), value(layers(OBS + EXTRAS, sum(orders.HEADS) if args.orders else len(WORK.jobs), 0.01), final_starts, final_states))
    with training(name, 15.0 if args.orders else 10.0) as clock:
        if args.orders:
            actor, log = orders.train(setup, WORK, states, seconds, pay, clock, orders.OrderSettings(), stop)
        else:
            actor, _, log = train(setup, WORK, states, seconds, [(rift.Style.FIRST, rift.Style.FIRST)], pay, clock, Settings(), stop, check_every=1.5)
    KEPT.mkdir(parents=True, exist_ok=True)
    torch.save(actor.state_dict(), KEPT / f"{name}.pt")
    got = value(actor, final_starts, final_states)
    best = np.array([r["best"] for r in final_rows])
    group = np.array([r["group"] for r in final_rows])
    rules = {r: np.array([row[r] for row in final_rows]) for r in RULES}
    strongest = min(RULES, key=lambda r: lost(best, rules[r]))
    ahead = got - rules[strongest]
    half = 1.98 * ahead.std(ddof=1) / np.sqrt(len(ahead))
    passed = bool(lost(best, got) <= 0.05 and ahead.mean() > half)
    print(f"{name}: loses {lost(best, got):.1%} of the best (untrained {untrained:.1%}), " + ", ".join(f"{g} {lost(best[group == g], got[group == g]):.1%}" for g in GROUPS))
    print(f"ahead of '{strongest}' ({lost(best, rules[strongest]):.1%}) by {ahead.mean():+.1f} ±{half:.1f} gold of {best.mean():.0f}. {'PASS' if passed else 'MISS'} after {clock.minutes():.1f} minutes, {clock.notes}")
    (RESULTS / f"{name}.json").write_text(json.dumps({
        "ruleset": setup.hash.hex(), "seed": 0, **clock.notes, "passed": passed, "lost": round(lost(best, got), 4), "untrained": round(untrained, 4),
        "by_group": {g: {n: round(lost(best[group == g], v[group == g]), 4) for n, v in {"agent": got, **rules}.items()} for g in GROUPS},
        "rules": {r: round(lost(best, v), 4) for r, v in rules.items()}, "ahead_of": strongest, "ahead_by": round(float(ahead.mean()), 2), "half_interval": round(float(half), 2),
        "checks": checks, "curve": log[:: max(1, len(log) // 40)], "agent": [round(float(v), 2) for v in got]}, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
