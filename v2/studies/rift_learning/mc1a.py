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

THE FIRST RUN MISSED. It lost 20.1% on the final starts after 10 minutes, and 20.2% of it on those like
training. mc1a_why.py found that the network could not even copy a simple rule: 14 to 17% lost, where the rule
loses 9%. A network that scores every camp with the same weights copied it with 9.5%. Written after that and
before the second run:

  --again    the same learner, pay, seed, time and pass line. One thing changes, the network of the policy
             (learner.CampActor). It is judged on 128 final starts that no run has seen ("again" in
             sequence.py), and stops by the same rule on the same 48 validation starts. We expect 3 to 7% lost,
             so it may pass or miss. If it misses with less than 10%, MC1b goes on with this network all the
             same, because the question there is another one. If it loses more than 10%, the learning itself is at fault,
             and MC1b waits for the cause.
  --orders   now stops after 6 minutes as well when it still loses more than half. Nothing is gained by using
             up the 15 minutes then. It keeps the plain network, because its orders name units and not camps.

THE SECOND RUN MISSED AS WELL, with 12.5% on its final starts. It improved until minute 4.5 and then stayed near 9.5%
on the validation starts. It was hardly better on starts that it had trained on, so it did not learn them by heart.
mc1a_choices.py found the cause: in 28% of its decisions another camp was worth over 15 gold more, and there the
policy gave that camp a chance of 0.0001 and its own 0.99. It had become certain too early and no longer tried
the others. PPO divides advantages by their spread and adds a bonus for keeping options open. With a bonus c a
difference of g spreads ends at odds of exp(g / c). At c = 0.01 a third of a spread already gives odds of 10^14.
At 0.05 it gives 800. Written after that and before the third run:

  --third    the second run again with one number changed, the bonus, from 0.01 to 0.05. It is judged on 128 final
             starts that no run has seen ("third"). Same time, seed, pass line and rule to stop. We expect 4 to
             8% lost, so a miss is more likely than a pass. The cause counts as confirmed if the last two checks lose
             less than those of the second run (9.8% on average) and the median chance of the better camp, where it chooses
             badly, is above 0.01. Then MC1b and MC2 use 0.05. If not, MC1b uses the better of the two bonuses on the validation starts.
             No fourth run.

THE THIRD RUN MISSED with 11.4%. Its last two checks lost 10.3%, so the cause was not confirmed, although the median chance
of the better camp rose to 0.01. mc1a_teacher.py then taught the network from exact values, and it became no better either.
MC1b keeps the bonus of 0.01, as the rule above says.

A review later found faults in the learner that all three runs had (learner.py). Their results need the code of commit 0817bee,
and so do mc1a_why.py, mc1a_choices.py and mc1a_teacher.py. With today's learner each of these commands would be a new experiment.

Written under the second budget (60 minutes), before any training with it:

  --repaired   the second run again with the repaired learner: the network that scores every camp, the bonus of 0.01, seed 0.
               New are the repairs of commit e8e166f, 8 threads in place of 6, and a critic that remembers what
               earlier plays of a start paid (learner.Memory). At most 15 minutes, checked every 1.5 on the same 48 validation
               starts. It is judged on 128 final starts that no run has seen ("repaired"). The pass line is the old one.
               This is also the positive control of the whole pipeline, because nothing here is left to luck and the best is known.
               Expected: 4 to 7% lost, a pass at 40%. Above 9% the pipeline still has a fault or the network a limit, and
               MC1b and MC2 wait until we know which. "From their side" stays the worst group, because no training start is there.

THE REPAIRED RUN MISSED with 5.7% on its book and 8.3% over all books, 1.8 +-1.3 points behind the script. It stood still from minute 5 on.
It is behind the script on the starts that it trained on as well (mc1a_books.py --memory), so it is not short of starts. MC1b and MC2
gained nothing certain from 15 more minutes each, and 12.6 of the 60 are left. In MC1b and MC2 a run of that length could only show
an effect of 60 to 140 gold. Here nothing is left to luck, and 2,048 starts show half a point. Written after that and before the run:

  --open       the repaired run again with the bonus for open options at 0.05 in place of 0.01, the same seed, 12 minutes at most. The third run
               asked the same with the faulty learner and 128 starts. It is compared on 2,048 new starts like training ("fresh") with
               the check of the repaired run after as many minutes. It stops at minute 6 if it is not at least 1 point of the script's
               earnings ahead there. Becoming certain too early counts as a cause of the plateau if it is 1 point or more ahead at its last
               check, with an interval that leaves out zero. We give that 30%. It has no pass line.

    "$LANESIM_PY" studies/rift_learning/sequence.py; "$LANESIM_PY" studies/rift_learning/sequence.py --validation    # first
    "$LANESIM_PY" studies/rift_learning/mc1a.py            # at most 10 minutes of training
    "$LANESIM_PY" studies/rift_learning/mc1a.py --again    # at most 10 minutes of training
    "$LANESIM_PY" studies/rift_learning/mc1a.py --third    # at most 10 minutes of training
    "$LANESIM_PY" studies/rift_learning/mc1a.py --orders   # at most 15 minutes of training
    "$LANESIM_PY" studies/rift_learning/mc1a.py --repaired # at most 15 minutes of training
    "$LANESIM_PY" studies/rift_learning/mc1a.py --open     # at most 12 minutes of training
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import orders
import torch
from learner import EXTRAS, OBS, CampActor, Chooser, Settings, agent, layers, play, train
from ledger import training
from sequence import ALONE, BOOKS, GROUPS, RESULTS, V2, WORK, build, draw, held_out, rules, worth

from lanesim import rift

KEPT = V2.parent / "runs" / "v2" / "rift_learning"
RULES = ("nearest that is there", "nearest in time", "richest", "best pay per second", "best pay per second that fits", "script")
TRAINING_STARTS = 2048


def pay(champions: np.ndarray, teams: np.ndarray, champions_after: np.ndarray, teams_after: np.ndarray) -> np.ndarray:
    return (worth(champions_after) - worth(champions)) / 100.0


def book(name: str, setup: rift.RiftSetup, pool: ThreadPoolExecutor) -> tuple[list, list[bytes], dict]:
    record = json.loads((RESULTS / f"sequence_{name}.json").read_text(encoding="utf-8"))
    if record["ruleset"] != setup.hash.hex():
        raise SystemExit("the best orders were searched under other rules")
    starts = held_out(setup, *BOOKS[name])
    return starts, list(pool.map(lambda s: build(setup, s), starts)), record["starts"]


def lost(best: np.ndarray, got: np.ndarray) -> float:
    return float((best - got).sum() / best.sum())


def open_options(setup: rift.RiftSetup) -> None:
    """The run with the larger bonus, beside the repaired one after as many minutes."""
    with ThreadPoolExecutor(8) as pool:
        drawn, fresh = ([draw(setup, "like training", first + n) for n in range(TRAINING_STARTS)] for first in (100_000, 300_000))
        states, fresh_states = (list(pool.map(lambda s: build(setup, s), some)) for some in (drawn, fresh))
    deadlines = [s.seconds for s in fresh]

    def value(choose: Chooser) -> np.ndarray:
        played = play(setup, WORK, fresh_states, deadlines, choose, threads=8)
        return worth(played.at(deadlines)) - worth(played.champions[0])

    def at_check(n: int) -> np.ndarray:
        net = CampActor(WORK)
        net.load_state_dict(torch.load(KEPT / f"mc1a_repaired_check{n}.pt"))
        return value(agent(WORK, net))

    script = value(rules(setup, fresh[:1])["script"])
    before, checks = {n: at_check(n) for n in (2, 4, 6, 8)}, []

    def share(lead: np.ndarray) -> list[float]:
        return [round(float(x) / float(script.mean()), 4) for x in (lead.mean(), 1.96 * lead.std(ddof=1) / np.sqrt(len(lead)))]

    def stop(actor: torch.nn.Module, iteration: int) -> bool:
        n = 2 * (len(checks) + 1)
        got = value(agent(WORK, actor))
        checks.append({"minutes": round(clock.minutes(), 2), "iteration": iteration, "ahead of the repaired run": share(got - before[n]), "ahead of the script": share(got - script), "repaired run, ahead of the script": share(before[n] - script)})
        print(checks[-1], flush=True)
        torch.save(actor.state_dict(), KEPT / f"mc1a_open_check{n}.pt")
        return n >= 8 or (n >= 4 and checks[-1]["ahead of the repaired run"][0] < 0.01)

    torch.manual_seed(0)
    with training("mc1a_open", 12.5) as clock:
        train(setup, WORK, states, [s.seconds for s in drawn], [(rift.Style.FIRST, rift.Style.FIRST)], pay, clock, Settings(entropy=0.05), CampActor(WORK), stop, check_every=3.0)
    lead, half = checks[-1]["ahead of the repaired run"]
    out = {"ruleset": setup.hash.hex(), "seed": 0, "minutes": round(clock.minutes(), 2), **clock.notes, "starts": len(fresh), "a cause": lead >= 0.01 and lead > half, "checks": checks}
    print(out["a cause"], out["minutes"])
    (RESULTS / "mc1a_open.json").write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--orders", action="store_true")
    parser.add_argument("--again", action="store_true")
    parser.add_argument("--third", action="store_true")
    parser.add_argument("--repaired", action="store_true")
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    setup = rift.load_setup(V2 / "data", ALONE)
    if args.open:
        open_options(setup)
        return
    with ThreadPoolExecutor(8) as pool:
        check_starts, check_states, check_rows = book("validation", setup, pool)
        final_starts, final_states, final_rows = book("repaired" if args.repaired else "third" if args.third else "again" if args.again or args.orders else "final", setup, pool)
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
        torch.save(actor.state_dict(), KEPT / f"{name}_check{len(checks) + 1}.pt")
        behind = lost(column["best"], value(actor, check_starts, check_states))
        checks.append({"iteration": iteration, "lost": round(behind, 4), "met": behind <= 0.05 and behind < best_rule})
        print(f"  check {len(checks)}: loses {behind:.1%} on the validation starts, the best simple rule {best_rule:.1%}", flush=True)
        if args.orders and len(checks) >= 2 and behind > 0.5:
            return True
        return len(checks) >= 2 and checks[-1]["met"] and checks[-2]["met"]

    name = "mc1a_repaired" if args.repaired else "mc1a_orders" if args.orders else "mc1a_third" if args.third else "mc1a_again" if args.again else "mc1a_jobs"
    by_camp = args.again or args.third or args.repaired
    torch.manual_seed(0)
    first_actor = layers(OBS + EXTRAS, sum(orders.HEADS), 0.01) if args.orders else CampActor(WORK) if by_camp else layers(OBS + EXTRAS, len(WORK.jobs), 0.01)
    untrained = lost(np.array([r["best"] for r in final_rows]), value(first_actor, final_starts, final_states))
    with training(name, 15.0 if args.orders or args.repaired else 10.0) as clock:
        if args.orders:
            actor, log = orders.train(setup, WORK, states, seconds, pay, clock, orders.OrderSettings(), stop)
        else:
            actor = first_actor
            _, log = train(setup, WORK, states, seconds, [(rift.Style.FIRST, rift.Style.FIRST)], pay, clock, Settings(entropy=0.05) if args.third else Settings(), actor, stop, check_every=1.5)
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
