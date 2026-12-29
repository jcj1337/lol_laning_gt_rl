"""MC1b: camp, lane, the enemy's jungle or home? One learner in the jungle, nine scripts (docs/v2/mc1_mc2.md section 6).

Written on 2026-12-29, after the values of the fixed plans on the validation book and before any training:

  What is known   On the validation book the best single plan is the script (+150 gold and XP for the team in five
                  minutes). The best plan of each scene is worth +610 when tested. So 460 can be gained by
                  choosing by scene. Simple rules are worse than the script by 190 to 400. The
                  plan that pays the jungler itself best costs the team 323 against the one that pays the team best.
  Pay             The change of the team's lead in gold and XP. Half-life 180 s. 60 s of scripts after the
                  learner's 120 s still count. No word about lanes, camps, laners or roles.
  Pass line       On the 144 scenes of the final book, two thirds of them combinations that training never had and a
                  third against a style that it never met, its value is above the script's with a 95% interval
                  that leaves out zero.
  Stop            Every 3 minutes on the validation book: two checks in a row at least 150 ahead of the
                  script. Otherwise after 20 minutes. One seed.
  --own           The same learner paid for its own gold and XP, at most 10 minutes, no pass line. It asks what the choice
                  of pay does. It stops when two checks in a row earn more for itself than the script does by 100.

  Expected   1. The pass is open, we say 50%. The luck of the other nine is large in this pay.
             2. The learner farms the lane more when its laner is at home than when the laner is there, by 10
                points of time or more. It clears its own camps more when they are there.
             3. Paid for itself it earns more itself and less for the team, by 100 or more each.
             4. Against the style that it never met it keeps at least half of its lead over the script.
  What would speak against choosing by circumstance: one kind of job takes nearly the same share of the time in every
  probe, or a fixed plan does as well as the learner.

BOTH RUNS MISSED: 128 +-113 and 119 +-112 behind the script. A review then found faults in the learner (commit 0817bee). It
trained on 493 of its 1,536 scenes, half of its episodes were not paid for their last 60 s, and a camp that is gone put 25 into
an input whose others are near 1. control.py shows what the last one did here: paid to go home when hurt, by a whole spread of luck,
the learner never did. The repaired one took 77 to 93% of what there was to gain. So "it ignored its health" was no result
about the game. Written after that and before the third run:

  --again     the first run once more with the repaired learner.py. Same pay, seed, pass line and rule to stop. 15 minutes
              at most, because 30.8 of the 120 are left and MC2 needs the other half. It is judged on 288 new final scenes ("again", 96 in
              each cell with 2 displacements), for which nobody has seen a value.
              Expected: a pass at 30%. A linear rule on the circumstances gained nothing (circumstances.py), so what is left to
              find is small or not simple. It goes home at least 10 points more often with 35% HP than with 95%. It farms
              the lane at least 10 points more when the laner is at home. If neither moves although the learner
              can see them, the circumstances do not matter much to this pay, and that is then a result.

THE THIRD RUN MISSED, 87 +-78 behind the script, and it was still improving. The owner then gave 60 more minutes for all three
problems. pipeline.py asked first what holds the learner back: only 1.6% of one round's gradient is repeated by other rounds, and
the critic foresaw half of the returns, although 87% of their spread belongs to the scene and not to luck. Written after that and
before any more training:

  --more      goes on from the third run for 15 minutes, with the same pay, scenes and rule to stop. New are a critic that remembers what earlier
              plays of a start paid (learner.Memory), 8 threads in place of 6, and seed 1 for its chances. It is judged on 288 new
              final scenes ("more"), beside the network that it began from. The pass line is the old one.
              The book "again" is used up. It serves for the curve of the checks (curve.py), which decides whether more is worth it.
              Expected: the critic foresees at least 65%. The network gains at least 60 over the one that it began from. A pass at 25%.

    "$LANESIM_PY" studies/rift_learning/mc1b.py --more     # at most 15 minutes of training
    "$LANESIM_PY" studies/rift_learning/mc1b.py --judge    # it on the book "more", once, and the probes

The first two runs need the code of commit 0817bee, and the third that of 67b6316: `mc1b.py --again` and `mc1b.py --judge` there.
"""

import argparse

from crossroads import CAMP, OWN, PROBLEM, THEIRS, Scene, simple_rules
from decide import judge, load, print_probe, probe, run, team_pay, write
from learner import REST, SCRIPT, Settings, agent, clear, farm, hunt, push
from scenes import NEVER, TEAM_VALUE, V2
from values import read

from lanesim import rift


def label(job: int) -> str:
    if job in (REST, SCRIPT):
        return "home"
    if job < push(0):
        return "farm a lane"
    if job < clear(0):
        return "push a lane"
    if job >= hunt(0):
        return "hunt"
    camp = job - clear(0)
    return "own camps" if camp in OWN else "their camps" if camp in THEIRS else "scuttlers"


def camps_as(own: int, theirs: int) -> dict:
    """Every camp of one side is there (0) or gone (NEVER). The scuttlers stay as they were."""
    return {"camps": lambda s: tuple(own if c in OWN else theirs if c in THEIRS else t for c, t in enumerate(s.camps))}


CHANGES = {
    "our camps": {"all there": camps_as(0, NEVER), "all gone": camps_as(NEVER, NEVER)},
    "their camps, ours are gone": {"all there": camps_as(NEVER, 0), "all gone": camps_as(NEVER, NEVER)},
    "the laner, their wave comes": {"is there": {"laner": "there", "wave": -10}, "is at home": {"laner": "at home", "wave": -10}},
    "the wave, no laner": {"ten of theirs": {"laner": "at home", "wave": -10}, "none more": {"laner": "at home", "wave": 0}, "ten of ours": {"laner": "at home", "wave": 10}},
    "its health": {"35%": {"health": 0.35}, "65%": {"health": 0.65}, "95%": {"health": 0.95}},
    "its purse": {"as it was": {"purse": 0}, "1,400 gold more": {"purse": 1400}},
}


def lanes_group(s: Scene) -> int:
    return 0 if s.laner == "there" else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--more", action="store_true")
    parser.add_argument("--judge", action="store_true")
    args = parser.parse_args()
    setup = rift.load_setup(V2 / "data")
    if args.judge:
        agents = {"after more training": load(PROBLEM, "mc1b_more"), "paid for the team": load(PROBLEM, "mc1b_again")}
        choosers = {n: agent(PROBLEM.work, a) for n, a in agents.items()}
        record = judge(setup, PROBLEM, choosers | simple_rules(setup), "script", 0.0, lanes_group, ("the laner is there", "the laner is at home"), "more")
        row = record["table"]["after more training"]
        record["passed"] = row["ahead"] > row["half"]
        print("PASS" if record["passed"] else "MISS")
        record["probes"] = {n: probe(setup, PROBLEM, choose, CHANGES, label) for n, choose in choosers.items()}
        for n, probes in record["probes"].items():
            print(f"\n{n}")
            print_probe(probes)
        write("mc1b_more_judged", record | {"learners": list(agents), "network": "mc1b_more"})
        return
    if not args.more:
        raise SystemExit("name --more or --judge. The runs before need the code of older commits")
    base = read(setup, PROBLEM, "validation")["script"][..., TEAM_VALUE].mean()
    done = run(setup, PROBLEM, "mc1b_more", 15.0, team_pay(0.0), 0.0, lambda v: v[..., TEAM_VALUE].mean() >= base + 150.0, Settings(seed=1), go_on_from="mc1b_again")
    write("mc1b_more", {"ruleset": setup.hash.hex(), "seed": 1, "goes_on_from": "mc1b_again", **done.notes, "script_on_validation": round(float(base), 1), "checks": done.checks, "curve": done.curve})


if __name__ == "__main__":
    main()
