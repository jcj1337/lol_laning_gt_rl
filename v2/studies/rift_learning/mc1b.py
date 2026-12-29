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

    "$LANESIM_PY" studies/rift_learning/mc1b.py            # the learner that is paid for the team
    "$LANESIM_PY" studies/rift_learning/mc1b.py --own      # the same learner paid for its own gold and XP
    "$LANESIM_PY" studies/rift_learning/mc1b.py --judge    # both on the final book, once, and the probes
"""

import argparse

from crossroads import CAMP, OWN, PROBLEM, THEIRS, Scene, simple_rules
from decide import judge, load, own_pay, print_probe, probe, run, team_pay, write
from learner import REST, SCRIPT, Settings, agent, clear, farm, hunt, push
from scenes import NEVER, OWN_VALUE, TEAM_VALUE, V2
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
    parser.add_argument("--own", action="store_true")
    parser.add_argument("--judge", action="store_true")
    args = parser.parse_args()
    setup = rift.load_setup(V2 / "data")
    if args.judge:
        agents = {"paid for the team": load(PROBLEM, "mc1b_team"), "paid for itself": load(PROBLEM, "mc1b_own")}
        choosers = {n: agent(PROBLEM.work, a) for n, a in agents.items()}
        record = judge(setup, PROBLEM, choosers | simple_rules(setup), "script", 0.0, lanes_group, ("the laner is there", "the laner is at home"))
        row = record["table"]["paid for the team"]
        record["passed"] = row["ahead"] > row["half"]
        print("PASS" if record["passed"] else "MISS")
        record["probes"] = {n: probe(setup, PROBLEM, choose, CHANGES, label) for n, choose in choosers.items()}
        for n, probes in record["probes"].items():
            print(f"\n{n}")
            print_probe(probes)
        write("mc1b_judged", record | {"learners": list(agents)})
        return
    script = read(setup, PROBLEM, "validation")["script"]
    if args.own:
        goal, base = (lambda v: v[..., OWN_VALUE].mean() >= base + 100.0), script[..., OWN_VALUE].mean()
        done = run(setup, PROBLEM, "mc1b_own", 10.0, own_pay(PROBLEM.work.seat), 0.0, goal, Settings())
    else:
        goal, base = (lambda v: v[..., TEAM_VALUE].mean() >= base + 150.0), script[..., TEAM_VALUE].mean()
        done = run(setup, PROBLEM, "mc1b_team", 20.0, team_pay(0.0), 0.0, goal, Settings())
    write("mc1b_own" if args.own else "mc1b_team", {"ruleset": setup.hash.hex(), "seed": 0, **done.notes, "script_on_validation": round(float(base), 1), "checks": done.checks, "curve": done.curve})


if __name__ == "__main__":
    main()
