"""MC2: the wave or the dragon, and when? One learner in the middle lane, nine scripts (docs/v2/mc1_mc2.md section 7).

Written on 2026-12-29, after the values of the fixed plans and rules on the validation book and before any training:

  What is known   On the 108 validation scenes the best single plan is the script (-283, a dragon counted at 1,298 gold). The
                  best rule is "go to the dragon when the way takes as long as it needs to appear, and home first when hurt"
                  (-232). The same rule without the way home has -237. Choosing the best plan of each scene is
                  worth 435 +-258 over the script. Where nobody contests the dragon, farming is best and going at once costs 814 +-655.
                  Where one or two contest it, the rule is 329 +-481 ahead of farming. Going at once is the best plan in 4%
                  of the scenes. The scenes differ much more than in MC1b, so the final book has 288 of them.
  Pay             The change of the team's lead in gold and XP, and 1,298 for each dragon that it takes more than the enemy.
                  Half-life 180 s. 60 s of scripts after the learner's 120 s still count. No word about pushing, being
                  early, being at the dragon, or helping the jungler.
  Pass line       On the final book, two thirds of it combinations that training never had and a third against a
                  style that it never met, its value is above that of the best rule with a 95% interval that leaves out zero.
  Stop            Every 3 minutes on the validation book: two checks in a row at least 150 ahead of that rule. Otherwise after
                  20 minutes. One seed.
  --blind         The same learner without the price of a dragon, the same time and the same rule to stop, measured in gold
                  and XP. It has no pass line. It asks what a score does that does not see a dragon's lasting bonus.

  Expected   1. The pass is unlikely, we say 25%. MC1b missed, and here a scene is noisier.
             2. The priced learner spends at least 10 points more of the first minute on the dragon when our jungler comes from
                nearby than when it is busy, and when one or two of theirs come than when four come.
             3. It leaves its lane later when the dragon comes later. At 90 s it spends less than a quarter of the first minute on it.
             4. The blind learner spends at least 10 points less on a dragon that is there. It has no less gold and XP than the
                priced one, and at least 50 less when the dragon counts.
             5. With 35% HP the priced learner goes home more often than with 95%, by at least 10 points.
  What would speak against choosing by circumstance: the dragon takes nearly the same share of the time in every probe, or a
  rule does as well as the learner.

    "$LANESIM_PY" studies/rift_learning/mc2.py            # the pay counts a dragon's lasting bonus at its price
    "$LANESIM_PY" studies/rift_learning/mc2.py --blind    # the pay is gold and XP alone
    "$LANESIM_PY" studies/rift_learning/mc2.py --judge    # both on the final book, once, and the probes
"""

import argparse

from decide import judge, load, print_probe, probe, run, team_pay, value_on, write
from learner import REST, SCRIPT, Settings, agent, clear, farm, hunt, push
from objective import CATEGORIES, PROBLEM, category, dragon_price, simple_rules
from scenes import V2, book_of
from values import read, score

from lanesim import rift
from lanesim.rift import DRAGON, MID, PIT


def label(job: int) -> str:
    if job in (REST, SCRIPT):
        return "home"
    if job in (farm(MID), push(MID)):
        return "farm the middle" if job == farm(MID) else "push the middle"
    if job < clear(0):
        return "side lanes"
    if job >= hunt(0):
        return "hunt"
    return {clear(DRAGON): "dragon", clear(PIT): "the pit"}.get(job, "camps")


REFERENCE, AHEAD = "the same, home when hurt", 150.0
"""The best plan or rule on the validation book, and how far ahead of it a check has to be."""
HELPED = {"jungler": "near"}
CHANGES = {
    "nobody contests the dragon": {f"it comes in {t} s" if t else "it is there": HELPED | {"foes": 0, "dragon": t} for t in (0, 20, 40, 60, 90)},
    "the dragon is there": {f"{n or 'none'} of theirs come": HELPED | {"dragon": 0, "foes": n, "place": "on the way"} for n in (0, 1, 2, 4)},
    "it comes in 40 s": {f"{n or 'none'} of theirs come": HELPED | {"dragon": 40, "foes": n, "place": "on the way"} for n in (0, 1, 2, 4)},
    "our jungler, two of theirs come": {name: {"jungler": name, "dragon": 0, "foes": 2, "place": "on the way"} for name in ("near", "at home", "busy")},
    "the wave": {"ten of theirs": {"wave": -10}, "none more": {"wave": 0}, "ten of ours": {"wave": 10}},
    "its health": {"35%": {"health": 0.35}, "65%": {"health": 0.65}, "95%": {"health": 0.95}},
    "its purse": {"as it was": {"purse": 0}, "1,400 gold more": {"purse": 1400}},
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--blind", action="store_true")
    parser.add_argument("--judge", action="store_true")
    args = parser.parse_args()
    setup, price = rift.load_setup(V2 / "data"), dragon_price()
    if args.judge:
        agents = {"the dragon at its price": load(PROBLEM, "mc2_priced"), "gold and XP alone": load(PROBLEM, "mc2_blind")}
        choosers = {n: agent(PROBLEM.work, a) for n, a in agents.items()}
        record = judge(setup, PROBLEM, choosers | simple_rules(setup), REFERENCE, price, category, CATEGORIES)
        row = record["table"]["the dragon at its price"]
        record["passed"] = row["ahead"] > row["half"]
        print("PASS" if record["passed"] else "MISS")
        record["probes"] = {n: probe(setup, PROBLEM, choose, CHANGES, label) for n, choose in choosers.items()}
        for n, probes in record["probes"].items():
            print(f"\n{n}")
            print_probe(probes)
        write("mc2_judged", record | {"learners": list(agents)})
        return
    name, limit, paid = ("mc2_blind", 20.0, 0.0) if args.blind else ("mc2_priced", 20.0, price)
    rules = simple_rules(setup)
    values = value_on(setup, PROBLEM, book_of(setup, PROBLEM, "validation"), rules[REFERENCE], PROBLEM.books["validation"][1]) if REFERENCE in rules else read(setup, PROBLEM, "validation")[REFERENCE]
    base = float(score(values, paid).mean())
    done = run(setup, PROBLEM, name, limit, team_pay(paid), paid, lambda v: score(v, paid).mean() >= base + AHEAD, Settings())
    write(name, {"ruleset": setup.hash.hex(), "seed": 0, **done.notes, "price_of_a_dragon": paid, "reference_on_validation": round(base, 1), "checks": done.checks, "curve": done.curve})


if __name__ == "__main__":
    main()
