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

THE FIRST RUN ended at -279 on the validation book after 20 minutes, behind the rule's -232. It was not judged, because a review found
faults in the learner while it trained (commit 0817bee and mc1b.py). The final book is still closed. Written after that and before
the second run:

  --again    the first run once more with the repaired learner.py. Same pay, seed, pass line, rule to stop and final book. 15 minutes
             at most. In these scenes the old inputs did not blind the learner (control.py), so the repair helps less than in
             MC1b: other starts and the pay of the last 60 s. We keep the 25% for a pass and expectations 2, 3 and 5.
  --blind    is not run. It would take the minutes of MC1b's repaired run. What a score without the dragon does
             is read from the values of the plans instead (sensitivity.py). So expectation 4 stays open.

THE SECOND RUN MISSED, 29 +-176 ahead of the rule. The owner then gave 60 more minutes for all three problems. pipeline.py asked first
what holds the learner back: other rounds repeat only 0.3% of one round's gradient, and two halves of 24 rounds hardly point the
same way. The critic foresaw a quarter of the returns, although 78% of their spread belongs to the scene. Written after that and before
any more training:

  --more     goes on from the second run for 15 minutes, with the same pay, scenes and rule to stop, a critic that remembers what earlier plays
             of a start paid (learner.Memory), 8 threads in place of 6, and seed 1 for its chances.
  --further  goes on from there for the minutes that are left, 15 at most. Only if the last checks of --more are ahead of the
             network that it began from on the used-up final book, by 100 or more on average (curve.py).
             The last network is judged on 288 new final scenes ("more"), beside the one of the second run. The pass line is
             the old one: above the rule "the same, home when hurt", with an interval that leaves out zero.
             Expected: the critic foresees at least 45%. The network gains at least 100 over the one that it began from, we say 50%.
             A pass at 20%.

    "$LANESIM_PY" studies/rift_learning/mc2.py --more     # at most 15 minutes of training
    "$LANESIM_PY" studies/rift_learning/mc2.py --further  # at most 15 more
    "$LANESIM_PY" studies/rift_learning/mc2.py --judge    # the last network on the book "more", once, and the probes
    The second run needs the code of commit 67b6316: `mc2.py --again` and `mc2.py --judge` there.
"""

import argparse

from decide import judge, load, print_probe, probe, run, team_pay, value_on, write
from learner import REST, SCRIPT, Settings, agent, clear, farm, hunt, push
from objective import CATEGORIES, PROBLEM, category, dragon_price, simple_rules
from scenes import KEPT, V2, book_of
from values import score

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
    parser.add_argument("--more", action="store_true")
    parser.add_argument("--further", type=float, metavar="MINUTES")
    parser.add_argument("--judge", action="store_true")
    args = parser.parse_args()
    setup, price = rift.load_setup(V2 / "data"), dragon_price()
    if args.judge:
        last = "mc2_further" if (KEPT / "mc2_further.pt").exists() else "mc2_more"
        agents = {"after more training": load(PROBLEM, last), "the dragon at its price": load(PROBLEM, "mc2_again")}
        choosers = {n: agent(PROBLEM.work, a) for n, a in agents.items()}
        record = judge(setup, PROBLEM, choosers | simple_rules(setup), REFERENCE, price, category, CATEGORIES, "more")
        row = record["table"]["after more training"]
        record["passed"] = row["ahead"] > row["half"]
        print("PASS" if record["passed"] else "MISS")
        record["probes"] = {n: probe(setup, PROBLEM, choose, CHANGES, label) for n, choose in choosers.items()}
        for n, probes in record["probes"].items():
            print(f"\n{n}")
            print_probe(probes)
        write("mc2_more_judged", record | {"learners": list(agents), "network": last})
        return
    if not args.more and not args.further:
        raise SystemExit("name --more, --further or --judge. The runs before need the code of older commits")
    name, start, limit = ("mc2_more", "mc2_again", 15.0) if args.more else ("mc2_further", "mc2_more", min(args.further, 15.0))
    base = float(score(value_on(setup, PROBLEM, book_of(setup, PROBLEM, "validation"), simple_rules(setup)[REFERENCE], PROBLEM.books["validation"][1]), price).mean())
    done = run(setup, PROBLEM, name, limit, team_pay(price), price, lambda v: score(v, price).mean() >= base + AHEAD, Settings(seed=1 if args.more else 2), go_on_from=start)
    write(name, {"ruleset": setup.hash.hex(), "seed": 1 if args.more else 2, "goes_on_from": start, **done.notes, "price_of_a_dragon": price, "reference_on_validation": round(base, 1), "checks": done.checks, "curve": done.curve})


if __name__ == "__main__":
    main()
