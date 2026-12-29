"""MC2: the wave or the dragon, and when? One learner in the middle lane, nine scripts (docs/v2/mc1_mc2.md section 7).

NOT REGISTERED YET. The pass line is written here after the plans' values on the validation book and before training.

    "$LANESIM_PY" studies/rift_learning/mc2.py            # the pay counts a dragon's lasting bonus at its measured price
    "$LANESIM_PY" studies/rift_learning/mc2.py --blind    # the pay is gold and XP alone
    "$LANESIM_PY" studies/rift_learning/mc2.py --judge    # both on the final book, once, and the probes
"""

import argparse

from decide import judge, load, print_probe, probe, run, team_pay, write
from learner import REST, SCRIPT, Settings, agent, clear, farm, hunt, push
from objective import CATEGORIES, PROBLEM, category, dragon_price, simple_rules
from scenes import V2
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
    name, limit, paid = ("mc2_blind", 12.0, 0.0) if args.blind else ("mc2_priced", 20.0, price)
    base = float(score(read(setup, PROBLEM, "validation")[REFERENCE], paid).mean())
    done = run(setup, PROBLEM, name, limit, team_pay(paid), paid, lambda v: score(v, paid).mean() >= base + AHEAD, SETTINGS)
    write(name, {"ruleset": setup.hash.hex(), "seed": 0, **done.notes, "price_of_a_dragon": paid, "reference_on_validation": round(base, 1), "checks": done.checks, "curve": done.curve})


if __name__ == "__main__":
    main()
