"""MC2: the wave or the dragon, and when? One learner in the middle lane, nine scripts (docs/v2/mc1_mc2.md section 7).

NOT REGISTERED YET. The pass line is written here after the plans' values on the validation book and before training.

    "$LANESIM_PY" studies/rift_learning/mc2.py            # the pay counts a dragon's lasting bonus at its measured price
    "$LANESIM_PY" studies/rift_learning/mc2.py --blind    # the pay is gold and XP alone
    "$LANESIM_PY" studies/rift_learning/mc2.py --judge    # both on the final book, once, and the probes
"""

import argparse

from crossroads import CAMP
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


CHANGES = {
    "the dragon, nobody near": {f"comes in {t} s" if t else "is there": {"dragon": t, "enemies": "at home"} for t in (0, 20, 40, 60, 90)},
    "their four, the dragon is there": {name: {"dragon": 0, "enemies": name} for name in ("at home", "as they were", "on the way", "at it")},
    "their four, it comes in 40 s": {name: {"dragon": 40, "enemies": name} for name in ("at home", "as they were", "on the way", "at it")},
    "our jungler": {name: {"jungler": name} for name in ("near", "far", "at home")},
    "the wave": {"ten of theirs": {"wave": -10}, "none more": {"wave": 0}, "ten of ours": {"wave": 10}},
    "its health": {"35%": {"health": 0.35}, "65%": {"health": 0.65}, "95%": {"health": 0.95}},
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--blind", action="store_true")
    parser.add_argument("--judge", action="store_true")
    args = parser.parse_args()
    setup, price = rift.load_setup(V2 / "data"), dragon_price()
    raise SystemExit("not registered yet")
    del args, setup, price, CAMP, CATEGORIES, PROBLEM, category, judge, load, print_probe, probe, run, team_pay, write, Settings, agent, simple_rules, read, score


if __name__ == "__main__":
    main()
