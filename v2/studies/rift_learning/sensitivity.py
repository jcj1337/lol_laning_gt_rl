"""Do the results of MC1b and MC2 depend on what an XP or a dragon is worth? (docs/v2/mc1_mc2.md section 9)

A value adds gold, XP at a price, and dragons at a price. Both prices are uncertain. The games on record
are counted again under other prices, so nothing is played and nothing is trained. The learners stay as they
were trained. For each pair of prices the table says

  best plan     the plan with the highest mean over the final book
  changed       in how many scenes another plan is the best one, against the prices that we use
  given up      what a scene loses when it follows the choice of our prices and the other prices are right
  learner       how far the learner is ahead of the plan that it was compared with

    "$LANESIM_PY" studies/rift_learning/sensitivity.py            # after the final evaluations, a second
"""

import json

import numpy as np
from objective import dragon_price
from scenes import KEPT, RESULTS, V2
from values import interval, score

from lanesim.rift.rewards import XP_IN_GOLD

XP_PRICES = (XP_IN_GOLD, 1.0, 1.5)
"""0.42 in the middle of the game, 1.04 at levels 7 to 9, and 1.64 to 1.97 before (docs/v2/rewards.md section 3)."""


def table(problem: str, judged: str, dragons: dict[str, float]) -> list[dict]:
    record = json.loads((RESULTS / f"{judged}.json").read_text(encoding="utf-8"))
    kept = np.load(KEPT / f"{record['book']}_{problem}.npz")
    learners, reference = record["learners"], record["reference"]
    plans = record["plans"]
    ours = np.stack([score(kept[n], record["price_of_a_dragon"]) for n in plans]).mean(2).argmax(0)
    rows = []
    print(f"\n{problem}: {'XP':>5s}{'dragon':>16s}   {'best plan':26s}{'changed':>9s}{'given up':>10s}   " + "   ".join(f"{n:>26s}" for n in learners))
    for xp in XP_PRICES:
        for name, dragon in dragons.items():
            points = np.stack([score(kept[n], dragon, xp) for n in plans]).mean(2)
            scenes = np.arange(points.shape[1])
            best = points.argmax(0)
            row = {"xp": xp, "dragon": dragon, "best_plan": plans[int(points.mean(1).argmax())], "changed": round(float((best != ours).mean()), 3), "given_up": round(float((points[best, scenes] - points[ours, scenes]).mean()), 1), "ahead": {}}
            for n in learners:
                row["ahead"][n] = [round(v, 1) for v in interval((score(kept[n], dragon, xp) - score(kept[reference], dragon, xp)).mean(1))]
            rows.append(row)
            print(f"{'':{len(problem) + 2}s}{xp:5.2f}{name:>10s}{dragon:6.0f}   {row['best_plan']:26s}{row['changed']:9.0%}{row['given_up']:10.0f}   " + "   ".join(f"{a:+20.0f} ±{h:4.0f}" for a, h in row["ahead"].values()))
    return rows


def main() -> None:
    price = dragon_price()
    record = json.loads((V2 / "studies" / "rift_rewards" / "results" / "dragon_price.json").read_text(encoding="utf-8"))
    prices = {"none": 0.0, "mountain": float(record["shop"]["mountain"]), "ours": price, "hextech": float(record["shop"]["hextech"]), "wins say": float(record["wins_say"])}
    out = {"crossroads": table("crossroads", "mc1b_again_judged", {"none": 0.0}), "objective": table("objective", "mc2_judged", prices)}
    (RESULTS / "sensitivity.json").write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
