"""The table and the counts of docs/v2/macro_results.md, from the record of run.py.

    "$LANESIM_PY" studies/rift_macro/tables.py              # results/decisions.json
    "$LANESIM_PY" studies/rift_macro/tables.py other.json   # another record of the same study

The last lines need the raw values of run.py in runs/v2/rift_macro, which are not in the repository.
"""

import json
import sys
from itertools import combinations

import numpy as np
from run import HORIZONS, MARGIN, MEASURES, POLICIES, RAW, SUMMARY, interval
from situations import SITUATIONS

from lanesim.rift.rewards import XP_IN_GOLD


def is_sure(row: dict) -> bool:
    return row["ahead_by"] > max(row["half_interval"], MARGIN)


def table(record: dict, at: str = "300") -> None:
    print("| Situation | Usual advice | We expected | Best by policy (sure *) | Sure in | The advice loses |")
    print("|---|---|---|---|---:|---:|")
    for entry in record["situations"]:
        rows = {p: entry["policies"][p]["against the best"][at]["gold_xp"] for p in POLICIES}
        answers = [r["best"] for r in rows.values()]
        shown = f"**{answers[0]}**" if len(set(answers)) == 1 else ", ".join(r["best"] + ("*" if is_sure(r) else "") for r in rows.values())
        losses = [r["advice_loses"] for r in rows.values()]
        print(f"| {entry['name']} | {entry['advice']} | {entry['expected']} | {shown} | {sum(map(is_sure, rows.values()))} | {min(losses):.0f} to {max(losses):.0f} |")


def counts(record: dict) -> None:
    cells = {(e["name"], p, h, m): e["policies"][p]["against the best"][str(h)][m] for e in record["situations"] for p in POLICIES for h in HORIZONS for m in MEASURES[:4]}
    names = [e["name"] for e in record["situations"]]
    best = {key: row["best"] for key, row in cells.items()}

    def answers(name: str, horizons: tuple[int, ...]) -> set[str]:
        return {best[name, p, h, "gold_xp"] for p in POLICIES for h in horizons}

    print("the same best for every policy at 300 s:", [n for n in names if len(answers(n, (300,))) == 1])
    print("the same best for every policy and horizon:", [n for n in names if len(answers(n, HORIZONS)) == 1])
    print("surely best for every policy at 300 s:", [n for n in names if len(answers(n, (300,))) == 1 and all(is_sure(cells[n, p, 300, "gold_xp"]) for p in POLICIES)])
    held = {e["name"]: answers(e["name"], (300,)) for e in record["situations"]}
    print("expectation held for every policy, for some, for none:",
          [sum(1 for e in record["situations"] if test(e["expected"], held[e["name"]])) for test in (lambda x, a: a == {x}, lambda x, a: x in a and len(a) > 1, lambda x, a: x not in a)])
    print("advice best for every policy:", [e["name"] for e in record["situations"] if held[e["name"]] == {e["advice"]}])
    turns = [(n, p, a, b) for n in names for p in POLICIES for a, b in combinations(HORIZONS, 2)
             if is_sure(cells[n, p, a, "gold_xp"]) and is_sure(cells[n, p, b, "gold_xp"]) and best[n, p, a, "gold_xp"] != best[n, p, b, "gold_xp"]]
    print("a sure answer that turns into another sure one at a later horizon:", turns)
    clash = [(n, p, q) for n in names for p, q in combinations(POLICIES, 2)
             if is_sure(cells[n, p, 300, "gold_xp"]) and is_sure(cells[n, q, 300, "gold_xp"]) and best[n, p, 300, "gold_xp"] != best[n, q, 300, "gold_xp"]]
    print("two policies that are sure of different answers at 300 s:", clash)
    other = [(key, best[key] == best[(*key[:3], "gold_xp")]) for key in cells if key[3] != "gold_xp"]
    print(f"the other scores choose the same: {sum(same for _, same in other)} of {len(other)}")


def from_raw() -> None:
    if not RAW.exists():
        return
    raw = np.load(RAW)
    rows = raw["rows"].astype(float)
    gold, both = MEASURES.index("gold"), MEASURES.index("gold_xp")
    changed = []
    for k, s in enumerate(SITUATIONS):
        for policy in POLICIES:
            gain = {}
            for option in s.options:
                own = rows[(raw["situation"] == k) & (raw["option"] == option) & (raw["policy"] == policy)]
                rise = own[:, 300 // 10] - own[:, 0]
                gain[option] = (rise[:, both], rise[:, gold] + 1.5 / XP_IN_GOLD * (rise[:, both] - rise[:, gold]))
            cheap, dear = (max(gain, key=lambda o, i=i: gain[o][i].mean()) for i in (0, 1))
            if cheap != dear:
                lead, half = interval(gain[cheap][0] - gain[dear][0])
                changed.append(f"{s.name}, {policy}: {cheap} to {dear} (was ahead by {lead:.0f} ± {half:.0f})")
    print(f"XP at 1.5 gold in place of {XP_IN_GOLD}: another best in {len(changed)} of {len(SITUATIONS) * len(POLICIES)}")
    print("\n".join("  " + c for c in changed))


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else SUMMARY
    with open(path, encoding="utf-8") as file:
        summary = json.load(file)
    print("ruleset", summary["ruleset"])
    table(summary)
    counts(summary)
    if path == SUMMARY:
        from_raw()
