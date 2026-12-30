"""Puts the 63 claims of the five confirming books side by side (docs/v2/sev1.md, appendix A), lists what moved a decision in both books, and ranks the plans
by measure and horizon. It plays nothing.

    "$LANESIM_PY" studies/sev1/verdicts.py        # the tables in Markdown, and results/{claims,movers,rankings}.json

With 63 claims some intervals miss zero by luck. Holm's correction says which ones would still stand at 5% for all of them together.
"""

import json
import math

from playout import RESULTS
from reading import SMALL
from scenarios import CLAIMS
from study import Z, Z_LOOK

UNITS = {"gold": "gold", "xp": "XP", "dragons": "dragons", "own minions": "minions", "own deaths": "deaths", "their deaths": "deaths", "gold from monsters": "gold", "their monsters": "gold"}


def two_sided(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def holm(p: dict[str, float], level: float = 0.05) -> set[str]:
    """The claims that differ from zero when all are judged together."""
    out: set[str] = set()
    for n, name in enumerate(sorted(p, key=p.__getitem__)):
        if p[name] > level / (len(p) - n):
            break
        out.add(name)
    return out


def gather() -> list[dict]:
    rows = []
    for scenario, claims in CLAIMS.items():
        first, second = ({c["code"]: c for c in json.loads((RESULTS / f"{kind}_{scenario}.json").read_text(encoding="utf-8"))["claims"]} for kind in ("explore", "confirm"))
        for claim in sorted(claims, key=lambda c: int(c.code[1:])):
            new = second[claim.code]
            value, half = new["value"]
            rows.append({"scenario": scenario, "code": claim.code, "says": claim.says, "found": claim.found, "measure": claim.measure, "second": claim.second, "sign": claim.sign, "value": value, "half": half, "verdict": new["verdict"],
                         "scenes": new["scenes"], "exploring": first.get(claim.code, {}).get("value"), "exploring said": first.get(claim.code, {}).get("verdict"), "p": two_sided(value * Z_LOOK / half)})
    stands = holm({r["code"]: r["p"] for r in rows})
    return [r | {"stands among all": r["code"] in stands} for r in rows]


def movers() -> list[dict]:
    """Circumstances whose first and last level change a plan's lead, with the same sign in both books.

    A list to look for causes in, and no second test: S8, I9, I10 and P12 are claims about some of the same differences. The
    difference has to pass its interval in the exploring book and 2.67 standard errors in the confirming one. Of about 350 such
    differences luck alone would pass 0.05. Having passed, they look a little larger than they are. What only the levels between
    do, as with the answer of the enemy mid laner, is not in it."""
    out = []
    for scenario in CLAIMS:
        first, second = (json.loads((RESULTS / f"{kind}_{scenario}.json").read_text(encoding="utf-8"))["by circumstance"] for kind in ("explore", "confirm"))
        for name, levels in second.items():
            low, high = list(levels)[0], list(levels)[-1]
            for measure in ("gold", "xp"):
                for plan in levels[low][measure]:
                    (a, sa), (b, sb) = (difference(book[name][low][measure][plan], book[name][high][measure][plan]) for book in (first, second))
                    if abs(a) > sa and abs(b) > sb * 2.67 / Z and a * b > 0:
                        out.append({"scenario": scenario, "circumstance": name, "from": low, "to": high, "measure": measure, "plan": plan, "at first level": second[name][low][measure][plan], "at last level": second[name][high][measure][plan], "difference": [round(b), round(sb)], "exploring": [round(a), round(sa)]})
    return out


def rankings() -> dict[str, dict[str, list[list]]]:
    """The plans of each confirming book from highest to lowest, for each measure and horizon, with their leads over the reference and the intervals.

    Plans whose intervals overlap are not in a proven order."""
    out: dict[str, dict[str, list[list]]] = {}
    for scenario in CLAIMS:
        book = json.loads((RESULTS / f"confirm_{scenario}.json").read_text(encoding="utf-8"))
        plans = book["plans"]
        rows = {f"{measure} at {second} s": {name: plan["lead"][measure][second] if "lead" in plan else [0.0, 0.0] for name, plan in plans.items()} for measure in ("gold", "xp", "own gold") for second in ("60", "120", "180", "300")}
        out[scenario] = {row: [[name, *leads[name]] for name in sorted(leads, key=lambda n: -leads[n][0])] for row, leads in rows.items()}
    return out


def difference(low: list[float], high: list[float]) -> tuple[float, float]:
    return high[0] - low[0], math.hypot(low[1], high[1])


def digits(measure: str) -> int:
    return 0 if SMALL.get(measure, 100.0) > 20 else 1 if SMALL.get(measure, 100.0) >= 1 else 2


def main() -> None:
    rows = gather()
    (RESULTS / "claims.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n")
    for scenario in CLAIMS:
        print(f"\n### {scenario}\n\n| | Claim | Difference | Exploring | Verdict |\n|---|---|---:|---:|---|")
        for r in (r for r in rows if r["scenario"] == scenario):
            d = digits(r["measure"])
            unit = UNITS[r["measure"]] + ("" if r["second"] == 300 else f" at {r['second']} s")
            before = "" if r["exploring"] is None else f"{r['exploring'][0]:+.{d}f}"
            print(f"| {r['code']}{'*' if r['found'] else ''} | {r['says']} | {r['value']:+.{d}f} ±{r['half']:.{d}f} {unit} | {before} | {r['verdict'].capitalize()}{'' if r['stands among all'] or 'ed' not in r['verdict'] else ' (not after Holm)'} |")
    moved = movers()
    (RESULTS / "movers.json").write_text(json.dumps(moved, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("\n### what moved a decision in both books\n\n| Decision | Circumstance | Plan | Measure | Lead at the first level | Lead at the last level |\n|---|---|---|---|---:|---:|")
    for r in moved:
        print(f"| {r['scenario']} | {r['circumstance']}: {r['from']} to {r['to']} | {r['plan']} | {r['measure']} | {r['at first level'][0]:+.0f} ±{r['at first level'][1]:.0f} | {r['at last level'][0]:+.0f} ±{r['at last level'][1]:.0f} |")
    ranked = rankings()
    (RESULTS / "rankings.json").write_text(json.dumps(ranked, indent=1) + "\n", encoding="utf-8", newline="\n")
    for scenario, orders in ranked.items():
        print(f"\n### the plans of {scenario} from highest to lowest\n\n| Measure | |\n|---|---|")
        for row, order in orders.items():
            print(f"| {row} | {', '.join(f'{name} {value:+.0f} ±{half:.0f}' for name, value, half in order)} |")
    for found in (False, True):
        some = [r for r in rows if r["found"] == found]
        count = {v: sum(r["verdict"] == v for r in some) for v in sorted({r["verdict"] for r in some})}
        print(f"\n{'found in the exploratory book' if found else 'written before any value'}: {len(some)} claims, {count}, {sum(r['stands among all'] for r in some)} differ from zero after Holm's correction for all {len(rows)}")


if __name__ == "__main__":
    main()
