"""Puts the 63 claims of the five confirming books side by side (docs/v2/sev1.md, appendix A). It plays nothing.

    "$LANESIM_PY" studies/sev1/verdicts.py        # the tables in Markdown, and results/claims.json

With 63 claims some intervals miss zero by luck. Holm's correction says which ones would still stand at 5% for all of them together.
"""

import json
import math

from playout import RESULTS
from reading import SMALL
from scenarios import CLAIMS
from study import Z_LOOK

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
    for found in (False, True):
        some = [r for r in rows if r["found"] == found]
        count = {v: sum(r["verdict"] == v for r in some) for v in sorted({r["verdict"] for r in some})}
        print(f"\n{'found in the exploratory book' if found else 'written before any value'}: {len(some)} claims, {count}, {sum(r['stands among all'] for r in some)} differ from zero after Holm's correction for all {len(rows)}")


if __name__ == "__main__":
    main()
