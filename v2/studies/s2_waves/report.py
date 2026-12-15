"""Prints the numbers that docs/v2/wave_results.md quotes, from the recorded histories.

    python v2/studies/s2_waves/report.py
"""
from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data" / "scenario_results.json"
REACH = 1133.4  # where a tower's reach along the lane begins


def episodes(times: list[int]) -> list[int]:
    """The start of each run of seconds, where runs are more than 20 s apart."""
    return [t for i, t in enumerate(times) if i == 0 or t - times[i - 1] > 20]


if __name__ == "__main__":
    results = json.loads(DATA.read_text(encoding="utf-8"))["results"]
    for sid, r in results.items():
        h = r["history"]
        f0, f1, c0, c1, hp0, hp1 = (h[k] for k in ("front0", "front1", "count0", "count1", "hp0", "hp1"))
        n = len(f0)
        line = [f"{sid:15s}"]
        if sid.startswith("fight"):
            end = next(t for t in range(1, n) if c0[t] == 0 or c1[t] == 0)
            line.append(f"decided by {end} s: {c0[end]} with {hp0[end]} HP against {c1[end]} with {hp1[end]} HP")
        else:
            at0 = episodes([t for t in range(n) if c0[t] and f0[t] >= REACH])
            at1 = episodes([t for t in range(n) if c1[t] and f1[t] <= -REACH])
            mirror = all(f0[t] == -f1[t] and c0[t] == c1[t] for t in range(n))
            line.append(f"team 0 at team 1's tower from {at0}, team 1 at team 0's from {at1}, peak {max(c0)}/{max(c1)}, mirror {mirror}, towers {h['tower0'][-1]}/{h['tower1'][-1]}")
        if sid.startswith("hold"):
            mid = [(f0[t] + f1[t]) / 2 for t in range(n)]
            left = next((t for t in range(1, n) if not (-1134 < mid[t] < -700)), None)
            line.append(f"fight midpoint left the band at {left} s")
        print(" ".join(line))
    h = results["neutral"]["history"]
    print("neutral peak before 14:00:", max(h["count0"][:840]), "after:", max(h["count0"][840:]))
    h = results["after-14"]["history"]
    print("after-14 peak before 14:00:", max(h["count0"][:840]), "after:", max(h["count0"][840:]))
