"""Runs the wave validation book in the engine and writes what the documents and the viewer read.

    python v2/studies/s2_waves/run_book.py
    python v2/studies/s2_waves/run_book.py --check

With --check it writes nothing: it runs every scenario and fails unless each measured
summary equals the one on record. The acceptance scripts run it that way.

Without it, writes artifacts/v2/s2/book_results.json (every scenario's summary and history, next to
the coarse model's prediction), v2/data/scenarios.json and v2/data/scenario_results.json
(the viewer's scenario library).
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

from book import SCENARIOS, summarize
from engine_run import run
from texts import PREDICTION, VERDICT

ROOT = Path(__file__).resolve().parents[3]
ARTIFACT = ROOT / "artifacts" / "v2" / "s2"
DATA = ROOT / "v2" / "data"


def clock(seconds) -> str:
    return "never" if seconds is None else f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def measured_text(m: dict) -> str:
    parts = []
    if m["fight_x_min"] is not None:
        parts.append(f"The fight's position ranged from x = {m['fight_x_min']} to {m['fight_x_max']}.")
    parts.append(f"Team 0 first reached team 1's tower at {clock(m['team0_reaches_tower_s'])}, team 1 reached team 0's at {clock(m['team1_reaches_tower_s'])}.")
    parts.append(f"Most minions alive at once: {m['max_count0']} for team 0, {m['max_count1']} for team 1.")
    parts.append(f"At the end: {m['final_count0']} minions with {m['end_hp0']} HP against {m['final_count1']} with {m['end_hp1']} HP. Outer towers: {m['tower_hp0']} and {m['tower_hp1']} HP.")
    return " ".join(parts)


def write(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8", newline="\n")


def check() -> int:
    recorded = json.loads((ARTIFACT / "book_results.json").read_text(encoding="utf-8"))
    changed = []
    for s in SCENARIOS:
        h = run(s)
        if summarize(h, h["tower_reach_x"]) != recorded[s.id]["engine"]:
            changed.append(s.id)
    if changed:
        print("FAILED: these scenarios no longer measure what is on record: " + ", ".join(changed))
        return 1
    print(f"the wave book: {len(SCENARIOS)} of {len(SCENARIOS)} scenarios measure what is on record")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        sys.exit(check())
    coarse = json.loads((ARTIFACT / "coarse_predictions.json").read_text(encoding="utf-8"))
    book, results = {}, {}
    for s in SCENARIOS:
        h = run(s)
        m = summarize(h, h["tower_reach_x"])
        book[s.id] = {"engine": m, "coarse": coarse[s.id], "digest": h["digest"]}
        results[s.id] = {"measured": measured_text(m), "verdict": VERDICT.get(s.id, "not yet judged"),
                         "history": {"every_s": 1, **{k: h[k] for k in ("front0", "front1", "count0", "count1", "hp0", "hp1", "tower0", "tower1")}}}
        print(f"{s.id:15s} fight x {m['fight_x_min']}..{m['fight_x_max']}  t0->tower {m['team0_reaches_tower_s']}  t1->tower {m['team1_reaches_tower_s']}"
              f"  max {m['max_count0']}/{m['max_count1']}  end {m['final_count0']}/{m['final_count1']} hp {m['end_hp0']}/{m['end_hp1']}  towers {m['tower_hp0']}/{m['tower_hp1']}  last death {m['last_death_s']}")
    write(ARTIFACT / "book_results.json", book)
    write(DATA / "scenarios.json", {"format": 1, "scenarios": [
        {k: v for k, v in (asdict(s) | {"prediction": PREDICTION[s.id]}).items() if v is not None} for s in SCENARIOS]})
    write(DATA / "scenario_results.json", {"format": 1, "results": results})
