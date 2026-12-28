"""Runs the lane book in the engine and writes what the documents and the viewer read.

    python v2/studies/s3_lane/run_lane_book.py
    python v2/studies/s3_lane/run_lane_book.py --check

With --check it writes nothing: it runs every scenario and fails unless each summary equals
the one on record. The acceptance script runs it that way.

Without it, writes lane_book_results.json into the artifacts folder below (every scenario's summary and
digest), v2/data/scenarios_s3.json and v2/data/scenario_results_s3.json (the viewer's library).
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

from lane_book import SCENARIOS, TICKS
from lane_run import run, summarize
from lane_texts import VERDICT

ROOT = Path(__file__).resolve().parents[3]
# Mechanics version 4, with kill gold and experience. The record of version 3 stays in artifacts/v2/s3 (decision D-131).
ARTIFACT = ROOT / "artifacts" / "v2" / "f0" / "lane_book_mechanics_4"
DATA = ROOT / "v2" / "data"


def clock(seconds) -> str:
    return "never" if seconds is None else f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def extras(scenario_id: str, r: dict) -> dict:
    """Scenario-specific numbers that a prediction names."""
    champ = r["champ"]
    out: dict = {}
    if scenario_id == "recall-return":
        x = champ["x"][0]
        out["at_fountain_tick"] = next(t for t, v in enumerate(x) if t > 30 and v <= -9799.0)
        out["back_tick"] = next(t for t, v in enumerate(x) if t > out["at_fountain_tick"] and v >= -1000.5)
    if scenario_id == "tower-dive":
        kinds = [k % 10 for k in r["tower_target_kind"]]  # team 1's outer tower
        hp1 = champ["hp"][1]
        out["first_hit_on_champion1_tick"] = next((t for t in range(1, len(hp1)) if hp1[t] < hp1[t - 1]), None)
        out["tower_turns_tick"] = next((t for t, k in enumerate(kinds) if k == 3), None)
        hp0 = champ["hp"][0]
        out["tower_shots_taken"] = sum(1 for a, b in zip(hp0, hp0[1:]) if a - b > 10_000)
        out["died_tick"] = next((t for t in range(1, len(hp0)) if champ["alive"][0][t] == 0), None)
    if scenario_id.startswith("hold-"):
        lane, reach = r["lane"], r["tower_reach_x"]
        # The fight is inside the tower's reach when team 1's foremost minion is.
        out["fight_enters_tower0_s"] = next((s for s, (x, n) in enumerate(zip(lane["front1"], lane["count1"])) if n > 0 and x <= -reach), None)
    return out


def measured_text(m: dict) -> str:
    parts = []
    for team in (0, 1):
        share = m[f"cs_share{team}"]
        parts.append(f"Champion {team}: creep score {m[f'cs{team}']}" + (f" ({share:.0%} of the {m[f'died{1 - team}']} enemy minions that died)" if share is not None else "") +
                     f", {m[f'gold{team}']} gold, level {m[f'level{team}']}, lost {m[f'hp_lost{team}']} HP, died {m[f'deaths{team}']} times.")
    parts.append(f"Team 0's wave first stood in team 1's tower range at {clock(m['team0_wave_at_tower1_s'])}, team 1's in team 0's at {clock(m['team1_wave_at_tower0_s'])}. "
                 f"Outer towers at the end: {m['tower_hp0']} and {m['tower_hp1']} HP.")
    for key, value in m.items():
        if key.endswith("_tick") and value is not None:
            parts.append(f"{key.removesuffix('_tick').replace('_', ' ')}: tick {value} ({value / TICKS:.2f} s).")
    if "fight_enters_tower0_s" in m:
        parts.append(f"The fight entered the reach of team 0's tower at {clock(m['fight_enters_tower0_s'])}.")
    if "tower_shots_taken" in m:
        parts.append(f"Champion 0 took {m['tower_shots_taken']} tower shots.")
    return " ".join(parts)


def measure(s) -> tuple[dict, dict]:
    r = run(s)
    return summarize(r) | extras(s.id, r), r


def write(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8", newline="\n")


def check() -> int:
    recorded = json.loads((ARTIFACT / "lane_book_results.json").read_text(encoding="utf-8"))
    changed = [s.id for s in SCENARIOS if measure(s)[0] != recorded[s.id]["engine"]]
    if changed:
        print("FAILED: these scenarios no longer measure what is on record: " + ", ".join(changed))
        return 1
    print(f"the lane book: {len(SCENARIOS)} of {len(SCENARIOS)} scenarios measure what is on record")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        sys.exit(check())
    book, results = {}, {}
    for s in SCENARIOS:
        m, r = measure(s)
        book[s.id] = {"engine": m, "digest": r["digest"]}
        lane = r["lane"]
        results[s.id] = {"measured": measured_text(m), "verdict": VERDICT.get(s.id, "not yet judged"),
                         "history": {"every_s": 1, **{k: lane[k] for k in ("front0", "front1", "count0", "count1", "hp0", "hp1", "tower0", "tower1")}}}
        print(f"{s.id:22s} " + " ".join(f"{k}={v}" for k, v in m.items()))
    ARTIFACT.mkdir(parents=True, exist_ok=True)
    write(ARTIFACT / "lane_book_results.json", book)
    write(DATA / "scenarios_s3.json", {"format": 1, "scenarios": [
        {k: v for k, v in asdict(s).items() if v is not None or k == "play_as"} | {"bots": list(s.bots)} for s in SCENARIOS]})
    write(DATA / "scenario_results_s3.json", {"format": 1, "results": results})
