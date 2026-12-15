"""Runs the coarse model on every scenario of the book and writes its numbers.

    python v2/studies/s2_waves/predict.py

Output: artifacts/v2/s2/coarse_predictions.json. These are the numeric predictions of
docs/v2/wave_model.md. They are made before the engine runs any scenario.
"""
from __future__ import annotations

import json
from pathlib import Path

from book import SCENARIOS, TICKS, by_tick, summarize
from coarse import Lane

OUT = Path(__file__).resolve().parents[3] / "artifacts" / "v2" / "s2" / "coarse_predictions.json"


def run(scenario) -> tuple[dict, float]:
    lane = Lane(scenario.ruleset)
    script = by_tick(scenario)
    seconds = scenario.start_s + scenario.duration_s
    h = {"front0": [], "front1": [], "count0": [], "count1": []}
    last_death, living = None, 0
    for tick in range(seconds * TICKS + 1):
        for c in script.get(tick, []):
            if c["op"] == "place":
                lane.place(c["team"], c["kind"], c["x"])
            else:
                unit = lane.find(c["team"], c["serial"])
                if unit is None:
                    raise RuntimeError(f"{scenario.id}: tick {tick} names a minion that is not alive")
                unit.hp -= unit.hp if c["op"] == "remove" else c["amount"] / 100
                lane.units = [u for u in lane.units if u.hp > 0]
        if tick % TICKS == 0:
            h["front0"].append(lane.front(0)); h["front1"].append(lane.front(1))
            h["count0"].append(lane.count(0)); h["count1"].append(lane.count(1))
        if len(lane.units) < living:
            last_death = round(tick / TICKS, 1)
        living = len(lane.units)
        lane.step()
    h["tower_hp0"], h["tower_hp1"] = round(lane.tower_hp[0]), round(lane.tower_hp[1])
    h["end_hp0"] = round(sum(u.hp for u in lane.units if u.team == 0)); h["end_hp1"] = round(sum(u.hp for u in lane.units if u.team == 1))
    h["last_death_s"] = last_death
    return h, lane.tower_x - lane.tower_reach


if __name__ == "__main__":
    out = {}
    for s in SCENARIOS:
        history, reach_x = run(s)
        out[s.id] = summarize(history, reach_x)
        m = out[s.id]
        print(f"{s.id:15s} fight x {m['fight_x_min']}..{m['fight_x_max']}  t0->tower {m['team0_reaches_tower_s']}  t1->tower {m['team1_reaches_tower_s']}"
              f"  max {m['max_count0']}/{m['max_count1']}  end {m['final_count0']}/{m['final_count1']} hp {m['end_hp0']}/{m['end_hp1']}  towers {m['tower_hp0']}/{m['tower_hp1']}  last death {m['last_death_s']}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
