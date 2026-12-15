"""The sensitivity sweep of stage S2: the book's scenarios under other values of the
constants that the reference does not document.

    python v2/studies/s2_waves/sweep.py

Each variant changes one group of ruleset values and reruns a subset of the book. The
table says, per scenario, which team reaches a tower first and when, and marks the cells
whose outcome differs from the base ruleset. Output: artifacts/v2/s2/sweep.json and
artifacts/v2/s2/sweep.md.
"""
from __future__ import annotations

import json
from pathlib import Path

from book import BY_ID, summarize
from engine_run import run

ARTIFACT = Path(__file__).resolve().parents[3] / "artifacts" / "v2" / "s2"

# name: (what it varies, overrides)
VARIANTS: dict[str, tuple[str, dict[str, int]]] = {
    "base": ("the base ruleset", {}),
    "retarget 0.5 s": ("minion.retarget_interval_ms 3000 -> 500", {"minion.retarget_interval_ms": 500}),
    "retarget 1 s": ("-> 1000", {"minion.retarget_interval_ms": 1000}),
    "retarget 6 s": ("-> 6000", {"minion.retarget_interval_ms": 6000}),
    "retarget never": ("-> one hour", {"minion.retarget_interval_ms": 3_600_000}),
    "separation slow": ("minion.separation_speed 350 -> 100", {"minion.separation_speed": 100}),
    "separation fast": ("-> 1000", {"minion.separation_speed": 1000}),
    "collide on gameplay radius": ("collision radii 36/36/56 -> 48/48/65 (O-27)", {"melee.collision_radius": 48, "caster.collision_radius": 48, "siege.collision_radius": 65}),
    "collide small": ("collision radii -> 20/20/30", {"melee.collision_radius": 20, "caster.collision_radius": 20, "siege.collision_radius": 30}),
    "caster acquisition 500": ("caster.acquisition_range 700 -> 500 (the wiki's value)", {"caster.acquisition_range": 500}),
    "acquisition 700 all": ("melee and siege acquisition 500 -> 700", {"melee.acquisition_range": 700, "siege.acquisition_range": 700}),
    "range centre to edge": ("attack ranges shortened by the attacker's radius", {"melee.attack_range": 62, "caster.attack_range": 502, "siege.attack_range": 235}),
    "windups -30%": ("minion windups 393/470/300 -> 275/329/210", {"melee.attack_windup_ms": 275, "caster.attack_windup_ms": 329, "siege.attack_windup_ms": 210}),
    "windups +30%": ("-> 511/611/390", {"melee.attack_windup_ms": 511, "caster.attack_windup_ms": 611, "siege.attack_windup_ms": 390}),
    "caster missile 450": ("caster.missile_speed 650 -> 450", {"caster.missile_speed": 450}),
    "caster missile 850": ("-> 850", {"caster.missile_speed": 850}),
    "tower windup 0": ("tower.attack_windup_ms 167 -> 0", {"tower.attack_windup_ms": 0}),
    "tower windup 400": ("-> 400", {"tower.attack_windup_ms": 400}),
    "grace at 35%": ("minion.grace_hp_share 0.35% -> 35%", {"minion.grace_hp_share": 3500}),
    "grace off": ("-> 0", {"minion.grace_hp_share": 0}),
    "lookahead 300": ("minion.march_lookahead 600 -> 300", {"minion.march_lookahead": 300}),
    "lookahead 1200": ("-> 1200", {"minion.march_lookahead": 1200}),
    "lane half-width 400": ("lane.half_width 600 -> 400", {"lane.half_width": 400}),
    "tower on the path": ("tower y offsets 321/348 -> 0", {"lane.outer_tower_y": 0, "lane.inner_tower_y": 0}),
    "first upgrade at 2:00": ("minion.upgrade_first_ms 30000 -> 120000, so wave 1 has base stats", {"minion.upgrade_first_ms": 120000}),
    "tower shots 40/60/12%": ("tower shot shares 45/70/14% -> 40/60/12%", {"melee.tower_shot_share": 4000, "caster.tower_shot_share": 6000, "siege.tower_shot_share": 1200}),
}
SCENARIOS = ["fight-6v6", "fight-7v6", "neutral", "nudge", "plus-1-caster", "crash-1-wave", "siege-crash", "hold-0", "hold-3", "hold-6"]
SECONDS = {"neutral": 600, "nudge": 600, "plus-1-caster": 600, "crash-1-wave": 600, "siege-crash": 600}


def outcome(scenario_id: str, m: dict, h: dict) -> tuple[str, str]:
    """A coarse class, and the cell text. Two runs agree when their classes are equal."""
    c0, c1 = h["count0"], h["count1"]
    if scenario_id.startswith("fight"):
        # The moment one side is gone. Later the survivors walk into the tower and die too.
        end = next((t for t in range(1, len(c0)) if c0[t] == 0 or c1[t] == 0), len(c0) - 1)
        winner = "draw" if c0[end] == c1[end] else ("team 0" if c0[end] > c1[end] else "team 1")
        left = max(c0[end], c1[end])
        return f"{winner}, {left} left", f"{winner}, {left} left with {h['hp0'][end] + h['hp1'][end]} HP at {end} s"
    t0, t1 = m["team0_reaches_tower_s"], m["team1_reaches_tower_s"]
    if t0 is None and t1 is None:
        return "no tower reached", f"no tower reached, x {m['fight_x_min']}..{m['fight_x_max']}, peak {m['max_count0']}"
    first = "team 0" if t1 is None or (t0 is not None and t0 <= t1) else "team 1"
    when = t0 if first == "team 0" else t1
    other = t1 if first == "team 0" else t0
    back = "no return" if other is None else f"return {other // 30 * 30} s"
    return f"{first} first {when // 30 * 30} s, {back}", f"{first} first at {when} s, the other at {other} s, towers {m['tower_hp0']}/{m['tower_hp1']}"


if __name__ == "__main__":
    table, failures = {}, []
    for name, (_, overrides) in VARIANTS.items():
        table[name] = {}
        for sid in SCENARIOS:
            scenario = BY_ID[sid]
            if any(k in scenario.ruleset for k in overrides):
                table[name][sid] = {"class": "n/a", "text": "the scenario sets this value itself"}
                continue
            try:
                h = run(scenario, overrides, SECONDS.get(sid))
            except RuntimeError as error:
                failures.append(f"{name} / {sid}: {error}")
                table[name][sid] = {"class": "failed", "text": str(error)}
                continue
            cls, text = outcome(sid, summarize(h, h["tower_reach_x"]), h)
            table[name][sid] = {"class": cls, "text": text}
        print(name, {k: v["class"] for k, v in table[name].items()}, flush=True)
    (ARTIFACT / "sweep.json").write_text(json.dumps({"variants": {k: v[0] for k, v in VARIANTS.items()}, "table": table, "failures": failures}, indent=1) + "\n", encoding="utf-8", newline="\n")
    lines = ["| Variant | What changes | " + " | ".join(SCENARIOS) + " | Changed |", "|---|---|" + "---|" * (len(SCENARIOS) + 1)]
    for name, (what, _) in VARIANTS.items():
        cells, changed = [], 0
        for sid in SCENARIOS:
            cell = table[name][sid]
            differs = name != "base" and cell["class"] not in ("n/a", table["base"][sid]["class"])
            changed += differs
            cells.append(("**" + cell["class"] + "**") if differs else cell["class"])
        lines.append(f"| {name} | {what} | " + " | ".join(cells) + f" | {changed} |")
    (ARTIFACT / "sweep.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
