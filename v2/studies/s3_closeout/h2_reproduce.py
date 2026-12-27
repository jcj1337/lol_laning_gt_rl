"""Reproduces the H-2 numbers of docs/v2/lane_results.md, through the lane book's own runner and through this study's harness."""
import sys
from pathlib import Path

import lanesim

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "s3_lane"))
import lane_book  # noqa: E402
import lane_run  # noqa: E402

from h2_common import measure, row, run, trace  # noqa: E402

print("lane book runner (team1_wave_at_tower0_s, cs0, hp_lost0):")
for s in lane_book.SCENARIOS:
    if s.id.startswith("hold-"):
        r = lane_run.run(s)
        m = lane_run.summarize(r)
        print(f"  {s.id:<16} entered {m['team1_wave_at_tower0_s']}  cs {m['cs0']}  hp_lost {m['hp_lost0']}  tower_reach_x {r['tower_reach_x']:.1f}")

print("this study's harness:")
for extra in (1, 3):
    r = run(extra, bot=lanesim.BotKind.LAST_HITTER)
    print(row(f"hold-{extra} built-in last_hitter", measure(r)))
    r0 = run(extra, champ_x=None)
    print(row(f"hold-{extra} no champion", measure(r0)))
    if extra == 1:
        print(" hold-1 no champion, every 5 s:")
        print(trace(r0))
        print(" hold-1 built-in last_hitter, every 2 s to 30 s:")
        print(trace(r, every=2, upto=30))
