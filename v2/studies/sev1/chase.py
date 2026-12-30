"""How near a roaming mid laner gets to its targets, second by second (docs/v2/sev1.md section 8.1). It plays the first minute only.

    "$LANESIM_PY" studies/sev1/chase.py

Written after "roam with a hold" had moved less than expected: single games showed that our mid laner often never came near
enough to hold anybody. The scenes are the first ones of the target "roam best case", and as many with nothing fixed.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import compute
import moments as m
import numpy as np
from belief import dice_at
from playout import BOTH_REACT, JUDGE, RESULTS, TICKS, Leader, Now, draw_scene, future, orders_of, scene_state
from scenarios import SCENARIOS
from study import bench_for
from targeted import BEST_CASE, CLOSE, FIRST_SCENE, REACH

from lanesim.rift import RiftGame

SCENES, SECONDS = 400, 60
PAIR, HUNTERS = (m.THEIR_CARRY, m.THEIR_SUPPORT), (m.OUR_MID, m.OUR_CARRY, m.OUR_SUPPORT)


def follow(bench: Any, scenario: Any, scene: Any, dice: int) -> dict[str, float]:
    """One roam that begins at once. `inf` stands for never."""
    game = RiftGame(bench.setup, 1)
    game.restore(future(scene_state(bench.setup, scenario, scene, bench.bank), dice, scenario, scene, JUDGE, 0))
    leader = Leader(orders_of(bench.setup, scenario, scene, "roam now"))
    nearest, in_reach, close, together, turned = np.inf, np.inf, np.inf, np.inf, np.inf
    alive = game.champions()[list(PAIR), m.CHAMPION["deaths"]].sum()
    for second in range(SECONDS):
        now = Now(game, second)
        there = [foe for foe in PAIR if now.alive[foe]]
        for foe in there:
            mid = now.apart(m.OUR_MID, now.places[foe]) if now.alive[m.OUR_MID] else np.inf
            nearest = min(nearest, mid)
            in_reach = min(in_reach, second) if mid <= REACH else in_reach
            close = min(close, second) if mid <= CLOSE else close
            if mid <= CLOSE and any(now.alive[s] and now.apart(s, now.places[foe]) <= REACH for s in HUNTERS):
                together = min(together, second)
        if there and min(now.health(foe) for foe in there) < 0.32:
            turned = min(turned, second)
        game.play(TICKS, leader.jobs(now), styles=BOTH_REACT, gather=False)
    died = game.champions()[list(PAIR), m.CHAMPION["deaths"]].sum() - alive
    return {"nearest": nearest, "in reach": in_reach, "close": close, "together": together, "below 32%": turned, "died": float(died > 0)}


def main() -> None:
    scenario, out = SCENARIOS["roam"], {}
    with compute.simulation("chase", 5.0) as clock:
        bench = bench_for(scenario, "confirm")
        dice = dice_at(bench.setup)
        for name, fixed in (("best case", BEST_CASE), ("drawn", {})):
            scenes = [draw_scene(scenario, FIRST_SCENE + n, len(bench.bank), fixed) for n in range(SCENES)]
            with ThreadPoolExecutor(8) as pool:
                rows = list(pool.map(lambda scene: follow(bench, scenario, scene, dice), scenes))
            of = {key: np.array([row[key] for row in rows]) for key in rows[0]}
            share = lambda at: round(float(np.mean(at)), 3)  # noqa: E731
            out[name] = {
                "scenes": SCENES,
                f"our mid laner comes within {CLOSE:.0f} of a target": share(np.isfinite(of["close"])),
                f"within {REACH:.0f}, near enough to attack": share(np.isfinite(of["in reach"])),
                "nearest it comes, median": round(float(np.median(of["nearest"]))),
                "the first second it is close, median": round(float(np.median(of["close"][np.isfinite(of["close"])]))),
                "a target was below 32% HP before that": share(of["below 32%"][np.isfinite(of["close"])] < of["close"][np.isfinite(of["close"])]),
                f"one of our three is within {REACH:.0f} while our mid laner is close": share(np.isfinite(of["together"])),
                "a target died within 60 s": share(of["died"] > 0),
                "died, of those that our mid laner reached": share(of["died"][np.isfinite(of["in reach"])] > 0),
                "died, of those that it did not reach": share(of["died"][~np.isfinite(of["in reach"])] > 0),
            }
        clock.notes |= {"scenes": 2 * SCENES}
    (RESULTS / "chase.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
