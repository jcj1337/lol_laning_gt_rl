"""The first jungle clear against the times that match trackers publish (docs/v2/rift_reference.md, section on the first clear).

One value of the jungler has no source: `role.jungle.monster_share`, how much more damage it does to
monsters than its level gives. It stands for abilities that are not modelled.

We first set it by the FIRST camp alone, because that camp is one monster and nothing but damage per
second decides when it dies. The other five camps were to be the check. The check failed: the share that
fits the first camp (1.6 to 1.7) has the last camp dead 15 to 22 s after the trackers' median. So the value
is now the one that fits the six times together best, on a grid of 0.1. That is a fit to six published
times, and the full clear is one of them, so it is no longer a prediction.

    "$LANESIM_PY" studies/rift_map/first_clear.py           # from v2/, a few seconds
    "$LANESIM_PY" studies/rift_map/first_clear.py --check   # compares with the record instead of writing it
"""

import json
import sys
from pathlib import Path

import numpy as np

from lanesim import rift

V2 = Path(__file__).resolve().parents[2]
RECORD = Path(__file__).with_name("first_clear.json")
ALONE = {"game.champion_top": 0, "game.champion_mid": 0, "game.champion_carry": 0, "game.champion_support": 0, "game.lane_top": 0, "game.lane_mid": 0, "game.lane_bot": 0}
ORDER = ("blue", "gromp", "wolves", "raptors", "red", "krugs")
# Seconds at which each camp is dead, patch 26.24, read on 2026-12-29 from
# https://metabot.gg/en/league/champion/<Name>/jungle-path: blue side, the blue buff first.
TRACKED = {
    "Karthus": (75, 95, 117, 135, 149, 167), "Hecarim": (78, 97, 119, 137, 152, 170), "Shyvana": (76, 95, 117, 136, 153, 172),
    "Diana": (77, 97, 119, 138, 153, 172), "Graves": (78, 98, 120, 139, 156, 175), "Nidalee": (80, 100, 124, 143, 159, 178),
}
SHARES = (23000, 22000, 21000, 20000, 19000, 18000, 17000, 16000)


def clear(share: int) -> list[float]:
    """When each camp is dead, for a jungler that goes in ORDER."""
    game = rift.RiftGame(rift.load_setup(V2 / "data", ALONE | {"role.jungle.monster_share": share}), 1)
    times = []
    for camp in range(6):
        jobs = [None] * 10
        jobs[1] = (rift.Task.CLEAR, camp, 0.0, 0.0)
        jobs[6] = (rift.Task.REST, 0, 0.0, 0.0)
        seen = False
        while game.tick < 300 * 30:
            game.play(2, jobs)
            alive = game.camps()[camp, 0] > 0
            if seen and not alive:
                break
            seen = seen or alive
        times.append(game.tick / 30.0)
    return times


def main() -> None:
    tracked = np.array(list(TRACKED.values()), dtype=float)
    middle = np.median(tracked, axis=0)
    present = int(next(line.split("=")[1] for line in (V2 / "data/rift/rules.toml").read_text(encoding="utf-8").split("[role.jungle]")[1].splitlines() if line.startswith("monster_share")))
    print("camp dead at (s)     " + "".join(f"{c:>9s}" for c in ORDER) + "   after the first   root mean square")
    print("trackers, median     " + "".join(f"{x:9.1f}" for x in middle) + f"{middle[-1] - middle[0]:12.1f}")
    print(f"trackers, range      " + "".join(f"{f'{lo:.0f}-{hi:.0f}':>9s}" for lo, hi in zip(tracked.min(0), tracked.max(0), strict=True)))
    ours = {share: clear(share) for share in sorted({*SHARES, present}, reverse=True)}
    misses = {share: float(np.sqrt(np.mean((np.array(times) - middle) ** 2))) for share, times in ours.items()}
    for share, times in ours.items():
        print(f"share {share / 10000:.2f}{' (set)' if share == present else '':9s}" + "".join(f"{x:9.1f}" for x in times) + f"{times[-1] - times[0]:12.1f}{misses[share]:17.1f}")
    print(f"best fit to the six times: {min(misses, key=misses.get) / 10000:.1f}")
    out = {"order": ORDER, "tracked_median": middle.tolist(), "tracked": TRACKED, "ours": {str(k): v for k, v in ours.items()}, "root_mean_square": {str(k): v for k, v in misses.items()}, "set": present}
    if "--check" in sys.argv:
        same = json.loads(json.dumps(out)) == json.loads(RECORD.read_text(encoding="utf-8"))
        print("every number is the one on record" if same else "FAILED: the numbers differ from the record")
        sys.exit(0 if same else 1)
    RECORD.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
