"""Half-lives, horizons and traces in one table (docs/v2/rewards.md section 6). Arithmetic only.

    "$LANESIM_PY" studies/rift_rewards/horizons.py        # from v2/
"""

import json
from pathlib import Path

import numpy as np

from lanesim.rift.rewards import discount_for, horizon_of

STEP = 8 / 30
"""Seconds of one decision of this project's learners: 8 ticks."""
DELAYS = {"an attack": 1.0, "a last hit lost to a trade": 10.0, "a recall": 45.0, "a wave crash": 60.0, "a camp respawns": 135.0, "a tower falls after a won fight": 90.0, "the next dragon": 300.0, "an item": 420.0, "the end of the game": 1500.0}


def trace_half_life(trace: float, half_life: float, step: float = STEP) -> float:
    """After how many seconds GAE's weight on a later error, (g * trace)^n, is one half."""
    per_step = float(discount_for(step, half_life)) * trace
    return step * np.log(0.5) / np.log(per_step)


def main() -> None:
    out: dict = {"discounts": [], "traces": []}
    print("half-life  discount per 8 ticks  horizon H = T / (1 - g)   weight of what comes after ...")
    print(" " * 58 + "  ".join(f"{d:.0f} s" for d in DELAYS.values()))
    for half_life in (42.0, 60.0, 125.0, 180.0, 300.0, 582.0):
        g = float(discount_for(STEP, half_life))
        weights = {name: float(discount_for(d, half_life)) for name, d in DELAYS.items()}
        out["discounts"].append({"half_life": half_life, "discount": g, "horizon": horizon_of(half_life), "weights": weights})
        print(f"{half_life:6.0f} s   {g:.5f}               {horizon_of(half_life):5.0f} s                " + "  ".join(f"{w:.2f}" for w in weights.values()))
    print("\nOpenAI Five states H. H = 60, 180, 360 and 840 s are half-lives of " + ", ".join(f"{h * np.log(2):.0f}" for h in (60, 180, 360, 840)) + " s.")
    print("\nGAE: seconds after which the weight on a later error is one half")
    for trace in (0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 1.0):
        row = {h: trace_half_life(trace, h) for h in (60.0, 180.0, 300.0)}
        out["traces"].append({"trace": trace, "seconds": row})
        print(f"  trace {trace:<6}  " + "  ".join(f"half-life {h:.0f} s: {s:6.1f} s" for h, s in row.items()))
    print(f"\nOpenAI Five: 0.133 s per step, trace 0.95, half after {trace_half_life(0.95, 582.0, 0.133):.1f} s. Rollout 256 steps = {256 * 0.133:.0f} s, unrolled memory 16 steps = {16 * 0.133:.1f} s.")
    print(f"Here a rollout of 64, 128 or 256 decisions is {64 * STEP:.0f}, {128 * STEP:.0f} or {256 * STEP:.0f} s.")
    target = Path(__file__).resolve().parent / "results" / "horizons.json"
    target.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
