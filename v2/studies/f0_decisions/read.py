"""Reads the values of the decisions from the rollouts (docs/v2/f0_decisions.md section 6).

    "$LANESIM_PY" v2/studies/f0_decisions/read.py runs/v2/f0_decisions --out artifacts/v2/f0/d_decisions

Writes `values.json`, one row per situation, policy and time, and prints the tables of the report.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from rollout import BRANCHES, EVERY, PLAYERS, QUANTITIES
from scripts import ALTERNATIVES
from situations import SITUATIONS

MARGIN = 20.0  # gold, the pay of one melee minion
PRIMARY = tuple(name for name in PLAYERS if not name.endswith("sampled"))
HORIZONS = {"recall": (120, 180, 240, 300)}  # seconds from the decision, after both recalls
OTHERS = (60, 120, 180, 240, 300)
SHARES = ("level", "hp_share", "own_hp", "in_reach", "deaths", "kills", "creep_score")
KEEP = 2  # every second reading goes into the file
# What one condition does to a value: the first situation of a pair against the second.
CONDITIONS = (("recall_low_crash", "recall_low_even"), ("recall_low_even", "recall_half_even"), ("wave_ahead", "wave_even"), ("wave_behind", "wave_even"),
              ("contest_hurt", "contest_healthy"), ("trade_outnumbered", "trade_ahead"))
Q = {name: index for index, name in enumerate(QUANTITIES)}


def horizons(decision: str) -> tuple[int, ...]:
    return HORIZONS.get(decision, OTHERS)


def difference(readings: np.ndarray, first: str, second: str, situation: int, quantity: str) -> tuple[np.ndarray, np.ndarray]:
    """The mean of (first - second) at every time, and half its 95% interval. The two seats of a variant are one observation."""
    branch = {name: index for index, name in enumerate(BRANCHES)}
    paired = (readings[branch[first], :, situation, ..., Q[quantity]] - readings[branch[second], :, situation, ..., Q[quantity]]).astype(float)
    with np.errstate(invalid="ignore"):
        per_variant = np.nanmean(paired, axis=-1) if quantity == "front" else paired.mean(-1)
    count = np.isfinite(per_variant).sum(1)
    return np.nanmean(per_variant, axis=1), 1.96 * np.nanstd(per_variant, axis=1, ddof=1) / np.sqrt(count)


def call(mean: float, half: float) -> str:
    """A or B when the value reaches the margin and its interval excludes zero, "small" when the whole interval lies inside the margin."""
    if abs(mean) >= MARGIN and abs(mean) > half:
        return "A" if mean > 0 else "B"
    return "small" if abs(mean) + half < MARGIN else "open"


def reading(calls: list[str]) -> str:
    """The reading of a set of cells, by the rules of section 6."""
    sides = {c for c in calls if c in "AB"}
    if len(sides) == 2:
        return "conditional: the sign changes"
    if not sides:
        return "too small to call" if all(c == "small" for c in calls) else "no call"
    side = sides.pop()
    return f"stable: {side}" if all(c == side for c in calls) else f"conditional: {side} in {sum(c == side for c in calls)} of {len(calls)}"


def across(data: dict[str, np.ndarray]) -> None:
    """Comparisons between situations and between policies, chosen after the values were read."""
    place = {situation.name: index for index, situation in enumerate(SITUATIONS)}
    print("\nWhat a condition does to the value of A over B, gold at 300 s (chosen after the values were read)")
    for first, second in CONDITIONS:
        parts = []
        for name, readings in data.items():
            (a, x), (b, y) = (difference(readings, "A", "B", place[which], "gold") for which in (first, second))
            parts.append(f"{name} {a[-1] - b[-1]:5.0f}±{np.hypot(x[-1], y[-1]):<3.0f}")
        print(f"  {first} against {second}: " + "  ".join(parts))
    print("\nThe spread of a value between the three greedy agents, and its mean half interval")
    learned = [name for name in PRIMARY if name != "last-hitter"]
    for quantity in ("gold", "discounted"):
        cells = np.array([[[v[-1] for v in difference(data[name], "A", "B", index, quantity)] for name in learned] for index in range(len(SITUATIONS))])
        print(f"  {quantity}: standard deviation " + " ".join(f"{v:.0f}" for v in cells[..., 0].std(1, ddof=1)) + f", mean {cells[..., 0].std(1, ddof=1).mean():.0f}. Half interval {cells[..., 1].mean():.0f}")
    halves = [[difference(readings[:, :, :, part], "A", "B", index, "gold")[0][-1] for part in (slice(0, 64), slice(64, 128))]
              for readings in data.values() for index in range(len(SITUATIONS))]
    first, second = np.array(halves).T
    large = (np.abs(first) >= MARGIN) & (np.abs(second) >= MARGIN)
    print(f"\nThe same value from each half of the variants: correlation {np.corrcoef(first, second)[0, 1]:.2f}, "
          f"opposite signs in {int((np.sign(first) != np.sign(second))[large].sum())} of the {int(large.sum())} pairs in which both reach the margin")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs")
    parser.add_argument("--out")
    args = parser.parse_args()
    data = {name: np.load(Path(args.runs) / f"{name.replace(' ', '_')}.npz")["readings"] for name in PLAYERS}
    rows = []
    for index, situation in enumerate(SITUATIONS):
        a, b, _ = ALTERNATIVES[situation.decision]
        print(f"\n{situation.name}: {situation.says}. A = {a[0]}, B = {b[0]}")
        calls = {}
        for name, readings in data.items():
            values = {}
            for pair in (("A", "B"), ("own", "A"), ("own", "B")):
                for quantity in QUANTITIES if pair == ("A", "B") else ("gold", "discounted"):
                    mean, half = difference(readings, *pair, index, quantity)
                    values[f"{pair[0]}-{pair[1]} {quantity}"] = (mean, half)
            kept = {key: [[round(float(v), 2 if key.split()[1] in SHARES else 0) for v in part[::KEEP]] for part in value]
                    for key, value in values.items() if key.split()[1] not in ("our_minions", "their_minions")}
            rows.append({"situation": situation.name, "policy": name, "seconds": list(range(0, EVERY * readings.shape[1], EVERY * KEEP)), "value": kept})
            for quantity in ("gold", "discounted"):
                mean, half = values[f"A-B {quantity}"]
                calls[name, quantity] = [(mean[h // EVERY], half[h // EVERY]) for h in horizons(situation.decision)]
            at = max(horizons(situation.decision)) // EVERY
            extra = "  ".join(f"{q} {values[f'A-B {q}'][0][at]:7.2f}" for q in ("xp", "level", "hp_share", "deaths", "kills", "creep_score", "front"))
            own = "  ".join(f"own-{other} {values[f'own-{other} gold'][0][at]:6.0f} ±{values[f'own-{other} gold'][1][at]:3.0f}" for other in "AB")
            print(f"  {name:<12} gold " + " ".join(f"{m:5.0f}±{h:<3.0f}{call(m, h):<6}" for m, h in calls[name, "gold"])
                  + " | disc " + " ".join(f"{m:5.0f}±{h:<3.0f}{call(m, h):<6}" for m, h in calls[name, "discounted"][-1:]) + f" | {extra} | {own}")
        for label, names in (("primary policies", PRIMARY), ("every policy", PLAYERS)):
            print(f"  {label}: {reading([call(*cell) for name in names for quantity in ('gold', 'discounted') for cell in calls[name, quantity]])}")
    across(data)
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "values.json").write_text(json.dumps(rows, separators=(",", ":")).replace('{"situation"', '\n{"situation"') + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
