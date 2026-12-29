"""Does the Orb move the value of a decision? Scripts only, no training (docs/v2/f1_orb.md).

    "$LANESIM_PY" v2/studies/f1_orb/run.py --out runs/v2/f1_orb        # every rollout, one process per rule, then the tables
    "$LANESIM_PY" v2/studies/f1_orb/run.py --out runs/v2/f1_orb --read # the tables again
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from laner import ALTERNATIVES, RULES_FOR_THE_ORB, Casting, Laner  # noqa: E402  (puts f0_decisions on the path)
from rollout import EVERY, QUANTITIES, build, rollout  # noqa: E402
from scripts import STEPS_PER_SECOND, LastHit  # noqa: E402
import situations as f0  # noqa: E402

F0 = {s.name: s for s in f0.SITUATIONS}
# Eight situations, chosen before any value was computed. Within a decision they differ in one condition.
SITUATIONS = (
    F0["wave_even"], F0["wave_ahead"], F0["wave_behind"],
    F0["contest_healthy"], F0["contest_hurt"],
    F0["trade_ahead"],
    f0.Situation("trade_even", "trade", "60% HP on both sides, even waves", 7, 150, (0.60, 0.60), back=(300.0, 300.0)),
    F0["trade_outnumbered"],
)
SPENDING = ("wave_even", "contest_healthy", "trade_even")  # where the Orb itself is the decision: at the wave or at the champion
SPENDING_SECONDS = 60
MARGIN = 20.0  # gold, the pay of one melee minion
LAST = 90  # seconds: a value is averaged over the readings of the last 90 s
Q = {name: index for index, name in enumerate(QUANTITIES)}


def play(rule: str, variants: int, out: Path) -> None:
    """Every rollout in which both sides use this rule, and the head-to-head games against the player without casts."""
    begin = time.monotonic()
    per, starts = 2 * variants, build(SITUATIONS, variants)
    got = {}
    for branch in (0, 1):
        window = [(slice(i * per, (i + 1) * per), Casting(ALTERNATIVES[s.decision][branch][1](per), rule), int(ALTERNATIVES[s.decision][2] * STEPS_PER_SECOND))
                  for i, s in enumerate(SITUATIONS)]
        got["AB"[branch]] = rollout(starts, Laner(2 * len(starts), rule), window)[0]
    if rule == "mixed":
        chosen = build(tuple(s for s in SITUATIONS if s.name in SPENDING), variants)
        for name in ("wave", "champion"):
            got[f"spend {name}"] = rollout(chosen, Laner(2 * len(chosen), rule), [(slice(0, len(chosen)), Casting(LastHit(len(chosen)), name), int(SPENDING_SECONDS * STEPS_PER_SECOND))])[0]
    if rule != "off":
        even = build((F0["wave_even"],), variants)
        seats = [r for game in range(len(even)) for r in ((rule, "off") if game % 2 == 0 else ("off", rule))]
        got["against off"] = rollout(even, Laner(len(seats), seats), [])[0]
    np.savez_compressed(out / f"{rule}.npz", **got)
    print(f"{rule}: {time.monotonic() - begin:.0f} s", flush=True)


def late(readings: np.ndarray, quantity: str) -> np.ndarray:
    """(situations, variants): the mean over the last 90 s and over the two seats, which are one observation."""
    kept = readings[-(LAST // EVERY + 1):, :, Q[quantity]].astype(float).mean(0)
    return kept.reshape(len(kept) // readings.variants, -1, 2).mean(2)


class Readings(np.ndarray):
    variants = 0


def mean_and_half(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return x.mean(-1), 1.96 * x.std(-1, ddof=1) / np.sqrt(x.shape[-1])


def called(mean: float, half: float) -> bool:
    return abs(mean) >= MARGIN and abs(mean) > half


def load(out: Path) -> dict:
    data = {}
    for rule in RULES_FOR_THE_ORB:
        file = np.load(out / f"{rule}.npz")
        per = file["A"].shape[1] // len(SITUATIONS)
        data[rule] = {}
        for name in file.files:
            data[rule][name] = file[name].view(Readings)
            data[rule][name].variants = per
    return data


def tables(out: Path) -> dict:
    data = load(out)
    result = {"margin": MARGIN, "averaged_over_last_s": LAST, "variants": data["off"]["A"].variants // 2, "situations": {}, "spending": {}, "against_off": {}}
    value = {(rule, q): late(data[rule]["A"], q) - late(data[rule]["B"], q) for rule in RULES_FOR_THE_ORB for q in ("discounted", "gold", "own_hp", "xp", "deaths", "kills")}
    print("Value of A over B, gold (discounted | undiscounted), and how far the Orb moves the discounted value")
    moved = []
    for i, s in enumerate(SITUATIONS):
        row = {}
        signs = []
        for rule in RULES_FOR_THE_ORB:
            row[rule] = {q: [round(float(x), 2) for x in mean_and_half(value[rule, q][i])] for q in ("discounted", "gold", "own_hp", "xp", "deaths", "kills")}
            if rule != "off":
                m, h = mean_and_half(value[rule, "discounted"][i] - value["off", "discounted"][i])
                row[rule]["moved_by"] = [round(float(m), 2), round(float(h), 2)]
                signs.append(int(np.sign(m)) if called(m, h) else 0)
        agrees = max(signs.count(1), signs.count(-1)) >= 2
        row["moves"] = agrees
        moved += [s] if agrees else []
        result["situations"][s.name] = row
        print(f"  {s.name:<18}" + "  ".join(f"{rule} {row[rule]['discounted'][0]:4.0f}±{row[rule]['discounted'][1]:<2.0f}|{row[rule]['gold'][0]:4.0f}±{row[rule]['gold'][1]:<2.0f}"
              + (f" ({row[rule]['moved_by'][0]:+.0f}±{row[rule]['moved_by'][1]:.0f})" if rule != "off" else "") for rule in RULES_FOR_THE_ORB) + ("   MOVES" if agrees else ""))
    result["gate"] = {"moved": [s.name for s in moved], "passed": len(moved) >= 2}
    print(f"gate: {len(moved)} of {len(SITUATIONS)} situations move, and two are needed: {'PASSED' if result['gate']['passed'] else 'not passed'}")
    print("\nThe Orb at the wave for 60 s, against at the champion, gold")
    for i, name in enumerate(n for n in (s.name for s in SITUATIONS) if n in SPENDING):
        cells = {q: mean_and_half(late(data["mixed"]["spend wave"], q)[i] - late(data["mixed"]["spend champion"], q)[i]) for q in ("discounted", "gold", "own_hp", "deaths", "kills")}
        result["spending"][name] = {q: [round(float(x), 2) for x in c] for q, c in cells.items()}
        print(f"  {name:<18}" + "  ".join(f"{q} {c[0]:.2f}±{c[1]:.2f}" for q, c in cells.items()))
    print("\nEach rule against the player without casts, from wave_even, at 300 s")
    for rule in RULES_FOR_THE_ORB[1:]:
        end = data[rule]["against off"][-1].reshape(-1, 2, len(QUANTITIES)).mean(1)
        cells = {q: mean_and_half(np.asarray(end[:, Q[q]], dtype=float)) for q in ("gold", "xp", "creep_score", "deaths", "kills")}
        result["against_off"][rule] = {q: [round(float(x), 2) for x in c] for q, c in cells.items()}
        print(f"  {rule:<9}" + "  ".join(f"{q} {c[0]:.2f}±{c[1]:.2f}" for q, c in cells.items()))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--variants", type=int, default=64, help="states per situation, each played from both seats")
    parser.add_argument("--rule", choices=RULES_FOR_THE_ORB, help="play this rule only, and print no table")
    parser.add_argument("--read", action="store_true")
    parser.add_argument("--save", help="write the tables as JSON to this file")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.rule:
        play(args.rule, args.variants, out)
        return 0
    if not args.read:
        # One process per rule. They share nothing but the folder.
        running = [subprocess.Popen([sys.executable, __file__, "--out", args.out, "--variants", str(args.variants), "--rule", rule]) for rule in RULES_FOR_THE_ORB]
        if any([p.wait() for p in running]):
            return 1
    result = tables(out)
    if args.save:
        Path(args.save).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
