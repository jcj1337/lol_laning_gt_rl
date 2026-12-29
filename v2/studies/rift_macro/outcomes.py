"""Plays two macro decisions to the end of the game: does the side that is ahead in a score also win?

    "$LANESIM_PY" studies/rift_macro/outcomes.py            # from v2/, 240 variants, about 20 minutes
    "$LANESIM_PY" studies/rift_macro/outcomes.py --read     # the tables again
    "$LANESIM_PY" studies/rift_macro/outcomes.py --again    # 480 fresh variants of one comparison, about seven minutes
    "$LANESIM_PY" studies/rift_macro/outcomes.py --both     # that comparison over the 720 pairs of both runs

The tables of run.py say what an alternative earns within some minutes. Only the winner says whether
the score measures the right thing. A dragon is worth nothing in any score we have, so the two
decisions are ones about a dragon: `push_or_go__dragon_in_60_s` and `contest__four_of_us_near`. Both
teams play on by script.

Written before the first run. We expect the win share to follow the lead in gold and XP: "leave it"
wins at least as often as "go at once", and "fight for it" most often of its four. We expect
differences of less than ten points, because scripts seldom turn a lead into a win.

Added after the first run, which had "leave it" behind "go at once" by nine points with an interval
of nine: `--again` plays only these two, on variants 240 to 719, and keeps its result apart from the first.
In the repetition the two won equally often (46% and 47%).

Added before both runs were repeated under the corrected rules of mechanics version 2 (decision D-157).
We expect no difference between the two: less than five points over all 720 pairs. We expect the grubs
to win least often of the four in the other situation, as before, by ten points or more behind the fight.
It came out as -2.2 points with an interval of 5.0 for going at once, and the three others are level, nine
to eleven points behind the fight.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from lanesim import rift

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "rift_rewards")]
from run import MEASURES, go_on, measure  # noqa: E402
from signals import rank_agreement  # noqa: E402
from situations import SITUATIONS, base_state, situation_state  # noqa: E402

V2 = Path(__file__).resolve().parents[2]
RAW = V2.parent / "runs" / "v2" / "rift_macro" / "outcomes.npz"
SUMMARY = V2 / "studies" / "rift_macro" / "results" / "outcomes.json"
NAMES = ("push_or_go__dragon_in_60_s", "contest__four_of_us_near")
CHOSEN = [s for s in SITUATIONS if s.name in NAMES]
MARKS = (0, 60, 300, 600)
MINUTE = 1800
LONGEST = 90 * MINUTE


def play_out(setup: rift.RiftSetup, state: bytes, situation, option: str) -> tuple[np.ndarray, float, float]:
    """The leads at the marks, 1 for our win, 0 for theirs and 0.5 for a game without an end, and its length in minutes."""
    game = rift.RiftGame(setup, 1)
    game.restore(state)
    leads = [measure(game)]

    def note(second: int, now: rift.RiftGame) -> None:
        if second in MARKS:
            leads.append(measure(now))

    go_on(game, situation, option, "script", MARKS[-1], note)
    while game.winner is None and game.tick < LONGEST:
        game.play(MINUTE)
    if game.failure != 0:
        raise RuntimeError(f"{situation.name}, {option}: failure {game.failure}")
    return np.array(leads), 0.5 if game.winner is None else float(game.winner == 0), game.tick / MINUTE


def play_all(setup: rift.RiftSetup, variants: range, threads: int, options: dict[int, tuple[str, ...]], target: Path) -> None:
    began = time.perf_counter()
    todo = [(k, o, n) for n in variants for k in options for o in options[k]]
    with ThreadPoolExecutor(threads) as pool:
        bases = dict(zip(variants, pool.map(lambda n: base_state(setup, n), variants), strict=True))
        done = []
        for result in pool.map(lambda b: play_out(setup, situation_state(setup, CHOSEN[b[0]], bases[b[2]], b[2]), CHOSEN[b[0]], b[1]), todo):
            done.append(result)
            if len(done) % 200 == 0:
                print(f"  {len(done):,} of {len(todo):,} games after {time.perf_counter() - began:.0f} s", flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, leads=np.array([d[0] for d in done]), won=[d[1] for d in done], minutes=[d[2] for d in done], situation=[t[0] for t in todo], option=[t[1] for t in todo],
                        variant=[t[2] for t in todo], ruleset=setup.hash.hex())


def half(values: np.ndarray) -> float:
    return float(1.96 * values.std(ddof=1) / np.sqrt(len(values)))


def read(source: Path, target: Path) -> None:
    raw = np.load(source)
    out: dict = {"ruleset": str(raw["ruleset"]), "situations": []}
    for k, s in enumerate(CHOSEN):
        at = {o: (raw["situation"] == k) & (raw["option"] == o) for o in s.options}
        at = {o: w for o, w in at.items() if w.any()}
        if not at:
            continue
        won = {o: raw["won"][w] for o, w in at.items()}
        gain = {o: raw["leads"][w][:, MARKS.index(300)] - raw["leads"][w][:, 0] for o, w in at.items()}
        best = max(won, key=lambda o: won[o].mean())
        print(f"\n{s.name}, {len(won[best])} games each, median length {np.median(raw['minutes'][raw['situation'] == k]):.0f} minutes, {int((raw['won'][raw['situation'] == k] == 0.5).sum())} without an end")
        rows = []
        for o in at:
            behind = won[best] - won[o]
            row = {"option": o, "won": round(float(won[o].mean()), 3), "half_interval": round(half(won[o]), 3), "behind_the_best": round(float(behind.mean()), 3), "half_interval_of_that": round(half(behind), 3),
                   "gold_xp_after_300_s": round(float(gain[o][:, MEASURES.index("gold_xp")].mean())), "dragons_after_300_s": round(float(gain[o][:, MEASURES.index("dragons")].mean()), 2)}
            rows.append(row)
            print(f"  {o:16s} wins {row['won']:.0%} ±{row['half_interval']:.0%}, {row['behind_the_best']:.0%} ±{row['half_interval_of_that']:.0%} behind the best, gold and XP {row['gold_xp_after_300_s']:+d}, dragons {row['dragons_after_300_s']:+.2f} after 300 s")
        out["situations"].append({"name": s.name, "options": rows})
    decided = raw["won"] != 0.5
    print("\nChance that a game we won had the larger lead than one we lost, over all branches:")
    out["agreement"] = {}
    for m, mark in enumerate(MARKS):
        cells = {name: round(rank_agreement(raw["leads"][decided, m, i], raw["won"][decided] == 1.0), 3) for i, name in enumerate(MEASURES[:-1])}
        out["agreement"][str(mark)] = cells
        print(f"  after {mark:3d} s: " + ", ".join(f"{n} {v:.2f}" for n, v in cells.items()))
    target.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


def read_both() -> None:
    """Going at once against leaving it, over the variants of both runs."""
    runs = [np.load(RAW), np.load(RAW.with_name("outcomes_again.npz"))]
    if runs[0]["ruleset"] != runs[1]["ruleset"]:
        raise SystemExit("the two runs were played under different rules")

    def of(option: str, key: str) -> np.ndarray:
        return np.concatenate([run[key][(run["situation"] == 0) & (run["option"] == option)] for run in runs])

    go, leave = of("go at once", "won"), of("leave it", "won")
    out: dict = {"ruleset": str(runs[0]["ruleset"]), "pairs": len(go), "go_at_once_won": round(float(go.mean()), 3), "leave_it_won": round(float(leave.mean()), 3),
                 "leaving_ahead_by": round(float((leave - go).mean()), 3), "half_interval": round(half(leave - go), 3), "pairs_for_five_points_at_80_percent": round(float(((1.96 + 0.8416) * (leave - go).std(ddof=1) / 0.05) ** 2))}
    i = MEASURES.index("gold_xp")
    leads = {o: of(o, "leads")[:, :, i] for o in ("go at once", "leave it")}
    for mark in (300, 600):
        m = MARKS.index(mark)
        ahead = (leads["leave it"][:, m] - leads["leave it"][:, 0]) - (leads["go at once"][:, m] - leads["go at once"][:, 0])
        won, lead = np.concatenate([go, leave]), np.concatenate([leads["go at once"][:, m], leads["leave it"][:, m]])
        out[f"after_{mark}_s"] = {"leaving_ahead_in_gold_xp": round(float(ahead.mean())), "half_interval": round(half(ahead)), "winner_had_the_larger_lead": round(rank_agreement(lead[won != 0.5], won[won != 0.5] == 1.0), 3)}
    print(json.dumps(out, indent=1))
    SUMMARY.with_name("outcomes_both.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--read", action="store_true")
    parser.add_argument("--again", action="store_true")
    parser.add_argument("--both", action="store_true")
    parser.add_argument("--variants", type=int, default=240)
    parser.add_argument("--threads", type=int, default=7)
    args = parser.parse_args()
    if args.both:
        read_both()
        return
    raw, summary = (RAW.with_name("outcomes_again.npz"), SUMMARY.with_name("outcomes_again.json")) if args.again else (RAW, SUMMARY)
    if not args.read:
        variants = range(240, 720) if args.again else range(args.variants)
        options = {0: ("go at once", "leave it")} if args.again else {k: tuple(s.options) for k, s in enumerate(CHOSEN)}
        play_all(rift.load_setup(V2 / "data"), variants, args.threads, options, raw)
    read(raw, summary)


if __name__ == "__main__":
    main()
