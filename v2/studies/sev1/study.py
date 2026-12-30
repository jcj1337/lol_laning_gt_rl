"""Plays the books of the five experiments of SEV1 and says what is in them (docs/v2/sev1.md).

    "$LANESIM_PY" studies/sev1/study.py explore priority --scenes 1600 --limit 10     # play a book, for at most 10 minutes
    "$LANESIM_PY" studies/sev1/study.py read priority                                 # its tables, plays nothing
    "$LANESIM_PY" studies/sev1/study.py confirm priority --scenes 3000 --limit 15     # new scenes from new games, in three looks
    "$LANESIM_PY" studies/sev1/study.py read priority --book confirm

A book that explores suggests. Only a claim that also holds in the confirming book is called confirmed. That book
has scenes, games and futures that the first one never used, and it ends early when every claim is decided.
"""

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # before numpy comes: with twelve threads a small solve takes eighty times as long

import compute  # noqa: E402
import moments  # noqa: E402
import numpy as np  # noqa: E402
from playout import KEPT, RESULTS, Bench, Book, Scenario, draw_scene, join, load, play_book, save  # noqa: E402
from reading import SMALL, VIEWS, arrival, choose, estimate, facts, features, gained, lead, spread_by_game, test, verdict, worth_of_choosing, worth_of_knowing  # noqa: E402
from scenarios import CLAIMS, SCENARIOS  # noqa: E402

LOOKS = 3
Z_LOOK = 2.289
"""Pocock's bound for three looks at 5% in all."""
Z = 1.98
FIRST_SCENE = {"explore": 0, "confirm": 100_000}
HORIZONS = (60, 120, 180, 300)
OUTCOMES = ("gold", "xp", "own gold", "own xp", "own minions", "own deaths", "kills", "our deaths", "gold from minions", "gold from monsters", "gold from champions", "gold from structures", "our monsters", "their monsters", "our dragons", "their dragons", "towers")


def bench_for(scenario: Scenario, book: str) -> Bench:
    return moments.bench(scenario, first=moments.FIRST if book == "explore" else moments.FRESH)


def decided(book: Book, scenario: Scenario, game: np.ndarray, z: float) -> list[str]:
    return [verdict(test(book, scenario.seat, claim, game), claim.sign, SMALL.get(claim.measure, 0.0), z) for claim in CLAIMS[scenario.name]]


def play(name: str, kind: str, scenes: int, limit: float) -> None:
    scenario, file = SCENARIOS[name], KEPT / f"{kind}_{name}.npz"
    if file.exists():
        raise SystemExit(f"{file} is there already. A book is played once.")
    looks = np.array_split(np.arange(scenes), LOOKS if kind == "confirm" else 1)
    with compute.simulation(f"{kind} {name}", limit) as clock:
        bench = bench_for(scenario, kind)  # plays the scripted games the first time
        drawn = [draw_scene(scenario, FIRST_SCENE[kind] + n, len(bench.bank)) for n in range(scenes)]
        whole: Book | None = None
        for look, part in enumerate(looks, 1):
            got = play_book(bench.setup, scenario, [drawn[i] for i in part], bench.bank, over=clock.over)
            whole = got if whole is None else join(whole, got)
            clock.notes |= {"scenes": len(whole.scenes), "futures": len(whole.scenes) * len(whole.plans), "commit": commit(), "processors": os.cpu_count()}
            if kind == "confirm":
                says = decided(whole, scenario, games_of(whole, bench), Z_LOOK)
                clock.notes["looks"] = look
                print(f"look {look}: {len(whole.scenes)} scenes, {clock.minutes():.1f} minutes, {says}", flush=True)
                if not {"inconclusive", "no scenes"} & set(says):
                    break
            if clock.over():
                break
    save(whole, file, bench.ruleset)
    print(f"{len(whole.scenes)} scenes x {len(whole.plans)} plans in {clock.minutes():.1f} minutes, {compute.spent():.1f} of {compute.ALL_MINUTES:.0f} spent")


def commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def games_of(book: Book, bench: Bench) -> np.ndarray:
    return bench.game[[s.moment for s in book.scenes]]


# ------------------------------------------------------------------------------------------------ what a book says


def pair(of: Any, digits: int = 1, z: float = Z) -> list[float]:
    """An estimate as [value, half of its interval]. The interval is one of 95%, or wider where a book was looked at three times."""
    return [round(of.value, digits), round(z * of.error, digits)]


def results(book: Book, scenario: Scenario, game: np.ndarray, z: float) -> dict:
    seat, base = scenario.seat, book.plans.index(scenario.base)
    out: dict[str, Any] = {"scenario": scenario.name, "scenes": len(book.scenes), "games": len(np.unique(game)), "reference": scenario.base, "plans": {}}
    gold = gained(book, seat, "gold", 300).mean(2)
    for p, plan in enumerate(book.plans):
        own = gained(book, seat, "gold", 300)[:, p, 0]
        row: dict[str, Any] = {"spread of gold over scenes and luck": round(float(own.std(ddof=1))), "gold at 10%": round(float(np.quantile(own, 0.1))), "gold at 90%": round(float(np.quantile(own, 0.9)))}
        row["alone"] = {m: pair(estimate(gained(book, seat, m, 300).mean(2)[:, p], game), 2) for m in OUTCOMES}
        row["dies within 120 s"] = round(float((gained(book, seat, "own deaths", 120)[:, p] > 0).mean()), 3)
        row["advantage near the site"] = pair(estimate(gained(book, seat, "advantage", 120).mean(2)[:, p], game), 2)
        there = arrival(book, [seat])[:, p, :, 0]
        row["reaches the site"], row["arrives after"] = round(float(np.isfinite(there).mean()), 2), round(float(np.median(there[np.isfinite(there)])), 0) if np.isfinite(there).any() else None
        row["enemies seen less ours seen"] = round(float((book.sight[:, p, :, 0].astype(float) - book.sight[:, p, :, 1]).mean()), 2)
        row["wards"] = round(float(book.extra[:, p, :, 0].mean()), 2)
        if p != base:
            row["lead"] = {m: {str(h): pair(estimate(lead(book, seat, m, h, plan, scenario.base), game), 2) for h in HORIZONS} for m in ("gold", "xp", "own gold", "own xp", "own minions", "own deaths", "our dragons", "their dragons", "kills", "towers", "gold from minions", "gold from monsters", "gold from champions", "gold from structures", "our monsters", "their monsters")}
        out["plans"][plan] = row
    out["scenes that count for one"] = round(float(np.mean([spread_by_game(gold[:, p] - gold[:, base], game) for p in range(len(book.plans)) if p != base])), 2)
    # The lead of each plan at each level of each circumstance: main effects, everything else as it falls.
    out["by circumstance"] = {}
    for c in scenario.circumstances:
        values = facts(book, c.name)
        out["by circumstance"][c.name] = {}
        for level in c.levels:
            at = np.array([v == level for v in values])
            out["by circumstance"][c.name][str(level)] = {"scenes": int(at.sum())} | {m: {plan: pair(estimate(lead(book, seat, m, 300, plan, scenario.base), game, at)) for p, plan in enumerate(book.plans) if p != base} for m in ("gold", "xp")}
    out["claims"] = []
    for claim in CLAIMS[scenario.name]:
        of = test(book, seat, claim, game)
        beside = {f"{m} at {h} s": pair(test(book, seat, replace(claim, measure=m, second=h), game), 2) for m, h in (("gold", 120), ("gold", 300), ("xp", 300)) if (m, h) != (claim.measure, claim.second)}
        out["claims"].append({"code": claim.code, "says": claim.says, "found in the exploratory book": claim.found, "measure": f"{claim.measure} at {claim.second} s", "expected": "above zero" if claim.sign > 0 else "below zero", "value": pair(of, 2, z), "scenes": of.scenes, "games": of.games,
                              "verdict": verdict(of, claim.sign, SMALL.get(claim.measure, 0.0), z), "beside": beside})
    out["choosing"], out["knowing more"] = {}, {}
    looks_at = {view: features(book, scenario, view) for view in VIEWS}
    leads_of = {m: (of := gained(book, seat, m, 300).mean(2)) - of[:, [base]] for m in ("gold", "xp")}
    with ThreadPoolExecutor(len(leads_of) * len(VIEWS)) as pool:
        waiting = {(m, view): pool.submit(choose, leads, looks_at[view], game) for m, leads in leads_of.items() for view in VIEWS}
    for m, leads in leads_of.items():
        out["choosing"][m] = {}
        rules = {view: waiting[m, view].result() for view in VIEWS}
        out["knowing more"][m] = {"state over player": pair(worth_of_knowing(leads, rules["state"], rules["player"], game)), "orders over state": pair(worth_of_knowing(leads, rules["orders"], rules["state"], game))}
        for view, chosen in rules.items():
            out["choosing"][m][view] = {"gain": pair(worth_of_choosing(leads, chosen, game)), "leaves the fixed plan in": round(float((chosen.plan != chosen.fixed).mean()), 2), "picks": {plan: round(float((chosen.plan == p).mean()), 2) for p, plan in enumerate(book.plans)}}
    return out


def show(out: dict) -> None:
    print(f"{out['scenario']}: {out['scenes']} scenes from {out['games']} games. Leads are over '{out['reference']}' in the same futures, with 95% intervals.")
    print(f"{'plan':24s}{'team gold':>14s}{'team XP':>14s}{'own gold':>13s}{'minions':>13s}{'deaths':>14s}{'dragons':>14s}{'theirs':>14s}   gold at 60, 120, 180 s")
    for plan, row in out["plans"].items():
        if "lead" in row:
            cells = "".join(f"{v[0]:+8.{d}f} ±{v[1]:<4.{d}f}" for m, d in (("gold", 0), ("xp", 0), ("own gold", 0), ("own minions", 1), ("own deaths", 2), ("our dragons", 2), ("their dragons", 2)) for v in [row["lead"][m]["300"]])
            print(f"{plan:24s}{cells}   " + ", ".join(f"{row['lead']['gold'][str(h)][0]:+.0f}" for h in (60, 120, 180)))
    print("alone: " + "; ".join(f"{plan} gold {row['alone']['gold'][0]:+.0f} (10% {row['gold at 10%']}, 90% {row['gold at 90%']}), dies {row['dies within 120 s']:.0%}, there {row['reaches the site']:.0%}" for plan, row in out["plans"].items()))
    for c in out["claims"]:
        print(f"{c['code']:4s}{c['verdict']:13s}{c['value'][0]:+9.2f} ±{c['value'][1]:<8.2f}{c['measure']:26s}{c['says']}   {c['beside']}")
    print("knowing more is worth: " + "; ".join(f"{m}, {what} {v[0]:+.0f} ±{v[1]:.0f}" for m, row in out["knowing more"].items() for what, v in row.items()))
    for m, views in out["choosing"].items():
        print(f"choosing by scene, for {m}: " + "; ".join(f"{view} {v['gain'][0]:+.0f} ±{v['gain'][1]:.0f} (leaves the fixed plan in {v['leaves the fixed plan in']:.0%})" for view, v in views.items()))


def show_levels(out: dict, measure: str) -> None:
    plans = [p for p in out["plans"] if p != out["reference"]]
    print(f"{measure}: " + " | ".join(plans))
    for name, levels in out["by circumstance"].items():
        for level, row in levels.items():
            print(f"  {name:22s}{level:26s}{row['scenes']:5d}  " + "  ".join(f"{row[measure][p][0]:+6.0f} ±{row[measure][p][1]:<4.0f}" for p in plans))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("explore", "confirm", "read"))
    parser.add_argument("scenario", choices=tuple(SCENARIOS))
    parser.add_argument("--scenes", type=int, default=1600)
    parser.add_argument("--limit", type=float, default=10.0, help="minutes of simulation, at most")
    parser.add_argument("--book", choices=("explore", "confirm"), default="explore")
    parser.add_argument("--levels", action="store_true", help="also the leads at each level of each circumstance")
    args = parser.parse_args()
    if args.what != "read":
        play(args.scenario, args.what, args.scenes, args.limit)
        return
    scenario = SCENARIOS[args.scenario]
    bench = bench_for(scenario, args.book)
    book = load(KEPT / f"{args.book}_{args.scenario}.npz", bench.ruleset)
    out = results(book, scenario, games_of(book, bench), Z if args.book == "explore" else Z_LOOK)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{args.book}_{args.scenario}.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    show(out)
    if args.levels:
        show_levels(out, "gold")
        show_levels(out, "xp")


if __name__ == "__main__":
    main()
