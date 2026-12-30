"""Two plans of one scenario, each played on to the end of the game (docs/v2/sev1.md section 8).

    "$LANESIM_PY" studies/sev1/whole.py play priority "concede" "farm and react" --set allies=go "enemies=go late" --scenes 1300 --limit 22
    "$LANESIM_PY" studies/sev1/whole.py play priority "concede" "farm and react" --set allies=go "enemies=go late" --scenes 2000 --limit 38 --book again
    "$LANESIM_PY" studies/sev1/whole.py read

About two whole games fit into a second, so only a few pairs of plans are played out. The question is whether what a
plan gains in five minutes reaches the end of the game: how often each plan wins, and whether the plan that leads by
more gold, XP or dragons after five minutes also wins more often. Scripts lead all ten after the plans.

Conceding a contested dragon is played out, because there the measures disagree: it gains gold and gives a dragon away.
Before it was played we expected it to win less often, by about 8 points. In scripted games a lead of one dragon went
with 7.4 more points of winning, 1,000 XP with 3.9 and 1,000 gold with -2.0 (results/winning.json). In the scenes of the
confirming book with allies "go" and enemies "go late", conceding moves the lead by 1.23 dragons. (A first version of
this text said 5 points. It had used the dragons of all scenes, also those in which nobody contests. A reviewer found it
before the book was played.)

It won 4.0 +-3.6 points less often. An interval that only just leaves out zero is thin ground for saying that five minutes of
gold rank these plans wrongly. So the decision is played again with `--book again`, in 2,000 new scenes from scripted games
that no other book used. Before that was played we expected 4 points again. If its interval holds zero, the report says so.
(It does: 1.9 +-3.0 points less often.)
"""

import argparse
import json
from pathlib import Path
from typing import Any

import compute
import moments
import numpy as np
from playout import KEPT, MARKS, RESULTS, Book, Scenario, draw_scene, join, load, play_book, save
from reading import estimate, gained
from scenarios import SCENARIOS
from study import commit, games_of, pair

BOOKS = {"first": (moments.FRESH, 200_000), "again": (1_320_000, 210_000)}
"""The first scripted game that the moments of a book come from, and its first scene."""


def file_of(name: str, which: str) -> Path:
    return KEPT / (f"whole_{name}.npz" if which == "first" else f"whole_{name}_{which}.npz")


def play(name: str, plans: list[str], scenes: int, limit: float, fixed: dict[str, str], which: str) -> None:
    scenario, file, (games, first) = SCENARIOS[name], file_of(name, which), BOOKS[which]
    if file.exists():
        raise SystemExit(f"{file} is there already. A book is played once.")
    levels = {key: next(level for level in scenario.circumstance(key).levels if str(level) == value) for key, value in fixed.items()}
    with compute.simulation(f"whole {name}" + ("" if which == "first" else f" {which}"), limit) as clock:
        bench = moments.bench(scenario, first=games)
        drawn = [draw_scene(scenario, first + n, len(bench.bank), levels) for n in range(scenes)]
        book = play_book(bench.setup, scenario, drawn, bench.bank, plans=plans, whole=True, over=clock.over, chunk=32)
        clock.notes |= {"scenes": len(book.scenes), "futures": len(book.scenes) * len(plans), "commit": commit()}
    save(book, file, bench.ruleset)
    print(f"{len(book.scenes)} scenes x {len(plans)} plans to the end in {clock.minutes():.1f} minutes")


def after_five_minutes(book: Book, seat: int) -> np.ndarray:
    """(branches, 3): how far our team leads at the last mark in 1,000 gold, 1,000 XP and dragons, from the decision on."""
    return np.stack([(gained(book, seat, m, MARKS[-1]) / scale).ravel() for m, scale in (("gold", 1000.0), ("xp", 1000.0), ("dragons", 1.0))], axis=1)


def slopes(x: np.ndarray, won: np.ndarray, game: np.ndarray) -> list[list[float]]:
    """Percentage points of winning for one unit of each lead, by least squares, with intervals that count games.

    `x` and `won` are differences between the two plans of one scene. Leads of different scenes must not be mixed: the
    drawn strength of a team moves its gold and its chance to win, and would pass for a worth of the gold. A constant takes
    what one plan wins more often whatever the leads are."""
    x = np.column_stack([np.ones(len(x)), x])
    inverse = np.linalg.inv(x.T @ x)
    slope = inverse @ x.T @ won
    _, group = np.unique(game, return_inverse=True)
    pull = np.zeros((group.max() + 1, x.shape[1]))
    np.add.at(pull, group, x * (won - x @ slope)[:, None])
    error = np.sqrt(np.diag(inverse @ (pull.T @ pull) @ inverse))
    return [[round(100 * float(s), 1), round(198 * float(e), 1)] for s, e in zip(slope[1:], error[1:], strict=True)]


def results(book: Book, scenario: Scenario, game: np.ndarray) -> dict[str, Any]:
    won, strength = book.extra[:, :, 0, 2].astype(float), np.array([s.facts.get("team_strength", 0) for s in book.scenes])
    of = {measure: gained(book, scenario.seat, measure, 300)[:, 0, 0] - gained(book, scenario.seat, measure, 300)[:, 1, 0] for measure in ("gold", "xp", "dragons")}
    more = 100 * (won[:, 0] - won[:, 1])
    leads = after_five_minutes(book, scenario.seat).reshape(len(book.scenes), len(book.plans), 3)
    return {
        "plans": list(book.plans), "scenes": len(book.scenes), "won": [round(float(v), 3) for v in won.mean(0)],
        "first plan wins more often by (points)": pair(estimate(more, game)),
        "the same, by the strength of our team": {str(v): pair(estimate(more, game, strength == v)) for v in np.unique(strength)},
        "our team wins (percent), by its strength at the decision": {str(v): pair(estimate(100 * won.mean(1), game, strength == v)) for v in np.unique(strength)},
        "after five minutes the first plan leads by": {measure: pair(estimate(lead, game), 2) for measure, lead in of.items()},
        "points of winning for a lead that one plan has over the other after five minutes": dict(zip(("1,000 gold", "1,000 XP", "a dragon"), slopes(leads[:, 0] - leads[:, 1], won[:, 0] - won[:, 1], game), strict=True)),
        "length in minutes": round(float(np.median(book.extra[..., 1])), 1), "not over": round(float((won == 0.5).mean()), 3),
    }


def read() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, scenario in SCENARIOS.items():
        books, games = [], []
        for n, (which, (first, _)) in enumerate(BOOKS.items()):
            if not file_of(name, which).exists():
                continue
            bench = moments.bench(scenario, first=first)
            books.append(load(file_of(name, which), bench.ruleset))
            games.append(games_of(books[-1], bench) + 1_000 * n)
            out.setdefault(name, {})[which] = results(books[-1], scenario, games[-1])
        if len(books) == 2:
            out[name]["together"] = results(join(*books), scenario, np.concatenate(games))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("play", "read"))
    parser.add_argument("scenario", nargs="?", choices=tuple(SCENARIOS))
    parser.add_argument("plans", nargs="*")
    parser.add_argument("--set", nargs="*", default=[], help="circumstance=level, for some circumstances")
    parser.add_argument("--scenes", type=int, default=500)
    parser.add_argument("--limit", type=float, default=12.0)
    parser.add_argument("--book", choices=tuple(BOOKS), default="first")
    args = parser.parse_args()
    if args.what == "play":
        if len(args.plans) != 2:
            parser.error("two plans are needed")
        play(args.scenario, args.plans, args.scenes, args.limit, dict(item.split("=") for item in args.set), args.book)
    else:
        out = read()
        print(json.dumps(out, indent=1))
        (RESULTS / "whole.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
