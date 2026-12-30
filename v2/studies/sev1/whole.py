"""Two plans of one scenario, each played on to the end of the game (docs/v2/sev1.md section 8).

    "$LANESIM_PY" studies/sev1/whole.py play roam "roam now" "stay" --scenes 500 --limit 12
    "$LANESIM_PY" studies/sev1/whole.py read

About two whole games fit into a second, so only a few pairs of plans are played out. The question is whether what a
plan gains in five minutes reaches the end of the game: how often each plan wins, and how much more often a team wins
that leads by 1,000 gold, 1,000 XP or a dragon after five minutes. Scripts lead all ten after the plans.
"""

import argparse
import json

import compute
import numpy as np
from playout import KEPT, MARKS, RESULTS, Book, draw_scene, load, play_book, save
from reading import estimate, gained
from scenarios import SCENARIOS
from study import bench_for, games_of, pair

FIRST_SCENE = 200_000


def play(name: str, plans: list[str], scenes: int, limit: float) -> None:
    scenario, file = SCENARIOS[name], KEPT / f"whole_{name}.npz"
    if file.exists():
        raise SystemExit(f"{file} is there already. A book is played once.")
    with compute.simulation(f"whole {name}", limit) as clock:
        bench = bench_for(scenario, "confirm")
        drawn = [draw_scene(scenario, FIRST_SCENE + n, len(bench.bank)) for n in range(scenes)]
        book = play_book(bench.setup, scenario, drawn, bench.bank, plans=plans, whole=True, over=clock.over, chunk=32)
        clock.notes |= {"scenes": len(book.scenes), "futures": len(book.scenes) * len(plans)}
    save(book, file, bench.ruleset)
    print(f"{len(book.scenes)} scenes x {len(plans)} plans to the end in {clock.minutes():.1f} minutes")


def after_five_minutes(book: Book, seat: int) -> np.ndarray:
    """(branches, 3): how far our team leads at the last mark in 1,000 gold, 1,000 XP and dragons, from the decision on."""
    return np.stack([(gained(book, seat, m, MARKS[-1]) / scale).ravel() for m, scale in (("gold", 1000.0), ("xp", 1000.0), ("dragons", 1.0))], axis=1)


def slopes(x: np.ndarray, won: np.ndarray, game: np.ndarray) -> list[list[float]]:
    """Percentage points of winning for one unit of each lead, by least squares, with intervals that count games."""
    x = np.column_stack([np.ones(len(x)), x])
    inverse = np.linalg.inv(x.T @ x)
    slope = inverse @ x.T @ won
    _, group = np.unique(game, return_inverse=True)
    pull = np.zeros((group.max() + 1, x.shape[1]))
    np.add.at(pull, group, x * (won - x @ slope)[:, None])
    error = np.sqrt(np.diag(inverse @ (pull.T @ pull) @ inverse))
    return [[round(100 * float(s), 1), round(198 * float(e), 1)] for s, e in zip(slope[1:], error[1:], strict=True)]


def read() -> dict:
    out: dict = {}
    parts = []
    for name, scenario in SCENARIOS.items():
        file = KEPT / f"whole_{name}.npz"
        if not file.exists():
            continue
        bench = bench_for(scenario, "confirm")
        book = load(file, bench.ruleset)
        game, won = games_of(book, bench), book.extra[:, :, 0, 2].astype(float)
        out[name] = {"plans": list(book.plans), "scenes": len(book.scenes), "won": [round(float(v), 3) for v in won.mean(0)], "first plan wins more often by (points)": pair(estimate(100 * (won[:, 0] - won[:, 1]), game)),
                     "gold after five minutes": pair(estimate(gained(book, scenario.seat, "gold", 300)[:, 0, 0] - gained(book, scenario.seat, "gold", 300)[:, 1, 0], game)),
                     "length in minutes": round(float(np.median(book.extra[..., 1])), 1), "not over": round(float((won == 0.5).mean()), 3)}
        parts.append((after_five_minutes(book, scenario.seat), won.ravel(), np.repeat(game, len(book.plans)) + 10_000 * scenario.code))
    if parts:
        x, won, game = (np.concatenate([p[k] for p in parts]) for k in range(3))
        out["points of winning for a lead won in five minutes"] = {"branches": len(won)} | dict(zip(("1,000 gold", "1,000 XP", "a dragon"), slopes(x, won, game), strict=True))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("play", "read"))
    parser.add_argument("scenario", nargs="?", choices=tuple(SCENARIOS))
    parser.add_argument("plans", nargs="*")
    parser.add_argument("--scenes", type=int, default=500)
    parser.add_argument("--limit", type=float, default=12.0)
    args = parser.parse_args()
    if args.what == "play":
        if len(args.plans) != 2:
            parser.error("two plans are needed")
        play(args.scenario, args.plans, args.scenes, args.limit)
    else:
        out = read()
        print(json.dumps(out, indent=1))
        (RESULTS / "whole.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
