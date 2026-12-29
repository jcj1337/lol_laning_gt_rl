"""Two actors against each other on the stopping book, each at both seats (docs/v2/f0_selfplay.md section 7).

    "$LANESIM_PY" v2/studies/f0_selfplay/versus.py agent=A.pt p1b=B.pt [--sampled] [--out FILE.json]

A start and its mirror image are one unit of the bootstrap, because they are one situation.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from lanesim import start_book
from lanesim.rl.ppo import Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "f0_pilots"))
from common import REPOSITORY, RULES, RULESET_PATH  # noqa: E402
from record import Player, play_match  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("first", metavar="NAME=ACTOR")
    parser.add_argument("second", metavar="NAME=ACTOR")
    parser.add_argument("--sampled", action="store_true")
    parser.add_argument("--seed", type=int, default=51)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out")
    args = parser.parse_args()
    book = start_book.read(REPOSITORY / "runs/v2/f0_selfplay/books/c_held_out_stopping.book", RULES)
    first, second = (Player(name, "actor", path, greedy=not args.sampled) for name, _, path in (text.partition("=") for text in (args.first, args.second)))
    data = play_match(book, Config(ruleset=str(RULESET_PATH), episode_ticks=18000), (first, second), args.seed, args.device).data
    row = {"first": first.name, "second": second.name, "sampled": args.sampled, "games": len(book)}
    rng = np.random.default_rng(args.seed)
    for name, scale in (("gold", 100), ("creep_score", 1), ("kills", 1), ("xp", 100)):
        earned = (data[name][:, -1] - data[name][:, 0]) / scale
        lead = (earned[:, 0] - earned[:, 1]).reshape(-1, 2).mean(1)
        low, high = np.percentile(lead[rng.integers(0, len(lead), (2000, len(lead)))].mean(1), (2.5, 97.5))
        row[name] = {"first": float(earned[:, 0].mean()), "second": float(earned[:, 1].mean()), "lead": float(lead.mean()), "low": float(low), "high": float(high)}
    print(json.dumps(row), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(row, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
