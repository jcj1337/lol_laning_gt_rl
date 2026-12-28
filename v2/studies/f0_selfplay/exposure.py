"""How often a policy gets the chance of a last hit, by how it is started (docs/v2/f0_selfplay.md section 6).

    "$LANESIM_PY" v2/studies/f0_selfplay/exposure.py untrained= a87=runs/v2/f0_selfplay/seed0/actors/000087.pt

Each player meets itself, sampled as in training, on the stopping book. Nothing is trained.
The rows are the kind of start and the minutes since it.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from lanesim import start_book
from lanesim.rl import policy
from lanesim.rl.ppo import Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "f0_pilots"))
from common import REPOSITORY, RULES, RULESET_PATH  # noqa: E402
from record import Player, play_match  # noqa: E402

RUNS = REPOSITORY / "runs" / "v2" / "f0_selfplay"
SPANS = ((0, 40), (40, 120), (120, 300), (300, 600))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("players", nargs="+", metavar="NAME=ACTOR")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out")
    args = parser.parse_args()
    cfg = Config(ruleset=str(RULESET_PATH), episode_ticks=18000)
    book = start_book.read(RUNS / "books" / "c_held_out_stopping.book", RULES)
    kinds = np.array([row["from"] for row in book.table])
    rows = []
    print(f"{'player':<12}{'start':<12}{'seconds':<10}{'near a wave':>12}{'killable, per min':>19}{'last hits per min':>19}{'deaths per min':>16}{'mean x':>8}")
    for text in args.players:
        name, _, path = text.partition("=")
        if not path:
            torch.manual_seed(11)
            path = str(RUNS / "untrained.pt")
            torch.save(policy.Actor(128).state_dict(), path)
        player = Player(name, "actor", path, greedy=False)
        d = play_match(book, cfg, (player, player), 11, args.device).data
        for kind in np.unique(kinds):
            of = kinds == kind
            for begin, end in SPANS:
                s = slice(begin * 30, min(end * 30, d["x"].shape[1]))
                minutes = d["x"][of][:, s].size / 1800
                killable = d["killable_in_reach"][of][:, s] > 0
                fell = np.diff(d["alive"][of][:, s], axis=1) == -1
                row = {"player": name, "start": str(kind), "from_s": begin, "to_s": end,
                       "near": float((d["enemy_in_reach"][of][:, s] > 0).mean()), "killable_s_per_min": float(killable.mean() * 60),
                       "last_hits_per_min": float((d["creep_score"][of][:, s.stop - 1] - d["creep_score"][of][:, s.start]).sum() / minutes),
                       "deaths_per_min": float(fell.sum() / minutes), "mean_x": float(d["x"][of][:, s].mean())}
                rows.append(row)
                print(f"{name:<12}{kind:<12}{f'{begin}-{end}':<10}{row['near']:>11.1%}{row['killable_s_per_min']:>17.2f} s{row['last_hits_per_min']:>19.3f}"
                      f"{row['deaths_per_min']:>16.3f}{row['mean_x']:>8.0f}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
