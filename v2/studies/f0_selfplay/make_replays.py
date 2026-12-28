"""Writes ten-minute games from 0:00 as replay files that the viewer opens (docs/v2/f0_selfplay.md section 9).

    "$LANESIM_PY" v2/studies/f0_selfplay/make_replays.py agent=runs/v2/f0_selfplay/seed0/actors/000400.pt p1b=... --out DIR

The first player meets itself, the timed last-hitter and the timed pusher, and every other
player named. It is blue (team 0) in each. Of `--games` games it keeps the one whose gold
lead is the median, so that a replay shows a usual game and not a chosen one. In the
viewer: the load button of the bottom bar.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

import lanesim
from lanesim import start_book
from lanesim.rl.ppo import Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "f0_pilots"))
from common import RULES, RULESET_PATH  # noqa: E402
from export_replays import replay_of  # noqa: E402
from record import Player, play_match  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("players", nargs="+", metavar="NAME=ACTOR")
    parser.add_argument("--games", type=int, default=11)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sampled", action="store_true", help="draw the actions as in training, instead of the likeliest ones")
    parser.add_argument("--opponents", nargs="+", help="only these: itself, LAST_HITTER, PUSHER or the name of a player")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    standard = lanesim.Game(RULES).snapshot()
    book = start_book.StartBook("standard", "held_out_stopping", [{}] * args.games, [standard] * args.games)
    cfg = Config(ruleset=str(RULESET_PATH), episode_ticks=18000)
    actors = [Player(name, "actor", path, greedy=not args.sampled) for name, _, path in (text.partition("=") for text in args.players)]
    first = actors[0]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for enemy in (first, Player("LAST_HITTER", "controller"), Player("PUSHER", "controller"), *actors[1:]):
        if args.opponents and ("itself" if enemy is first else enemy.name) not in args.opponents:
            continue
        match = play_match(book, cfg, (first, enemy), args.seed, args.device, keep_states=tuple(range(args.games)))
        end = {name: match.data[name][:, -1] for name in ("gold", "creep_score", "kills")}
        lead = (end["gold"][:, 0] - end["gold"][:, 1]) / 100
        game = int(np.argsort(lead)[len(lead) // 2])
        path = out / f"{first.name}_vs_{'itself' if enemy is first else enemy.name.lower()}{'_sampled' if args.sampled else ''}.lsreplay"
        path.write_bytes(replay_of(match.states[game]))
        print(f"{path.name}: {path.stat().st_size / 1024:.0f} KB. Creep score {end['creep_score'][game, 0]} to {end['creep_score'][game, 1]}, "
              f"kills {end['kills'][game, 0]} to {end['kills'][game, 1]}, gold lead {lead[game]:.0f} (over {args.games} games {lead.min():.0f} to {lead.max():.0f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
