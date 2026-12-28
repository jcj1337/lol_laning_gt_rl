"""One line per player and timed scripted controller, on the stopping book of the self-play run (docs/v2/f0_selfplay.md sections 4 and 7).

    "$LANESIM_PY" v2/studies/f0_selfplay/panel.py --out FILE.json p1b=runs/v2/f0_b2/p1b/actors/000266.pt untrained= random=

Each player sits at seat 0 for one whole episode of every start, with greedy actions unless
its name ends in `~sampled`. `untrained=` is a new network, and `random=` the policy that
draws uniformly from the allowed actions. The lead is earned gold minus the opponent's,
with a 95% interval over games.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import lanesim
from lanesim import start_book
from lanesim.rl import evaluate, policy
from lanesim.rl.ppo import Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "f0_pilots"))
from common import FIELD, REPOSITORY, RULES, RULESET_PATH  # noqa: E402

BOOK = REPOSITORY / "runs" / "v2" / "f0_selfplay" / "books" / "c_held_out_stopping.book"


def player_of(name: str, path: str, games: int, device: str, seed: int):
    if name == "random":
        return evaluate.RandomPlayer(seed)
    torch.manual_seed(seed)
    weights = torch.load(path, map_location=device, weights_only=True) if path else policy.Actor(128).state_dict()
    actor = policy.Actor(weights["encoder.weight"].shape[0]).to(device)
    actor.load_state_dict(weights)
    return evaluate.ActorPlayer(actor, games, torch.device(device), not name.endswith("~sampled"), seed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("players", nargs="+", metavar="NAME=ACTOR")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--out")
    args = parser.parse_args()
    cfg = Config(ruleset=str(RULESET_PATH), episode_ticks=18000)
    book = start_book.read(BOOK, RULES)
    controller_of = np.array([name for name in evaluate.CONTROLLERS for _ in range(len(book))])
    env = evaluate.build_env(RULES, cfg, book, len(controller_of), args.seed, 4)
    rows, begun = [], time.perf_counter()
    print(f"{'player':<18}{'controller':<13}{'lead per 10 min':>20}{'gold':>7}{'enemy':>7}{'creep score':>12}{'enemy':>7}{'kills':>7}{'deaths':>7}")
    for text in args.players:
        name, _, path = text.partition("=")
        played = evaluate.play(env, player_of(name, path, env.games, args.device, args.seed), cfg.episode_ticks, list(controller_of), timed=True)
        for controller in evaluate.CONTROLLERS:
            of_it = played.of_games(controller_of == controller)
            both = of_it.final.mean(axis=0)
            row = {"player": name, "controller": controller, **evaluate.measure(of_it, 0, cfg.decision_interval, cfg.episode_ticks),
                   "enemy_gold": both[1, FIELD["gold"]], "enemy_creep_score": both[1, FIELD["creep_score"]], "enemy_kills": both[1, FIELD["kills"]]}
            rows.append(row)
            print(f"{name:<18}{controller:<13}{row['gold_lead_per_10_min']:>12.0f} ±{1.96 * row['gold_lead_per_10_min_se']:>5.0f}{row['gold']:>7.0f}{row['enemy_gold']:>7.0f}"
                  f"{row['creep_score']:>12.1f}{row['enemy_creep_score']:>7.1f}{row['kills']:>7.2f}{row['deaths']:>7.2f}")
    print(f"{len(rows) // 4 * env.games * cfg.episode_ticks // cfg.decision_interval:,} agent transitions in {time.perf_counter() - begun:.0f} s")
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
