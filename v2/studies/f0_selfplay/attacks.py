"""Whether a policy attacks minions, and what it does with its body meanwhile (docs/v2/f0_selfplay.md section 6).

    "$LANESIM_PY" v2/studies/f0_selfplay/attacks.py NAME ACTOR [--seconds 300]

The player meets itself, sampled as in training, on the stopping book. An attack is an
increase of `attack_ready_at`, which the engine sets when a windup completes.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from lanesim import Order, start_book
from lanesim.rl.ppo import Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "f0_pilots"))
from common import REPOSITORY, RULES, RULESET_PATH  # noqa: E402
from record import ATTACK, CHAMPION, MINION, Player, play_match  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name")
    parser.add_argument("actor")
    parser.add_argument("--seconds", type=int, default=300)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    cfg = Config(ruleset=str(RULESET_PATH), episode_ticks=args.seconds * 30)
    book = start_book.read(REPOSITORY / "runs/v2/f0_selfplay/books/c_held_out_stopping.book", RULES)
    player = Player(args.name, "actor", args.actor, greedy=False)
    d = play_match(book, cfg, (player, player), 11, args.device).data
    alive = d["alive"] == 1
    minutes = alive.sum() / 1800
    ready = d["attack_ready_at"].astype(np.int64)
    # The victim is the target of the tick before the attack leaves.
    fired = (np.diff(ready, axis=1) > 0) & alive[:, 1:]
    kind = d["target_kind"][:, :-1]
    killable = (d["killable_in_reach"] > 0) & alive
    order = d["order"]
    row = {"player": args.name, "alive_min": float(minutes),
           "attacks_on_minions_per_min": float((fired & (kind == MINION)).sum() / minutes),
           "attacks_on_champions_per_min": float((fired & (kind == CHAMPION)).sum() / minutes),
           "attacks_all_per_min": float(fired.sum() / minutes),
           "last_hits_per_min": float((d["creep_score"][:, -1] - d["creep_score"][:, 0]).sum() / minutes),
           "killable_s_per_min": float(killable.sum() / 30 / minutes),
           "enemy_in_reach_share": float((d["enemy_in_reach"] > 0)[alive].mean()),
           "order_share": {Order(int(v)).name: round(float((order[alive] == v).mean()), 4) for v in np.unique(order[alive])},
           "attack_order_share_with_killable": float((order[killable] == ATTACK).mean()) if killable.any() else None}
    print(json.dumps(row), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
