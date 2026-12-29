"""What the agents of pilot P1a did, from the actors its evaluations saved (docs/v2/f0_pilots.md section 10.9).

    "$LANESIM_PY" v2/studies/f0_pilots/p1a_behaviour.py runs/v2/f0_b2/p1a

Greedy play on the stopping book, on the CPU. For each saved actor: how often it chose
each verb, and the share of starts in which it took the gold, by the row the damaged
minion had and by whether one attack or two were needed. Nothing is trained.
"""

import sys
from pathlib import Path

import numpy as np
import torch

import lanesim
from lanesim import start_book
from lanesim.rl import checkpoint, evaluate, policy

from common import FIELD, REPOSITORY, RULES

VERBS = [verb.name for verb in (lanesim.Verb.CONTINUE, lanesim.Verb.STOP, lanesim.Verb.MOVE, lanesim.Verb.ATTACK, lanesim.Verb.RECALL)]


class Recorded(evaluate.ActorPlayer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.chosen = []

    def act(self, obs, mask):
        actions = super().act(obs, mask)
        self.chosen.append(actions)
        return actions


def main() -> int:
    run = Path(sys.argv[1])
    cfg = checkpoint.saved_config(run / "checkpoint.pt")
    book = start_book.read(REPOSITORY / "runs" / "v2" / "f0_pilots" / "books" / "p1a_two_held_out_stopping.book", RULES)
    row = np.array([start["damaged_row"] for start in book.table])
    two_attacks = np.array([start["hp"] > 54 for start in book.table])
    env = evaluate.build_env(RULES, cfg, book, None, cfg.seed + 1, 1)
    print("update   " + "".join(f"{verb:>9}" for verb in VERBS) + "     gold: all   row 0   row 1   one attack   two attacks")
    for path in sorted((run / "actors").glob("*.pt")):
        actor = policy.Actor(cfg.width)
        actor.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        player = Recorded(actor, env.games, torch.device("cpu"), greedy=True, seed=0)
        played = evaluate.play(env, player, cfg.episode_ticks, "STILL", False)
        verbs = np.bincount(np.stack(player.chosen)[..., 0].ravel(), minlength=5) / (played.steps * env.games)
        won = played.final[:, 0, FIELD["gold"]] > 0
        print(f"{int(path.stem):>6}   " + "".join(f"{share:>9.1%}" for share in verbs)
              + f"{won.mean():>14.2f}{won[row == 0].mean():>8.2f}{won[row == 1].mean():>8.2f}{won[~two_attacks].mean():>13.2f}{won[two_attacks].mean():>14.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
