"""What the untrained policy is paid for, and what an attack order near a wave costs it (docs/v2/f0_selfplay.md section 6).

    "$LANESIM_PY" v2/studies/f0_selfplay/first_signal.py ACTOR SEED

The fights of the training book, 40 s each, the player against itself, sampled.
"""

import json
import sys
from pathlib import Path

import numpy as np

from lanesim import start_book
from lanesim.rl.ppo import Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "f0_pilots"))
from common import REPOSITORY, RULES, RULESET_PATH  # noqa: E402
from record import ATTACK, MINION, Player, play_match  # noqa: E402

LATER = 300  # ticks, 10 s


def main() -> int:
    actor, seed = sys.argv[1], int(sys.argv[2])
    cfg = Config(ruleset=str(RULESET_PATH), episode_ticks=1200)
    whole = start_book.read(REPOSITORY / "runs/v2/f0_selfplay/books/c_training.book", RULES)
    of = [i for i, row in enumerate(whole.table) if row["from"] == "fight"]
    book = start_book.StartBook(whole.name, whole.split, [whole.table[i] for i in of], [whole.snapshots[i] for i in of], whole.about)
    player = Player("p", "actor", actor, greedy=False)
    d = play_match(book, cfg, (player, player), seed, "cuda").data
    alive = d["alive"] == 1
    kills = d["kills"][:, -1] - d["kills"][:, 0]
    creeps = d["creep_score"][:, -1] - d["creep_score"][:, 0]
    deaths = (np.diff(d["alive"], axis=1) == -1).sum(axis=1)
    near = alive & (d["enemy_in_reach"] > 0)
    out = {"games": len(of), "kills": int(kills.sum()), "last_hits": int(creeps.sum()), "deaths": int(deaths.sum())}
    # At every decision with a minion in reach: the HP lost and the deaths of the next 10 s, by the order that stands.
    at = np.arange(0, d["hp"].shape[1] - LATER, 4)
    attack = (d["order"] == ATTACK) & (d["target_kind"] == MINION)
    for name, chosen in (("attack_a_minion", attack), ("anything_else", ~attack)):
        pick = (near & chosen)[:, at]
        died = ~alive[:, at + LATER]
        # A champion that died in the window has lost all it had.
        lost = d["hp"][:, at] - np.where(died, 0, d["hp"][:, at + LATER])
        gained = d["creep_score"][:, at + LATER] - d["creep_score"][:, at]
        out[name] = {"decisions": int(pick.sum()), "hp_lost_10s": float(lost[pick].mean()), "died_10s": float(died[pick].mean()), "last_hits_10s": float(gained[pick].mean())}
    print(json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
