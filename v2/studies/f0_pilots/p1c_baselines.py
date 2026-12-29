"""The scripted baselines of pilot P1c: the whole lane alone, from 0:00 (docs/v2/f0_pilots.md section 10.4).

    "$LANESIM_PY" v2/studies/f0_pilots/p1c_baselines.py

Each controller farms at seat 1 against an idle agent for one ten-minute episode, untimed
and at an agent's timing (D-117). The start is an exact mirror, so this is the score an
agent at seat 0 is compared with. No agent is trained or read.

A timed controller's game is fixed by the tick of its phase, so it has at most four
distinct games. The table gives the score of every distinct game and how often it came up.
"""

import argparse
from collections import Counter

import numpy as np

import lanesim
from lanesim.rl import evaluate
from lanesim.rl.ppo import Config

from common import FIELD, RULES, RULESET_PATH


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=int, default=32)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    cfg = Config(ruleset=str(RULESET_PATH))
    minutes = cfg.episode_ticks / lanesim.TICKS_PER_SECOND / 60
    print(f"{args.games} games of {minutes:.0f} minutes from 0:00, seat 1 against an idle agent")
    for controller in ("LAST_HITTER", "PUSHER"):
        for timed in (False, True):
            env = evaluate.build_env(RULES, cfg, None, args.games, 0, args.threads)
            played = evaluate.play(env, evaluate.ContinuePlayer(), cfg.episode_ticks, controller, timed)
            if not (played.ends == int(lanesim.EpisodeEnd.TRUNCATED)).all():
                raise RuntimeError("a game failed in the engine")
            final = played.final[:, 1]
            games = Counter(zip(final[:, FIELD["creep_score"]].astype(int).tolist(), final[:, FIELD["gold"]].astype(int).tolist(),
                                final[:, FIELD["enemy_minion_deaths_in_range"]].astype(int).tolist(), final[:, FIELD["deaths"]].astype(int).tolist()))
            print(f"  {controller:<12}{'timed' if timed else 'untimed':<8} creep score {np.mean(final[:, FIELD['creep_score']]):6.1f}, gold {np.mean(final[:, FIELD['gold']]):7.0f}, "
                  f"enemy minions that died {np.mean(final[:, FIELD['enemy_minion_deaths']]):6.1f}. "
                  "Distinct games (creep score, gold, deaths in reach, own deaths) x count: " + ", ".join(f"{game} x{count}" for game, count in sorted(games.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
