"""The scripted baselines of pilots P1b and P1c over several phase seeds (docs/v2/f0_pilots.md sections 10.3 and 10.4).

    "$LANESIM_PY" v2/studies/f0_pilots/p1b_baselines.py
    "$LANESIM_PY" v2/studies/f0_pilots/p1b_baselines.py --book held_out_stopping --seeds 12
    "$LANESIM_PY" v2/studies/f0_pilots/p1b_baselines.py --pilot p1c --book held_out_stopping --seeds 8 --threads 4
    "$LANESIM_PY" v2/studies/f0_pilots/p1b_baselines.py --book held_out_stopping --threads 4 --run runs/v2/f0_b2/p1b

A timed controller decides on the tick of its seat's phase, and the phases are drawn from
the batch's seed. One seed is therefore one draw of the phases, and a score from one seed
carries that draw. Each controller farms every start of the book once per seed, at seat 1
of the mirror book against an idle agent. The random policy plays seat 0 of the book itself,
and so does the latest agent of a run given with --run, under the same seeds.

A start's score is its mean over the seeds. The placements of one saved moment share its
wave, so the unit of the standard errors is the saved moment, the mean of its starts, and
the differences are paired by saved moment.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch

import lanesim
from lanesim import start_book
from lanesim.rl import checkpoint, evaluate, policy
from lanesim.rl.ppo import Config

from common import FIELD, REPOSITORY, RULES, RULESET_PATH

CONTROLLERS = ("LAST_HITTER", "PUSHER")


def mean_and_error(per_moment: np.ndarray) -> str:
    return f"{per_moment.mean():.2f} +- {per_moment.std(ddof=1) / math.sqrt(len(per_moment)):.2f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--books", default=str(REPOSITORY / "runs" / "v2" / "f0_pilots" / "books"))
    parser.add_argument("--book", default="held_out_final", choices=start_book.SPLITS)
    parser.add_argument("--pilot", default="p1b", choices=("p1b", "p1c"))
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--run", help="also play the latest actor of this training run")
    args = parser.parse_args()

    path = Path(args.books) / f"{args.pilot}_{args.book}.book"
    book = start_book.read(path, RULES)
    mirror = start_book.read(path.with_name(path.stem + "_mirror.book"), RULES)
    cfg = Config(ruleset=str(RULESET_PATH), episode_ticks=book.about["episode_ticks"])

    # The placements of one saved moment come one after another and share the tick of their start.
    moments = sorted({row["tick"] for row in book.table})
    moment_of = np.array([moments.index(row["tick"]) for row in book.table])

    def creep_scores(of_book: start_book.StartBook, player, seat: int, controller: str, timed: bool) -> np.ndarray:
        """Per saved moment, the seat's creep score averaged over its starts and the seeds."""
        by_seed = []
        for seed in range(args.seeds):
            env = evaluate.build_env(RULES, cfg, of_book, None, seed, args.threads)
            played = evaluate.play(env, player(seed), cfg.episode_ticks, controller, timed)
            if not (played.ends == int(lanesim.EpisodeEnd.TRUNCATED)).all():
                raise RuntimeError("a game failed in the engine")
            # Game g begins from start g, so the columns are the starts.
            by_seed.append(played.final[:, seat, FIELD["creep_score"]])
        per_start = np.mean(by_seed, axis=0)
        return np.array([per_start[moment_of == moment].mean() for moment in range(len(moments))])

    scores = {(controller, timed): creep_scores(mirror, lambda seed: evaluate.ContinuePlayer(), 1, controller, timed)
              for controller in CONTROLLERS for timed in (False, True)}
    random = creep_scores(book, evaluate.RandomPlayer, 0, "STILL", False)

    print(f"{book.name}: {len(book)} starts at {len(moments)} saved moments, {args.seeds} phase seeds, "
          f"episodes of {cfg.episode_ticks / lanesim.TICKS_PER_SECOND:.0f} s. Creep score per episode, mean and standard error over saved moments.")
    for (controller, timed), per_moment in scores.items():
        print(f"  {controller:<12}{'timed' if timed else 'untimed':<9}{mean_and_error(per_moment)}")
    print(f"  {'uniform random':<21}{mean_and_error(random)}")
    for timed in (True, False):
        print(f"  LAST_HITTER minus PUSHER, {'timed' if timed else 'untimed'}, paired by saved moment: "
              f"{mean_and_error(scores['LAST_HITTER', timed] - scores['PUSHER', timed])}")
    print(f"  LAST_HITTER, untimed minus timed, paired by saved moment: {mean_and_error(scores['LAST_HITTER', False] - scores['LAST_HITTER', True])}")
    if args.run:
        actor = policy.Actor(checkpoint.saved_config(Path(args.run) / "checkpoint.pt").width)
        actor.load_state_dict(torch.load(sorted((Path(args.run) / "actors").glob("*.pt"))[-1], map_location="cpu", weights_only=True))
        for greedy in (True, False):
            agent = creep_scores(book, lambda seed: evaluate.ActorPlayer(actor, len(book), torch.device("cpu"), greedy, seed), 0, "STILL", False)
            print(f"  agent, {'greedy' if greedy else 'sampled'}: {mean_and_error(agent)}. Minus LAST_HITTER, timed, paired: "
                  f"{mean_and_error(agent - scores['LAST_HITTER', True])}. Minus PUSHER, timed: {mean_and_error(agent - scores['PUSHER', True])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
