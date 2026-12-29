"""Why pilot P1a unlearned its task: what the critic pays at an episode's cut (docs/v2/f0_pilots.md section 10.9).

    "$LANESIM_PY" v2/studies/f0_pilots/p1a_cut_value.py

The run of P1a is repeated from its seed in two arms. `bootstrapped` is the trainer as it
is: the value target at a cut is the critic's value of the view there. In `cut pays
nothing` that value is set to zero before each update, and nothing else differs. This is a
diagnosis on the stopping book and no pilot: it writes no checkpoint and no score that counts.

Per update it prints, in gold, what the critic gives to an episode's first view, and to
the view at the cut with the gold taken and with the minion left alive. When a minion
left alive is worth at the cut what it pays, attacking it earns nothing in the return.
"""

import argparse
import time

import lanesim
from lanesim.rl import evaluate, ppo, train
from lanesim.rl.ppo import Config

from common import REPOSITORY, RULESET_PATH

BOOKS = REPOSITORY / "runs" / "v2" / "f0_pilots" / "books"


def mean(values) -> float:
    return float(values.mean()) * lanesim.REWARD_GOLD_SCALE if len(values) else float("nan")


def arm(name: str, iterations: int, device: str, deadline: float) -> None:
    cfg = Config(ruleset=str(RULESET_PATH), device=device, threads=4, games=256, rollout=64, width=128, iterations=iterations, episode_ticks=150,
                 controller_share=1.0, controllers=("STILL",), start_book=str(BOOKS / "p1a_two_training.book"), eval_every=5,
                 eval_book=str(BOOKS / "p1a_two_held_out_stopping.book"), pass_score="gold_share", pass_line=0.95)
    trainer = train.Trainer(cfg)
    curve = train.LearningCurve(trainer)
    whole = -(-cfg.episode_ticks // cfg.decision_interval)
    print(f"{name}\n  update  gold/step   first view   cut, gold taken   cut, minion alive   explained variance")
    for number in range(1, iterations + 1):
        if time.perf_counter() > deadline:
            print("  out of time")
            return
        rollout, _, _ = trainer.collector.collect(cfg.rollout, trainer.normalizer)
        taken, alive, first = [], [], []
        for t in range(whole - 1, cfg.rollout):
            cut = rollout.ended[t]
            paid = rollout.reward[t - whole + 1 : t + 1].sum(dim=0) > 0
            taken.append(rollout.cut_value[t][cut & paid])
            alive.append(rollout.cut_value[t][cut & ~paid])
            if t + 1 < cfg.rollout:
                first.append(rollout.value[t + 1][cut])
        columns = [mean(ppo.torch.cat(part)) for part in (first, taken, alive)]
        if name == "cut pays nothing":
            rollout.cut_value.zero_()
        stats = ppo.update(trainer.actor, trainer.critic, trainer.optimizer, trainer.normalizer, rollout, cfg, trainer.shuffling)
        trainer.iteration = number
        score = ""
        if number % cfg.eval_every == 0:
            line = curve.line()
            score = f"   gold taken in {line['greedy']['empty_episodes'] * -1 + 1:.2f} of the held-out starts greedy, {evaluate.SCORES['gold_share'](line['sampled']):.2f} sampled"
        if number % 2 == 0 or score:
            print(f"  {number:>6}{mean(rollout.reward.flatten()):>11.3f}" + "".join(f"{value:>{width}.1f}" for value, width in zip(columns, (13, 18, 20)))
                  + f"{stats['explained_variance']:>21.2f}{score}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-seconds", type=float, default=115.0, help="for both arms together")
    args = parser.parse_args()
    begun = time.perf_counter()
    arm("bootstrapped", args.iterations, args.device, begun + args.max_seconds / 2)
    arm("cut pays nothing", args.iterations, args.device, begun + args.max_seconds)
    print(f"{time.perf_counter() - begun:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
