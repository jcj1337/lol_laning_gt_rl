"""What episode ends cost the PPO update, in under a minute on the GPU.

    "$LANESIM_PY" v2/bench/update_cuts.py

The update runs the recurrent networks over a whole rollout and cuts the sequence at every
step in which some game of the batch ended (policy.run_gru). This times `ppo.update` alone
on random data, with the learning rate at zero, for several distances between cuts. The
cases alternate, so a change in the machine's load falls on all of them. No game is played.
"""

import statistics
import time

import numpy as np
import torch

import lanesim
from lanesim.rl import policy, ppo

STEPS, WIDTH, REPEATS = 128, 128, 5


def rollout(rows: int, every: int, device: torch.device) -> ppo.Rollout:
    """Random data in which one game ends every `every` steps, or never for 0."""
    data = ppo.Rollout.empty(STEPS, rows, lanesim.OBS_SIZE, lanesim.MASK_SIZE, device)
    data.obs.normal_()
    data.mask.fill_(1)
    data.reward.normal_()
    data.value.normal_()
    data.log_prob.fill_(-3.0)
    data.actor_h0 = torch.zeros(rows, WIDTH, device=device)
    data.critic_h0 = torch.zeros(rows, WIDTH, device=device)
    if every:
        data.ended[every - 1 :: every, 0] = True
    return data


def main() -> int:
    if not torch.cuda.is_available():
        print("this check needs a GPU")
        return 1
    device = torch.device("cuda")
    cases = {(rows, every): rollout(rows, every, device) for rows in (1024, 1792) for every in (0, 64, 5, 1)}
    actor, critic = policy.Actor(WIDTH).to(device), policy.Critic(WIDTH).to(device)
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=0.0)
    cfg = ppo.Config(width=WIDTH)
    seconds = {case: [] for case in cases}
    for repeat in range(REPEATS + 1):
        for case, data in cases.items():
            torch.cuda.synchronize()
            begun = time.perf_counter()
            ppo.update(actor, critic, optimizer, ppo.ReturnNormalizer(), data, cfg, np.random.default_rng(0))
            torch.cuda.synchronize()
            if repeat:  # the first pass is the warm-up
                seconds[case].append(time.perf_counter() - begun)
    for (rows, every), values in seconds.items():
        ends = f"every {every} step(s)" if every else "never"
        print(f"{rows:>5} rows, a game ends {ends:<16} update {statistics.median(values):.3f} s ({min(values):.3f} to {max(values):.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
