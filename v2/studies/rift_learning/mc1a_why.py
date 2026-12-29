"""Why did the learner of MC1a miss? A look at three possible causes, without reinforcement learning (docs/v2/mc1_mc2.md section 5).

The learner lost as much on starts like its training as on the others, so it did not fail to generalize. Either
its network cannot express a good policy on this input, or the learning did not find it. Here the same network
copies a rule that it can watch, "nearest in time", on states that this rule and chance visit:

  the input as it is      the same 918 numbers as the learner
  scaled                  each number divided by its spread over the training states
  scaled, larger          the same with twice the width
  one net for each camp   the input as it is, and every camp scored by the same small network (learner.CampActor).
                          Added after the first three, which copied badly: 14 to 17% lost, where the rule loses 9%.

If a copy is as good as its rule, the input and the network suffice, and the cause lies in the learning.

    "$LANESIM_PY" studies/rift_learning/mc1a_why.py      # from v2/, about a minute, written into the ledger
"""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from learner import EXTRAS, OBS, CampActor, Holder, agent, batch, home_of, inputs_of, no_actions, play
from ledger import training
from mc1a import book, lost
from sequence import ALONE, RESULTS, V2, WORK, build, draw, rules, worth
from torch import nn

from lanesim import rift


def watch(setup: rift.RiftSetup, starts: list, states: list[bytes], choose, chance: float) -> tuple[torch.Tensor, torch.Tensor]:
    """What the seat saw at each decision, and what the rule would do there. With this chance a random job is carried out instead."""
    rng, count, jobs = np.random.default_rng(3), len(states), np.array(WORK.jobs)
    own = np.array([s.seconds for s in starts], dtype=float)
    env = batch(setup, WORK, states, [200.0] * count, count, [(rift.Style.FIRST, rift.Style.FIRST)], 8)
    holder, actions, x, y = Holder(count, home_of(setup)), no_actions(WORK, count), [], []
    for look in range(int(own.max() / 5)):
        obs, left = env.obs[:, WORK.seat].copy(), own - look * 5.0
        asks = holder.asks(obs) & (left > 0)
        named = choose(obs, left, look)
        x.append(inputs_of(obs, left)[asks])
        y.append(torch.from_numpy(np.searchsorted(jobs, named[asks])))
        actions[:, WORK.seat, 0] = holder.take(asks, np.where(rng.random(count) < chance, rng.choice(jobs, count), named))
        env.step(actions)
    return torch.cat(x), torch.cat(y)


def main() -> None:
    setup = rift.load_setup(V2 / "data", ALONE)
    with ThreadPoolExecutor(8) as pool:
        starts, states, rows = book("validation", setup, pool)
        drawn = [draw(setup, "like training", 200_000 + n) for n in range(1024)]
        base = list(pool.map(lambda s: build(setup, s), drawn))
    best, deadlines = np.array([r["best"] for r in rows]), [s.seconds for s in starts]
    x, y = (torch.cat(parts) for parts in zip(*[watch(setup, drawn, base, rules(setup, drawn)["nearest in time"], chance) for chance in (0.0, 0.5)], strict=True))
    assert (np.sort(WORK.jobs) == np.array(WORK.jobs)).all()
    spread = x.std(0)
    print(f"{len(x)} decisions watched, {int((spread > 1e-6).sum())} of {len(spread)} inputs ever change, their spread is {spread[spread > 1e-6].median():.3f} in the median")
    out = {"decisions": len(x), "rule": round(lost(best, np.array([r["nearest in time"] for r in rows])), 4)}
    scale = torch.where(spread > 1e-3, spread, torch.ones_like(spread))
    with training("mc1a_copies_a_rule", 3.0) as clock:
        for name, divide, width in (("the input as it is", None, 128), ("scaled", scale, 128), ("scaled, larger", scale, 256), ("one net for each camp", None, 0)):
            torch.manual_seed(0)
            net = nn.Sequential(nn.Linear(OBS + EXTRAS, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, len(WORK.jobs))) if width else CampActor(WORK)
            optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
            data = x if divide is None else (x - x.mean(0)) / divide
            for _ in range(12):
                for part in torch.randperm(len(data)).chunk(max(1, len(data) // 256)):
                    loss = nn.functional.cross_entropy(net(data[part]), y[part])
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            same = float((net(data).argmax(1) == y).float().mean())
            actor = net if divide is None else (lambda v, net=net: net((v - x.mean(0)) / divide))
            played = play(setup, WORK, states, deadlines, agent(WORK, actor))
            behind = lost(best, worth(played.at(deadlines)) - worth(played.champions[0]))
            out[name] = {"agrees": round(same, 3), "lost": round(behind, 4)}
            print(f"{name:22s} agrees with the rule in {same:.0%} of the decisions it learned from and loses {behind:.1%}, the rule {out['rule']:.1%}, {clock.minutes():.1f} min")
    (RESULTS / "mc1a_why.json").write_text(json.dumps(out) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
