"""Is it the learning or the network that keeps MC1a at 11 to 13%? (docs/v2/mc1_mc2.md section 5)

Two causes were tested. The first network could not compare camps, and the second one can. The policy became certain too
early, and a larger bonus kept it open without making it better. What is left is either the signal that PPO
learns from, or a limit of the network and of what it sees. Here the second run's network is told the truth: at every
decision that it takes on 512 fresh starts, what each camp would have been worth (`mc1a_choices.branches`,
exact, because one jungler alone meets no luck). It is then fitted to name the better ones. This is one step of policy
improvement with a perfect signal, and no reinforcement learning. Its time counts in the ledger.

Written before it ran: if the network then loses 8% or less on the 48 validation starts (10.3% now), PPO's signal was the limit.
If it stays above 9%, the network or its input is. Between the two we cannot tell.

THE FIRST TIME it taught the second run's network, which had the faults of that time, and its measure charged the taught network too much for a camp
that does not come in time (docs/v2/mc1_mc2.md section 5). That version is in commit 67b6316.

THIS TIME it teaches the network of mc1a.py --repaired. That one stood still from minute 5 on. Over 512 final starts it loses 8.3%, and in 22% of
its choices another camp is worth over 15 gold more, to which it gives a chance of 0.0003 (median). Camps that do not come in time are now left
out of the target and of the choice. What counts is the play on the 384 final starts that earlier runs used up.
Written before it ran: if the taught network loses at least one point less there, with an interval that leaves out zero, then what stopped the
learner is that it no longer tried other camps, and not its network or what it sees. If the gain is smaller, the question stays open,
because 512 starts may be too few examples. We expect 1 to 2 points.

    "$LANESIM_PY" studies/rift_learning/mc1a_teacher.py     # at most five minutes, written into the ledger
"""

import copy
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from learner import CampActor, agent, play
from ledger import training
from mc1a import KEPT, book, lost
from mc1a_choices import branches
from sequence import ALONE, GROUPS, RESULTS, V2, WORK, build, draw, worth

from lanesim import rift

STARTS, FIRST, SOFT = 512, 400_000, 10.0
"""The target names the camps with the odds of exp(gold / SOFT), so two camps that are nearly as good are both right."""


def main() -> None:
    setup = rift.load_setup(V2 / "data", ALONE)
    with ThreadPoolExecutor(8) as pool:
        books = [book(name, setup, pool) for name in ("final", "again", "third")]
        starts = [draw(setup, "like training", FIRST + n) for n in range(STARTS)]
        states = list(pool.map(lambda s: build(setup, s), starts))
    own, built, rows = ([x for b in books for x in b[k]] for k in range(3))
    deadlines, most, group = [s.seconds for s in own], np.array([r["best"] for r in rows]), np.array([r["group"] for r in rows])
    net = CampActor(WORK)
    net.load_state_dict(torch.load(KEPT / "mc1a_repaired.pt"))

    def value(actor: torch.nn.Module) -> np.ndarray:
        played = play(setup, WORK, built, deadlines, agent(WORK, actor), threads=8)
        return worth(played.at(deadlines)) - worth(played.champions[0])

    before = value(net)
    torch.manual_seed(0)
    with training("mc1a_taught_again", 5.0) as clock:
        b = branches(setup, net, states, np.array([s.seconds for s in starts]))
        minutes_of_branches = clock.minutes()
        target = (torch.from_numpy(b.worth).float() / SOFT).softmax(-1)
        kept_out = torch.from_numpy(b.start % 6 == 0)
        optimizer, best, least = torch.optim.Adam(net.parameters(), lr=3e-4), copy.deepcopy(net), np.inf

        def unlike(actor: torch.nn.Module, which: torch.Tensor) -> torch.Tensor:
            return -(target[which] * actor(b.seen[which]).log_softmax(-1)).sum(-1).mean()

        own_rows = torch.nonzero(~kept_out)[:, 0]
        for _epoch in range(60):
            for part in own_rows[torch.randperm(len(own_rows))].chunk(max(1, len(own_rows) // 128)):
                loss = unlike(net, part)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                now = float(unlike(net, kept_out))
            if now < least:
                best, least = copy.deepcopy(net), now
        clock.notes |= {"decisions": len(b.own), "alternatives": int(np.isfinite(b.worth).sum())}
    after = value(best)
    torch.save(best.state_dict(), KEPT / "mc1a_taught.pt")
    gain = after - before
    share = [round(float(x), 4) for x in (gain.mean() / most.mean(), 1.98 * gain.std(ddof=1) / np.sqrt(len(gain)) / most.mean())]
    out = {"minutes": round(clock.minutes(), 2), "minutes_of_branches": round(minutes_of_branches, 2), **clock.notes, "starts": len(gain), "lost before": round(lost(most, before), 4), "lost after": round(lost(most, after), 4), "gain, share of the best": share,
           "by group": {g: [round(lost(most[group == g], v[group == g]), 4) for v in (before, after)] for g in GROUPS}}
    print(out)
    (RESULTS / "mc1a_taught_again.json").write_text(json.dumps({"ruleset": setup.hash.hex(), **out}, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
