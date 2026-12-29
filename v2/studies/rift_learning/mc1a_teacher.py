"""Is it the learning or the network that keeps MC1a at 11 to 13%? (docs/v2/mc1_mc2.md section 5)

Two causes were tested. The first network could not compare camps, and the second one can. The policy became certain too
early, and a larger bonus kept it open without making it better. What is left is either the signal that PPO
learns from, or a limit of the network and of what it sees. Here the second run's network is told the truth: at every
decision that it takes on 512 fresh starts, what each camp would have been worth (`mc1a_choices.branches`,
exact, because one jungler alone meets no luck). It is then fitted to name the better ones. This is one step of policy
improvement with a perfect signal, and no reinforcement learning. Its time counts in the ledger.

Written before it ran: if the network then loses 8% or less on the 48 validation starts (10.3% now), PPO's signal was the limit.
If it stays above 9%, the network or its input is. Between the two we cannot tell.

    "$LANESIM_PY" studies/rift_learning/mc1a_teacher.py     # about four minutes, written into the ledger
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
        books = {name: book(name, setup, pool) for name in ("validation", "third")}
        starts = [draw(setup, "like training", FIRST + n) for n in range(STARTS)]
        states = list(pool.map(lambda s: build(setup, s), starts))
    net = CampActor(WORK)
    net.load_state_dict(torch.load(KEPT / "mc1a_again.pt"))

    def losses(actor: torch.nn.Module) -> dict[str, float]:
        out = {}
        for name, (own, built, rows) in books.items():
            deadlines, best = [s.seconds for s in own], np.array([r["best"] for r in rows])
            played = play(setup, WORK, built, deadlines, agent(WORK, actor))
            got, group = worth(played.at(deadlines)) - worth(played.champions[0]), np.array([r["group"] for r in rows])
            out[name] = round(lost(best, got), 4)
            out |= {f"{name}, {g}": round(lost(best[group == g], got[group == g]), 4) for g in GROUPS}
        return out

    before = losses(net)
    torch.manual_seed(0)
    with training("mc1a_learns_from_branches", 8.0) as clock:
        b = branches(setup, net, states, np.array([s.seconds for s in starts]))
        minutes_of_branches = clock.minutes()
        truth = torch.from_numpy(b.worth).float()
        target = (truth / SOFT).softmax(-1)
        kept_out = torch.from_numpy(b.start % 6 == 0)
        optimizer, best, best_regret = torch.optim.Adam(net.parameters(), lr=3e-4), copy.deepcopy(net), np.inf

        def regret(actor: torch.nn.Module) -> float:
            """Gold that a decision on the starts that were kept out loses."""
            with torch.no_grad():
                named = actor(b.seen[kept_out]).argmax(-1)
            rows = truth[kept_out]
            return float((rows.max(1).values - rows.gather(1, named[:, None])[:, 0].clamp(min=0.0)).mean())

        first = regret(net)
        x, y = b.seen[~kept_out], target[~kept_out]
        for _epoch in range(60):
            for part in torch.randperm(len(x)).chunk(max(1, len(x) // 128)):
                loss = -(y[part] * net(x[part]).log_softmax(-1)).sum(-1).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if (now := regret(net)) < best_regret:
                best, best_regret = copy.deepcopy(net), now
        clock.notes |= {"decisions": len(b.own), "alternatives": int(np.isfinite(b.worth).sum())}
    after = losses(best)
    torch.save(best.state_dict(), KEPT / "mc1a_taught.pt")
    print(f"{len(b.own)} decisions with {int(np.isfinite(b.worth).sum())} values in {minutes_of_branches:.1f} minutes, fitted in {clock.minutes() - minutes_of_branches:.1f}")
    print(f"a decision on starts that were kept out loses {first:.1f} gold before and {best_regret:.1f} after")
    for name in before:
        print(f"{name:32s} loses {before[name]:.1%} before and {after[name]:.1%} after")
    (RESULTS / "mc1a_teacher.json").write_text(json.dumps({"ruleset": setup.hash.hex(), "minutes": round(clock.minutes(), 2), "minutes_of_branches": round(minutes_of_branches, 2), **clock.notes, "regret": [round(first, 2), round(best_regret, 2)], "before": before, "after": after}, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
