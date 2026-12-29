"""Why MC1a's second run stopped improving: every choice of its policy against each other camp (docs/v2/mc1_mc2.md section 5).

One jungler alone meets no luck. So a start can be played again up to a decision, with another camp named
there and the policy going on, and the difference is exact. 64 fresh starts of the kind that training had.
Nothing is trained. For the choices that lose more than 15 gold the question is whether the policy still tries the
better camp. If it never does, no amount of training shows it the difference.

    "$LANESIM_PY" studies/rift_learning/mc1a_choices.py              # the second run, half a minute
    "$LANESIM_PY" studies/rift_learning/mc1a_choices.py mc1a_third   # the third
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from learner import SECONDS, CampActor, camp_rows, clear, inputs_of, play
from sequence import ALONE, CAMPS, RESULTS, V2, WORK, build, draw, worth

from lanesim import rift

KEPT = V2.parent / "runs" / "v2" / "rift_learning"
STARTS, FIRST, MUCH = 64, 300_000, 15.0


@dataclass
class Branches:
    """What a policy did from each start, and what each other camp would have been worth at each of its decisions."""

    value: np.ndarray  # (starts,), the gold and XP until the deadline when the policy goes its own way
    start: np.ndarray  # (decisions,)
    seen: torch.Tensor  # (decisions, inputs)
    chance: np.ndarray  # (decisions, camps), of the policy
    own: np.ndarray  # (decisions,), the camp that it named
    worth: np.ndarray  # (decisions, camps), the value with this camp there and the policy after it, -inf for a camp that does not come in time


def branches(setup: rift.RiftSetup, net: torch.nn.Module, states: list[bytes], seconds: np.ndarray, at_once: int = 2000) -> Branches:
    jobs = np.array(WORK.jobs)

    def chances(obs: np.ndarray, left: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return net(inputs_of(obs, left)).softmax(-1).numpy()

    seen: list[tuple[torch.Tensor, np.ndarray, np.ndarray]] = []

    def watched(obs: np.ndarray, left: np.ndarray, look: int) -> np.ndarray:
        seen.append((inputs_of(obs, left), chances(obs, left), camp_rows(obs)[:, :CAMPS].copy()))
        return jobs[seen[-1][1].argmax(-1)]

    own = play(setup, WORK, states, list(seconds), watched)
    value = worth(own.at(seconds)) - worth(own.champions[0])
    looks, games = np.nonzero(own.asked)
    rows = np.stack([seen[k][2][g] for k, g in zip(looks, games, strict=True)])
    can = (rows[:, :, 2] > 0) | ((rows[:, :, 3] > 0) & (rows[:, :, 4] * 60.0 < (seconds[games] - looks * SECONDS)[:, None]))
    named = own.jobs[looks, games] - clear(0)
    values = np.full((len(looks), CAMPS), -np.inf)
    values[np.arange(len(looks)), named] = value[games]
    decision, camp = np.nonzero(can & (np.arange(CAMPS) != named[:, None]))
    for first in range(0, len(decision), at_once):
        d, c = decision[first : first + at_once], camp[first : first + at_once]
        game, at = games[d], looks[d]

        def another(obs: np.ndarray, left: np.ndarray, look: int, game: np.ndarray = game, at: np.ndarray = at, c: np.ndarray = c) -> np.ndarray:
            """The same jobs up to the decision, another camp there, and the policy after it."""
            return np.where(look < at, own.jobs[min(look, len(own.jobs) - 1), game], np.where(look == at, clear(0) + c, jobs[chances(obs, left).argmax(-1)]))

        played = play(setup, WORK, [states[g] for g in game], list(seconds[game]), another, threads=8)
        values[d, c] = worth(played.at(seconds[game])) - worth(played.champions[0])
    return Branches(value, games, torch.stack([seen[k][0][g] for k, g in zip(looks, games, strict=True)]), np.stack([seen[k][1][g] for k, g in zip(looks, games, strict=True)]), named, values)


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "mc1a_again"
    setup = rift.load_setup(V2 / "data", ALONE)
    net = CampActor(WORK)
    net.load_state_dict(torch.load(KEPT / f"{name}.pt"))
    with ThreadPoolExecutor(8) as pool:
        starts = [draw(setup, "like training", FIRST + n) for n in range(STARTS)]
        states = list(pool.map(lambda s: build(setup, s), starts))
    b = branches(setup, net, states, np.array([s.seconds for s in starts]))
    each = np.arange(len(b.own))
    more = b.worth.max(1) - b.value[b.start]
    better = b.chance[each, b.worth.argmax(1)]
    poor = more > MUCH
    one = np.array([more[b.start == g].max() for g in range(STARTS)])
    out = {"starts": STARTS, "decisions": len(more), "alternatives": int(np.isfinite(b.worth).sum() - len(more)), "value": round(float(b.value.mean()), 1), "poor": round(float(poor.mean()), 3), "one_change_adds": round(float(one.sum() / b.value.sum()), 4),
           "chance_of_the_better": [round(float(q), 4) for q in np.quantile(better[poor], (0.25, 0.5, 0.75))], "chance_of_its_own": round(float(np.median(b.chance[each, b.own][poor])), 3)}
    print(f"{name}: {len(more)} decisions, {out['alternatives']} alternatives. {poor.mean():.0%} of the decisions lose more than {MUCH:.0f} gold against another camp.")
    print(f"There it gives the better camp a chance of {out['chance_of_the_better'][1]:.4f} (quarters {out['chance_of_the_better'][0]:.4f} and {out['chance_of_the_better'][2]:.4f}) and its own {out['chance_of_its_own']:.2f}.")
    print(f"One change in each start would add {out['one_change_adds']:.1%}.")
    (RESULTS / f"{name}_choices.json").write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
