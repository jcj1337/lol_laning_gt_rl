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

import numpy as np
import torch
from learner import CampActor, camp_rows, clear, inputs_of, play
from sequence import ALONE, CAMPS, RESULTS, V2, WORK, build, draw, worth

from lanesim import rift

KEPT = V2.parent / "runs" / "v2" / "rift_learning"
STARTS, FIRST, MUCH = 64, 300_000, 15.0


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "mc1a_again"
    setup = rift.load_setup(V2 / "data", ALONE)
    net = CampActor(WORK)
    net.load_state_dict(torch.load(KEPT / f"{name}.pt"))
    jobs = np.array(WORK.jobs)
    with ThreadPoolExecutor(8) as pool:
        starts = [draw(setup, "like training", FIRST + n) for n in range(STARTS)]
        states = list(pool.map(lambda s: build(setup, s), starts))
    seconds = np.array([s.seconds for s in starts])

    def chances(obs: np.ndarray, left: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return net(inputs_of(obs, left)).softmax(-1).numpy()

    seen: list[tuple[np.ndarray, np.ndarray]] = []

    def watched(obs: np.ndarray, left: np.ndarray, look: int) -> np.ndarray:
        seen.append((chances(obs, left), camp_rows(obs)[:, :CAMPS].copy()))
        return jobs[seen[-1][0].argmax(-1)]

    own = play(setup, WORK, states, list(seconds), watched)
    value = worth(own.at(seconds)) - worth(own.champions[0])
    others = []
    for g in range(STARTS):
        for look in np.flatnonzero(own.asked[:, g]):
            rows = seen[look][1][g]
            can = (rows[:, 2] > 0) | ((rows[:, 3] > 0) & (rows[:, 4] * 60.0 < seconds[g] - look * 5))
            others += [(g, look, c) for c in range(CAMPS) if can[c] and clear(c) != own.jobs[look, g]]
    game, at, camp = (np.array(x) for x in zip(*others, strict=True))

    def another(obs: np.ndarray, left: np.ndarray, look: int) -> np.ndarray:
        """The same jobs up to the decision, another camp there, and the policy after it."""
        return np.where(look < at, own.jobs[min(look, len(own.jobs) - 1), game], np.where(look == at, clear(0) + camp, jobs[chances(obs, left).argmax(-1)]))

    played = play(setup, WORK, [states[g] for g in game], list(seconds[game]), another)
    more = worth(played.at(seconds[game])) - worth(played.champions[0]) - value[game]
    decisions = []
    for g, look in sorted(set(zip(game.tolist(), at.tolist(), strict=True))):
        here = np.flatnonzero((game == g) & (at == look))
        best = here[more[here].argmax()]
        decisions.append((more[best], seen[look][0][g, camp[best]], seen[look][0][g].max()))
    gain, better, chosen = np.array(decisions).T
    poor = gain > MUCH
    one = np.array([max(0.0, more[game == g].max(initial=0.0)) for g in range(STARTS)])
    out = {"starts": STARTS, "decisions": len(gain), "alternatives": len(more), "value": round(float(value.mean()), 1), "poor": round(float(poor.mean()), 3), "one_change_adds": round(float(one.sum() / value.sum()), 4),
           "chance_of_the_better": [round(float(q), 4) for q in np.quantile(better[poor], (0.25, 0.5, 0.75))], "chance_of_its_own": round(float(np.median(chosen[poor])), 3)}
    print(f"{name}: {len(gain)} decisions, {len(more)} alternatives. {poor.mean():.0%} of the decisions lose more than {MUCH:.0f} gold against another camp.")
    print(f"There it gives the better camp a chance of {out['chance_of_the_better'][1]:.4f} (quarters {out['chance_of_the_better'][0]:.4f} and {out['chance_of_the_better'][2]:.4f}) and its own {out['chance_of_its_own']:.2f}.")
    print(f"One change in each start would add {out['one_change_adds']:.1%}.")
    (RESULTS / f"{name}_choices.json").write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
