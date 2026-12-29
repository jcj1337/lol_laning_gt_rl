"""Could the learner have found a choice by its own health, if there had been one? (docs/v2/mc1_mc2.md section 8)

A learner that ignores something has two explanations: it does not matter, or the learner cannot use it. This is the test
that tells them apart. What the learner sees is real, from training scenes. What it is paid is made up:

  going home       pays g when it has less than half of its HP, and costs g otherwise
  farming its lane pays 0
  everything else  pays -1

Luck with a spread of 1 is added to every pay, which is about what a decision meets in a real scene. So g is the
size of the effect in units of luck. It learns with the same networks, the same update and as many decisions as a run of 20
minutes has. `before` reads the numbers as the runs before the repair did: as they are, with 25 minutes for a camp that
is gone. `after` caps and scales them. Both are asked on scenes that they did not learn from.

Written before it ran: we expect `before` to find g = 1 at best and to miss g = 0.3, and `after` to reach at least 80% of what
there is to gain at g = 1. If `after` misses g = 0.3 too, a run of 20 minutes cannot see effects of that size, and the
report has to say so.

    "$LANESIM_PY" studies/rift_learning/control.py     # about two minutes, of which the learning is written into the ledger
"""

import crossroads
import numpy as np
import objective
import torch
from decide import OPPONENTS, write
from learner import EXTRAS, OBS, REST, SECTION, CampActor, Critic, Decisions, Settings, farm, health, improve, inputs_of, measure_inputs, play
from ledger import training
from scenes import V2, WINDOW, Problem, base_states, build_all, draw_book
from torch import nn

from lanesim import rift
from lanesim.rift import MID
from lanesim.rl.ppo import ReturnNormalizer

SCENES, KEPT_OUT, ROUNDS, DECISIONS = 768, 192, 400, 700
SIZES = (0.3, 1.0)
LANE = {"crossroads": farm(0), "objective": farm(MID)}


def looks_of(setup: rift.RiftSetup, problem: Problem) -> tuple[np.ndarray, np.ndarray]:
    """What the learner saw when it was asked, with jobs drawn at random, and from which scene."""
    bases = base_states(setup, 0, 48, problem.minutes)
    built = build_all(setup, problem, draw_book(problem, False, SCENES, 0, len(bases)), bases)
    rng, jobs, seen = np.random.default_rng(1), np.array(problem.work.jobs), []

    def choose(obs: np.ndarray, left: np.ndarray, look: int) -> np.ndarray:
        seen.append(np.concatenate([obs, left[:, None].astype(np.float32) / 60.0], axis=1))
        return rng.choice(jobs, len(obs))

    played = play(setup, problem.work, built.states, [WINDOW] * SCENES, choose, OPPONENTS, 0.0, 8, built.sent)
    return np.array(seen)[played.asked], np.nonzero(played.asked)[1]


def learn(problem: Problem, x: torch.Tensor, hurt: torch.Tensor, kept_out: torch.Tensor, size: float, scaled: bool) -> dict[str, float]:
    """Learns from made-up pay. Returns how often it chooses right on scenes that were kept out, and its share of what choosing by health can gain over the better fixed job."""
    torch.manual_seed(0)
    s, jobs = Settings(), problem.work.jobs
    actor, critic = CampActor(problem.work), Critic(OBS + EXTRAS)
    if scaled:
        measure_inputs(x[~kept_out], actor, critic)
    else:
        actor.trunk[0], critic.net[0] = nn.Identity(), nn.Identity()
    home, lane = jobs.index(REST), jobs.index(LANE[problem.name])
    pays = torch.full((len(x), len(jobs)), -1.0)
    pays[:, home], pays[:, lane] = torch.where(hurt, size, -size), 0.0
    optimizer, normalizer, own = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=s.rate), ReturnNormalizer(), torch.nonzero(~kept_out)[:, 0]
    for _ in range(ROUNDS):
        rows, nothing = own[torch.randint(len(own), (DECISIONS,))], torch.zeros(DECISIONS)
        with torch.no_grad():
            chosen = torch.distributions.Categorical(logits=actor(x[rows]))
            job, value = chosen.sample(), critic(x[rows], nothing) * normalizer.std + normalizer.mean
        pay = pays[rows, job] + torch.randn(DECISIONS)
        improve(actor, critic, optimizer, normalizer, Decisions(x[rows], nothing, job, chosen.log_prob(job), value, pay - value), s)
    with torch.no_grad():
        named = actor(x[kept_out]).argmax(-1)
    there, ill = pays[kept_out], hurt[kept_out]
    fixed = max(float(there[:, home].mean()), 0.0)
    best = float(there.max(1).values.mean())
    got = float(there.gather(1, named[:, None]).mean())
    return {"home when hurt": round(float((named[ill] == home).float().mean()), 3), "home when well": round(float((named[~ill] == home).float().mean()), 3), "share of the gain": round((got - fixed) / (best - fixed), 3)}


def main() -> None:
    setup = rift.load_setup(V2 / "data")
    out: dict[str, dict] = {"ruleset": setup.hash.hex(), "decisions": ROUNDS * DECISIONS}
    torch.set_num_threads(4)
    for problem in (crossroads.PROBLEM, objective.PROBLEM):
        raw, scene = looks_of(setup, problem)
        hurt, kept_out = torch.from_numpy(health(raw) < 0.5), torch.from_numpy(scene < KEPT_OUT)
        views = {"before": torch.from_numpy(raw), "after": inputs_of(raw[:, :OBS], raw[:, OBS] * 60.0)}
        print(f"{problem.name}: {len(raw)} looks, {float(hurt.float().mean()):.0%} of them hurt")
        assert raw[:, SECTION["camps"] + 4 : SECTION["camps"] + 80 : 5].max() > 20.0
        out[problem.name] = {}
        with training(f"control, {problem.name}, made-up pay", 3.0) as clock:
            for size in SIZES:
                for name, x in views.items():
                    row = out[problem.name][f"{name}, {size}"] = learn(problem, x, hurt, kept_out, size, name == "after")
                    print(f"  g = {size:3.1f} {name:7s}{row}  {clock.minutes():.1f} min", flush=True)
    write("control", out)


if __name__ == "__main__":
    main()
