"""Is the learner sound, and what holds it back? Checks on real scenes that train nothing (docs/v2/mc1_mc2_more.md section 2).

  inputs   how many units of the first layer stand at their limit, how many inputs are cut, and how far the policy moves with its health
  pay      whether what an episode pays in all is what the records say our lead became after 180 s, and whether the
           decisions together are credited with it
  signal   the gradient of PPO from 20 rounds that were played apart. Two rounds agree in what the policy should learn and
           differ in their luck, so their agreement says how much of one round's gradient is signal. It is small for a
           policy that has nothing left to learn as well, so read it beside the curve

    "$LANESIM_PY" studies/rift_learning/pipeline.py crossroads mc1b_again    # a minute for each network
    "$LANESIM_PY" studies/rift_learning/pipeline.py objective mc2_again
"""

import sys
from dataclasses import replace

import numpy as np
import torch
from decide import OPPONENTS, TAIL, TRAINING_GAMES, TRAINING_SCENES, load, team_pay, write
from learner import EXTRAS, OBS, SECONDS, SECTION, Critic, Decisions, Memory, Settings, agent, inputs_of, lasting_gae, normalizer_of, play, practise
from scenes import KEPT, V2, WINDOW, Problem, base_states, build_all, dragon_lead, draw_book, team_lead
from values import PROBLEMS, price_of

from lanesim import rift
from lanesim.rl.ppo import ReturnNormalizer

ROUNDS, SETTINGS = 20, Settings()


def inputs(actor: torch.nn.Module, x: torch.Tensor) -> dict[str, float]:
    with torch.no_grad():
        scaled = actor.trunk[0](x)
        first = torch.tanh(actor.trunk[1](scaled))
        well, hurt = x.clone(), x.clone()
        for column in (SECTION["self"] + 4, SECTION["self"] + 5):
            low, high = x[:, column].quantile(0.05), x[:, column].quantile(0.95)
            hurt[:, column], well[:, column] = low, high
        moved = (actor(well).softmax(-1) - actor(hurt).softmax(-1)).abs().sum(-1) / 2
    return {"units at their limit": round(float((first.abs() > 0.97).float().mean()), 4), "inputs cut at 5 spreads": round(float((scaled.abs() >= 5.0).float().mean()), 4),
            "inputs that never change": round(float((x.std(0) < 1e-6).float().mean()), 3), "chance moved by its health": round(float(moved.mean()), 3)}


def pay_adds_up(setup: rift.RiftSetup, problem: Problem, starts, actor: torch.nn.Module, price: float) -> dict[str, float]:
    """The largest difference over 64 episodes, in gold. The credit is checked with no discount, a full trace and a critic that says 0."""
    choose, pay = agent(problem.work, actor), team_pay(price)
    played = play(setup, problem.work, starts.states[:64], [WINDOW] * 64, choose, OPPONENTS, TAIL, SETTINGS.threads, starts.sent[:64])
    paid = pay(played.champions[:-1], played.teams[:-1], played.champions[1:], played.teams[1:]).sum(0) * 1000.0
    lead = team_lead(played.champions) + price * dragon_lead(played.teams)
    each = pay(played.champions[:-1], played.teams[:-1], played.champions[1:], played.teams[1:])
    credit = lasting_gae(each, np.zeros_like(each), played.asked, 1.0, 1.0)
    first = played.asked.argmax(0)
    after = np.array([each[f:, g].sum() for g, f in enumerate(first)])
    return {"looks": len(each), "paid against the records": round(float(np.abs(paid - (lead[-1] - lead[0])).max()), 3), "credit of the first decision": round(float(np.abs(credit[first, np.arange(64)] - after).max() * 1000.0), 3),
            "last look that is asked": int(np.flatnonzero(played.asked.any(1)).max())}


def signal(setup: rift.RiftSetup, problem: Problem, starts, actor: torch.nn.Module, saved: dict, price: float) -> dict[str, float]:
    """`share` is the part of a round's squared gradient that other rounds repeat. Then 64 (1 - share) / share episodes carry as much signal as luck."""
    critic, memory, normalizer = Critic(OBS + EXTRAS), Memory(len(starts), int((WINDOW + TAIL) / SECONDS)), ReturnNormalizer()

    def gather(normalizer: ReturnNormalizer, trace: float, numbers: np.ndarray) -> Decisions:
        torch.manual_seed(int(numbers[0]))
        return practise(setup, problem.work, [starts.states[n] for n in numbers], starts.sent[numbers], WINDOW, TAIL, OPPONENTS, team_pay(price), actor, critic, normalizer, replace(SETTINGS, trace=trace), memory.earlier(numbers, normalizer))[0]

    order = np.random.default_rng(1).permutation(len(starts))[: (ROUNDS + 4) * 64].reshape(-1, 64)
    if "normalizer" in saved:
        critic.load_state_dict(saved["critic"])
        normalizer.load(saved["normalizer"])
        memory.paid, memory.plays = saved["memory"]["paid"], saved["memory"]["plays"]
    else:
        critic.net.load_state_dict(saved["critic"])
        normalizer = normalizer_of(gather(normalizer, 1.0, order[:4].ravel()))
    whole = gather(normalizer, 1.0, order[:4].ravel())  # With a full trace the target is what was really paid, and none of it is the critic's own guess.
    fits = 1.0 - float(whole.advantage.var() / (whole.advantage + whole.value).var())
    parts, spreads = [], []
    for numbers in order[4:]:
        d = gather(normalizer, SETTINGS.trace, numbers)
        advantage = (d.advantage - d.advantage.mean()) / d.advantage.std()
        actor.zero_grad()
        (-(torch.distributions.Categorical(logits=actor(d.x)).log_prob(d.job) * advantage).mean()).backward()
        parts.append(torch.cat([p.grad.ravel() for p in actor.parameters()]).numpy())
        spreads.append(float(d.advantage.std()) * 1000.0)
    g = np.array(parts, dtype=np.float64)
    products = g @ g.T
    own = np.trace(products) / len(g)
    shared = (products.sum() - np.trace(products)) / (len(g) * (len(g) - 1))
    share = shared / own
    half = products[: len(g) // 2, len(g) // 2 :].mean() / np.sqrt(products[: len(g) // 2, : len(g) // 2].mean() * products[len(g) // 2 :, len(g) // 2 :].mean())
    return {"rounds": len(g), "share": round(float(share), 4), "episodes for as much signal as luck": round(float(64 * (1 - share) / share)) if share > 0 else -1, "two halves of the rounds point the same way": round(float(half), 3),
            "spread of an advantage, gold": round(float(np.mean(spreads))), "critic foresees": round(fits, 3), "scale of the critic": round(normalizer.std, 3)}


def main() -> None:
    setup = rift.load_setup(V2 / "data")
    torch.set_num_threads(3)
    name, network = sys.argv[1:3]
    problem, price = PROBLEMS[name], price_of(PROBLEMS[name])
    bases = base_states(setup, 0, TRAINING_GAMES, problem.minutes)
    starts = build_all(setup, problem, draw_book(problem, False, TRAINING_SCENES, 0, len(bases)), bases)
    actor, saved = load(problem, network), torch.load(KEPT / f"{network}.pt", weights_only=False)
    seen: list[torch.Tensor] = []

    def watched(obs: np.ndarray, left: np.ndarray, look: int) -> np.ndarray:
        seen.append(inputs_of(obs, left))
        return agent(problem.work, actor)(obs, left, look)

    play(setup, problem.work, starts.states[:192], [WINDOW] * 192, watched, OPPONENTS, 0.0, SETTINGS.threads, starts.sent[:192])
    out = {"inputs": inputs(actor, torch.cat(seen)), "pay": pay_adds_up(setup, problem, starts, actor, price), "signal": signal(setup, problem, starts, actor, saved, price)}
    for what, row in out.items():
        print(f"{network}, {what}: {row}", flush=True)
    write(f"pipeline_{network}", {"ruleset": setup.hash.hex(), **out})


if __name__ == "__main__":
    main()
