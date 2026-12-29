"""A learner chooses the jungler's next camp, and the exact best order tells how good it is (docs/v2/macro_curriculum.md, MC1).

One jungler of level 3 alone on the map at 2:00. It stands somewhere in its jungle, and some of its six
camps are there. It has two minutes. Every five seconds it names the camp to work on, and the scripted hand
of rift_bots.cpp does the rest. It is paid what it earns in gold and XP, by the difference of the score.
Every order of the camps can be played, so the best is known for each start.

This is a test of the whole chain, from the engine through the observation and the reward to a learner,
on the smallest macro question we have. Written before the first run:

  Pass line  on 24 starts it never trained on, the greedy agent loses at most 5% of the best order's value,
             and less than the rule that walks to the nearest camp.
  Budget     at most 192,000 agent transitions and ten minutes, one seed. No second run.
  Expected   it passes. Choosing among six is easy, and the observation holds the place and the state of
             every camp. The risk is that the walk between camps is too dear for a random start to pay.

    "$LANESIM_PY" studies/rift_pilot/next_camp.py --best       # the starts and their exact best, no training
    "$LANESIM_PY" studies/rift_pilot/next_camp.py              # trains, then evaluates once
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
from torch import nn

from lanesim import rift
from lanesim.rift import RiftCommand, RiftGame, RiftTag, Task
from lanesim.rift.rewards import CHAMPION, GOLD_XP, discount_for, score
from lanesim.rl.ppo import ReturnNormalizer, explained_variance, gae

V2 = Path(__file__).resolve().parents[2]
RESULT = V2 / "studies" / "rift_pilot" / "results" / "next_camp.json"
ALONE = {"game.champion_top": 0, "game.champion_mid": 0, "game.champion_carry": 0, "game.champion_support": 0, "game.lane_top": 0, "game.lane_mid": 0, "game.lane_bot": 0}
JUNGLER = 1
CAMPS = 6
FIRST_CLEAR_JOB = 8  # rest, then three lanes to farm and three to push, stand before the camps (rift_layout.hpp)
INTERVAL, DECISIONS = 150, 24
HALF_LIFE = 180.0
DISCOUNT = float(discount_for(INTERVAL / 30, HALF_LIFE))
TRACE = 0.95
BUDGET = 192_000
MINUTES = 10.0


def start_state(setup: rift.RiftSetup, seed: int) -> bytes:
    """Each camp is there with a chance of 70%, and at least two are. The jungler stands at a random camp or at home."""
    rng = np.random.default_rng([2026_12_29, 7, seed])
    present = rng.random(CAMPS) < 0.7
    while present.sum() < 2:
        present = rng.random(CAMPS) < 0.7
    place = [*setup.camps[:CAMPS], setup.fountains[0]][rng.integers(CAMPS + 1)]
    x, y = setup.nearest_open(*(np.array(place) + rng.uniform(-900.0, 900.0, 2)))
    game = RiftGame(setup, seed)
    rest: list = [(Task.REST, 0, 0.0, 0.0) if seat % 5 == JUNGLER else None for seat in range(10)]
    game.play(120 * 30, rest)
    game.step([RiftCommand(RiftTag.CLEAR_CAMP, 0, serial=int(c)) for c in np.flatnonzero(~present)]
              + [RiftCommand(RiftTag.SET_CHAMPION_LEVEL, 0, JUNGLER, amount=3), RiftCommand(RiftTag.PLACE_CHAMPION, 0, JUNGLER, x=x, y=y)])
    return game.snapshot()


def worth(champions: np.ndarray) -> np.ndarray:
    return score(GOLD_XP, champions, np.zeros((*champions.shape[:-2], 2, len(rift.TEAM_FIELDS))))[..., JUNGLER]


def play(setup: rift.RiftSetup, state: bytes, choose) -> tuple[float, float]:
    """Plays one start and returns the discounted sum and the plain sum. `choose(game, done)` names a camp, or None for the script's plan."""
    game = RiftGame(setup, 1)
    game.restore(state)
    before, total, discounted, seen = worth(game.champions()), 0.0, 0.0, set()
    for n in range(DECISIONS):
        there = {c for c in range(CAMPS) if game.camps()[c, 0] > 0}
        done = {c for c in seen if c not in there}
        camp = choose(game, done)
        if camp in there:
            seen.add(camp)
        jobs: list = [None] * 10
        jobs[5 + JUNGLER] = (Task.REST, 0, 0.0, 0.0)
        jobs[JUNGLER] = None if camp is None else (Task.CLEAR, camp, 0.0, 0.0)
        game.play(INTERVAL, jobs)
        now = worth(game.champions())
        total += now - before
        discounted += DISCOUNT**n * (now - before)
        before = now
    return discounted, total


def in_order(order: tuple[int, ...]):
    return lambda game, done: next((c for c in order if c not in done), order[-1])


def nearest(setup: rift.RiftSetup):
    """Stays with a camp that it began, and otherwise walks to the nearest one that is there."""
    current: dict[str, int] = {}

    def choose(game: RiftGame, done: set[int]) -> int:
        there = [c for c in range(CAMPS) if game.camps()[c, 0] > 0]
        if current.get("camp") in there:
            return current["camp"]
        if there:
            me = game.champions()[JUNGLER]
            here = setup.nearest_open(me[CHAMPION["x"]], me[CHAMPION["y"]])
            current["camp"] = min(there, key=lambda c: setup.walking_distance(here, setup.camps[c]))
        return current.get("camp", 0)
    return choose


def judge(setup: rift.RiftSetup, states: list[bytes], pool: ThreadPoolExecutor) -> list[dict]:
    """The best order, the middle one and the simple rules for each start. A cleared camp returns after the two minutes, so only the orders of those that are there differ."""
    out = []
    for state in states:
        game = RiftGame(setup, 1)
        game.restore(state)
        orders = list(permutations([c for c in range(CAMPS) if game.camps()[c, 0] > 0]))
        values = np.array(list(pool.map(lambda o: play(setup, state, in_order(o)), orders)))
        out.append({"best": float(values[:, 0].max()), "best_total": float(values[values[:, 0].argmax(), 1]), "median_order": float(np.median(values[:, 0])),
                    "nearest": play(setup, state, nearest(setup))[0], "script": play(setup, state, lambda game, done: None)[0]})
    return out


def layers(out: int, last: float) -> nn.Sequential:
    net = nn.Sequential(nn.Linear(rift.RIFT_OBS_SIZE, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, out))
    nn.init.orthogonal_(net[-1].weight, last)
    return net


def actions_of(camps: np.ndarray, games: int) -> np.ndarray:
    out = np.zeros((games, rift.RIFT_SEATS, 4), dtype=np.int32)
    out[:, JUNGLER, 0] = FIRST_CLEAR_JOB + camps
    return out


def batch_of(setup: rift.RiftSetup, starts: list[bytes], games: int, threads: int) -> rift.RiftVecEnv:
    env = rift.RiftVecEnv(setup, games, decision_interval=INTERVAL, episode_ticks=INTERVAL * DECISIONS, threads=threads, starts=starts)
    for g in range(games):
        for seat in range(rift.RIFT_SEATS):
            env.set_control(g, seat, rift.Control.JOB)
    env.reset()
    return env


def evaluate(setup: rift.RiftSetup, actor: nn.Module, starts: list[bytes]) -> np.ndarray:
    env = batch_of(setup, starts, len(starts), 4)
    before, value = worth(env.champions), np.zeros(len(starts))
    for n in range(DECISIONS):
        with torch.no_grad():
            camps = actor(torch.from_numpy(env.obs[:, JUNGLER].copy())).argmax(-1).numpy()
        env.step(actions_of(camps, len(starts)))
        now = worth(env.final_champions if n == DECISIONS - 1 else env.champions)
        value += DISCOUNT**n * (now - before)
        before = now
    return value


def train(setup: rift.RiftSetup, starts: list[bytes], seed: int, games: int = 64, threads: int = 6) -> tuple[nn.Module, list[dict], float]:
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    actor, critic = layers(CAMPS, 0.01), layers(1, 1.0)
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=5e-4)
    normalizer = ReturnNormalizer()
    env = batch_of(setup, starts, games, threads)
    began, log = time.perf_counter(), []
    for iteration in range(BUDGET // (games * DECISIONS)):
        obs, act, logp, value, pay = [], [], [], [], []
        before = worth(env.champions)
        for n in range(DECISIONS):
            seen = torch.from_numpy(env.obs[:, JUNGLER].copy())
            with torch.no_grad():
                chosen = torch.distributions.Categorical(logits=actor(seen))
                camp = chosen.sample()
                value.append(critic(seen)[:, 0] * normalizer.std + normalizer.mean)
            env.step(actions_of(camp.numpy(), games))
            now = worth(env.final_champions if n == DECISIONS - 1 else env.champions)
            obs.append(seen)
            act.append(camp)
            logp.append(chosen.log_prob(camp))
            pay.append(torch.from_numpy((now - before).astype(np.float32)))
            before = now
        reward, values = torch.stack(pay), torch.stack(value)
        ended = torch.zeros_like(reward, dtype=torch.bool)
        ended[-1] = True  # the two minutes are over, and the clock in the observation says so
        advantage, target = gae(reward, values, ended, ended, torch.zeros_like(reward), torch.zeros(games), DISCOUNT, TRACE)
        fit = explained_variance(values, target)
        normalizer.update(target)
        x, a, old, adv, goal = torch.cat(obs), torch.cat(act), torch.cat(logp), advantage.flatten(), ((target - normalizer.mean) / normalizer.std).flatten()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(4):
            for part in torch.randperm(len(x)).chunk(4):
                now_chosen = torch.distributions.Categorical(logits=actor(x[part]))
                ratio = (now_chosen.log_prob(a[part]) - old[part]).exp()
                loss = -torch.min(ratio * adv[part], ratio.clamp(0.8, 1.2) * adv[part]).mean() + 0.5 * (critic(x[part])[:, 0] - goal[part]).square().mean() - 0.01 * now_chosen.entropy().mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], 0.5)
                optimizer.step()
        log.append({"transitions": (iteration + 1) * games * DECISIONS, "earned": round(float(reward.sum(0).mean()), 3), "entropy": round(float(now_chosen.entropy().mean()), 3), "critic_fit": round(fit, 3)})
        if (iteration + 1) % 10 == 0:
            print(f"  {log[-1]} after {time.perf_counter() - began:.0f} s", flush=True)
        if time.perf_counter() - began > MINUTES * 60:
            print("  stopped at the time limit")
            break
    return actor, log, time.perf_counter() - began


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--best", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    setup = rift.load_setup(V2 / "data", ALONE)
    with ThreadPoolExecutor(6) as pool:
        held_out = list(pool.map(lambda n: start_state(setup, 1_000_000 + n), range(24)))
        began = time.perf_counter()
        judged = judge(setup, held_out, pool)
        print(f"24 held-out starts, every order of the camps that are there, in {time.perf_counter() - began:.0f} s")
        starts = [] if args.best else list(pool.map(lambda n: start_state(setup, n), range(512)))
    column = {name: np.array([j[name] for j in judged]) for name in judged[0]}
    best = column["best"]
    lost = {name: float((best - column[name]).mean() / best.mean()) for name in ("median_order", "nearest", "script")}
    print(f"best order {best.mean():.2f} (hundreds of gold, discounted), lost by the median order {lost['median_order']:.1%}, by the nearest camp first {lost['nearest']:.1%}, by the script {lost['script']:.1%}")
    if args.best:
        return
    untrained = evaluate(setup, layers(CAMPS, 0.01), held_out)
    actor, log, seconds = train(setup, starts, args.seed)
    values = evaluate(setup, actor, held_out)
    lost |= {"untrained": float((best - untrained).mean() / best.mean()), "agent": float((best - values).mean() / best.mean())}
    behind = best - values
    against = column["nearest"] - values
    passed = lost["agent"] <= 0.05 and lost["agent"] < lost["nearest"]
    print(f"agent loses {lost['agent']:.1%} of the best on held-out starts (worst start {behind.max() / best.mean():.1%}), {int((values > best + 1e-6).sum())} starts above the best fixed order. "
          f"Against the nearest camp first: {-against.mean():+.2f} ±{1.96 * against.std(ddof=1) / np.sqrt(len(against)):.2f}. {'PASS' if passed else 'MISS'}, {log[-1]['transitions']:,} transitions in {seconds:.0f} s")
    RESULT.parent.mkdir(exist_ok=True)
    RESULT.write_text(json.dumps({"ruleset": setup.hash.hex(), "seed": args.seed, "transitions": log[-1]["transitions"], "training_seconds": round(seconds), "passed": passed, "best": round(float(best.mean()), 3),
                                  "lost": {k: round(v, 4) for k, v in lost.items()}, "starts": [{**{k: round(v, 3) for k, v in j.items()}, "agent": round(float(v), 3)} for j, v in zip(judged, values, strict=True)],
                                  "curve": log[4::5]}, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
