"""A learner chooses the jungler's next camp, and the exact best order tells how good it is (docs/v2/macro_curriculum.md, MC1).

One jungler of level 3 alone on the map at 2:00. It stands somewhere in its jungle, and some of its six
camps are there. It has two minutes. It names the camp to work on, and the scripted hand of rift_bots.cpp
does the rest. It is paid what it earns in gold and XP, by the difference of the score.
Every order of the camps can be played, so the best is known for each start.

This is a test of the whole chain, from the engine through the observation and the reward to a learner,
on the smallest macro question we have. Written before the first run:

  Pass line  on 24 starts it never trained on, the greedy agent loses at most 5% of the best order's value,
             and less than the rule that walks to the nearest camp.
  Budget     at most 192,000 agent transitions and ten minutes, one seed. No second run.
  Expected   it passes. Choosing among six is easy, and the observation holds the place and the state of
             every camp. The risk is that the walk between camps is too dear for a random start to pay.

The first run missed: 53% lost (results/first_run.json). Its policy, looked at afterwards, walked one
route and named a camp that was not there in 44% of its decisions. Two causes were possible.
The starts were wrong: the tool that clears a camp does not tell the team, so the learner saw every
missing camp as present. And clearing a camp takes three to five equal decisions in a row, which chance
seldom gives. The starts are corrected, and two runs separate the causes. Written before either:

  --hold no    decides every five seconds, as before.
  --hold yes   keeps a camp until the jungler sees that it is gone, or for 40 s. A decision has a duration
               then, and its reward and discount cover it.
  Both have 8,000 episodes, that is the same game time, one seed, and the pass line above.
  Expected     without holding it still misses, and with holding it passes.

Both came out as expected (60% and 1.9% lost). A second seed of `--hold yes` then asks whether the pass was luck.

All four runs were judged on the same 24 starts, under mechanics version 1. `--fresh` trains once more
under the rules as they are now and is judged on 96 other starts, which no run has seen. Written before it:

  Pass line    as above. One seed, no second run.
  Expected     it passes, with 1 to 4% lost. We do not expect to show that it beats the nearest camp
               first: the two were 9 gold and XP apart, and 96 starts give an interval of about 11.

    "$LANESIM_PY" studies/rift_pilot/next_camp.py --best            # the starts and their exact best, no training
    "$LANESIM_PY" studies/rift_pilot/next_camp.py --hold yes        # trains, then evaluates once, about five minutes
    "$LANESIM_PY" studies/rift_pilot/next_camp.py --fresh           # the same, judged on 96 starts of its own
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
from lanesim.rl.ppo import ReturnNormalizer, explained_variance

V2 = Path(__file__).resolve().parents[2]
RESULTS = V2 / "studies" / "rift_pilot" / "results"
KEPT = V2.parent / "runs" / "v2" / "rift_pilot"
ALONE = {"game.champion_top": 0, "game.champion_mid": 0, "game.champion_carry": 0, "game.champion_support": 0, "game.lane_top": 0, "game.lane_mid": 0, "game.lane_bot": 0}
JUNGLER = 1
CAMPS = 6
FIRST_CLEAR_JOB = 8  # rest, then three lanes to farm and three to push, stand before the camps (rift_layout.hpp)
INTERVAL, DECISIONS = 150, 24
HALF_LIFE = 180.0
DISCOUNT = float(discount_for(INTERVAL / 30, HALF_LIFE))
TRACE = 0.95
EPISODES = 8_000
HOLD_AT_MOST = 8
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
    game.play(110 * 30, rest)
    game.step([RiftCommand(RiftTag.CLEAR_CAMP, 0, serial=int(c)) for c in np.flatnonzero(~present)] + [RiftCommand(RiftTag.SET_CHAMPION_LEVEL, 0, JUNGLER, amount=3)])
    for camp in np.flatnonzero(~present):
        # The jungler looks at the empty camp, so that its team knows. The engine asks what a team sees of the camps once a second.
        there = setup.nearest_open(*setup.camps[camp])
        game.step([RiftCommand(RiftTag.PLACE_CHAMPION, 0, JUNGLER, x=there[0], y=there[1])])
        game.step(ticks=30)
    game.step(ticks=120 * 30 - 1 - game.tick)
    game.step([RiftCommand(RiftTag.PLACE_CHAMPION, 0, JUNGLER, x=x, y=y), RiftCommand(RiftTag.SET_HP, 0, JUNGLER, amount=1_000_000)])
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


CAMP_ROWS = next(at for name, at, _, _ in rift.RIFT_SECTIONS if name == "camps")


def goes_on(env: rift.RiftVecEnv, camps: np.ndarray, held: np.ndarray) -> np.ndarray:
    """Whether each game keeps its camp: the jungler still sees or believes it there, and has not held it for too long."""
    there = env.obs[:, JUNGLER, CAMP_ROWS : CAMP_ROWS + 5 * CAMPS].reshape(-1, CAMPS, 5)[:, :, 2] > 0
    return there[np.arange(len(camps)), camps] & (held < HOLD_AT_MOST)


def evaluate(setup: rift.RiftSetup, actor: nn.Module, starts: list[bytes], hold: bool) -> np.ndarray:
    env = batch_of(setup, starts, len(starts), 4)
    before, value = worth(env.champions), np.zeros(len(starts))
    camps, held = np.zeros(len(starts), dtype=np.int64), np.full(len(starts), HOLD_AT_MOST)
    for n in range(DECISIONS):
        keep = goes_on(env, camps, held) if hold else np.zeros(len(starts), dtype=bool)
        with torch.no_grad():
            named = actor(torch.from_numpy(env.obs[:, JUNGLER].copy())).argmax(-1).numpy()
        camps, held = np.where(keep, camps, named), np.where(keep, held + 1, 1)
        env.step(actions_of(camps, len(starts)))
        now = worth(env.final_champions if n == DECISIONS - 1 else env.champions)
        value += DISCOUNT**n * (now - before)
        before = now
    return value


def lasting_gae(reward: torch.Tensor, value: torch.Tensor, decided: torch.Tensor) -> torch.Tensor:
    """GAE for decisions that last, shape (steps, games). `decided` marks the steps at which one begins.

    The reward of a decision is the discounted sum of its steps, and the value after it is discounted by its
    length. The episode is over after the last step, and the clock in the observation says so. With a
    decision in every step this is the usual GAE.
    """
    paid, following, carried = (torch.zeros(reward.shape[1]) for _ in range(3))
    lasts = torch.zeros(reward.shape[1])
    advantage = torch.zeros_like(reward)
    for t in range(len(reward) - 1, -1, -1):
        paid = reward[t] + DISCOUNT * paid
        lasts = lasts + 1
        discount = DISCOUNT**lasts
        now = decided[t]
        delta = paid + discount * following - value[t] + discount * TRACE * carried
        advantage[t] = torch.where(now, delta, 0.0)
        carried, following = torch.where(now, delta, carried), torch.where(now, value[t], following)
        paid, lasts = torch.where(now, 0.0, paid), torch.where(now, 0.0, lasts)
    assert bool(decided[0].all())
    return advantage


def train(setup: rift.RiftSetup, starts: list[bytes], seed: int, hold: bool, games: int = 64, threads: int = 6) -> tuple[nn.Module, list[dict], float]:
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    actor, critic = layers(CAMPS, 0.01), layers(1, 1.0)
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=5e-4)
    normalizer = ReturnNormalizer()
    env = batch_of(setup, starts, games, threads)
    began, log, transitions = time.perf_counter(), [], 0
    for iteration in range(EPISODES // games):
        obs, act, logp, value, pay, decided = [], [], [], [], [], []
        before = worth(env.champions)
        camps, held = np.zeros(games, dtype=np.int64), np.full(games, HOLD_AT_MOST)
        for n in range(DECISIONS):
            keep = goes_on(env, camps, held) if hold and n > 0 else np.zeros(games, dtype=bool)
            seen = torch.from_numpy(env.obs[:, JUNGLER].copy())
            with torch.no_grad():
                chosen = torch.distributions.Categorical(logits=actor(seen))
                camp = chosen.sample()
                value.append(critic(seen)[:, 0] * normalizer.std + normalizer.mean)
            camps, held = np.where(keep, camps, camp.numpy()), np.where(keep, held + 1, 1)
            decided.append(torch.from_numpy(~keep))
            env.step(actions_of(camps, games))
            now = worth(env.final_champions if n == DECISIONS - 1 else env.champions)
            obs.append(seen)
            act.append(camp)
            logp.append(chosen.log_prob(camp))
            pay.append(torch.from_numpy((now - before).astype(np.float32)))
            before = now
        reward, values = torch.stack(pay), torch.stack(value)
        used = torch.stack(decided)
        advantage = lasting_gae(reward, values, used)
        target = advantage + values
        fit = explained_variance(values[used], target[used])
        normalizer.update(target[used])
        x, a, old, adv, goal = torch.stack(obs)[used], torch.stack(act)[used], torch.stack(logp)[used], advantage[used], (target[used] - normalizer.mean) / normalizer.std
        transitions += len(x)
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
        log.append({"episodes": (iteration + 1) * games, "transitions": transitions, "earned": round(float(reward.sum(0).mean()), 3), "entropy": round(float(now_chosen.entropy().mean().detach()), 3), "critic_fit": round(fit, 3)})
        if (iteration + 1) % 10 == 0:
            print(f"  {log[-1]} after {time.perf_counter() - began:.0f} s", flush=True)
        if time.perf_counter() - began > MINUTES * 60:
            print("  stopped at the time limit")
            break
    return actor, log, time.perf_counter() - began


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--best", action="store_true")
    parser.add_argument("--hold", choices=("yes", "no"), default="yes")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    setup = rift.load_setup(V2 / "data", ALONE)
    with ThreadPoolExecutor(6) as pool:
        first, count = (2_000_000, 96) if args.fresh else (1_000_000, 24)
        held_out = list(pool.map(lambda n: start_state(setup, first + n), range(count)))
        began = time.perf_counter()
        judged = judge(setup, held_out, pool)
        print(f"{count} held-out starts, every order of the camps that are there, in {time.perf_counter() - began:.0f} s")
        starts = [] if args.best else list(pool.map(lambda n: start_state(setup, n), range(512)))
    column = {name: np.array([j[name] for j in judged]) for name in judged[0]}
    best = column["best"]
    lost = {name: float((best - column[name]).mean() / best.mean()) for name in ("median_order", "nearest", "script")}
    print(f"best order {best.mean():.2f} (hundreds of gold, discounted), lost by the median order {lost['median_order']:.1%}, by the nearest camp first {lost['nearest']:.1%}, by the script {lost['script']:.1%}")
    if args.best:
        return
    hold = args.hold == "yes"
    name = f"hold_{args.hold}" + (f"_seed_{args.seed}" if args.seed else "") + ("_fresh" if args.fresh else "")
    untrained = evaluate(setup, layers(CAMPS, 0.01), held_out, hold)
    actor, log, seconds = train(setup, starts, args.seed, hold)
    values = evaluate(setup, actor, held_out, hold)
    KEPT.mkdir(parents=True, exist_ok=True)
    torch.save(actor.state_dict(), KEPT / f"{name}.pt")
    lost |= {"untrained": float((best - untrained).mean() / best.mean()), "agent": float((best - values).mean() / best.mean())}
    behind = best - values
    against = column["nearest"] - values
    passed = lost["agent"] <= 0.05 and lost["agent"] < lost["nearest"]
    print(f"agent loses {lost['agent']:.1%} of the best on held-out starts (worst start {behind.max() / best.mean():.1%}), {int((values > best + 1e-6).sum())} starts above the best fixed order. "
          f"Against the nearest camp first: {-against.mean():+.2f} ±{1.96 * against.std(ddof=1) / np.sqrt(len(against)):.2f}. {'PASS' if passed else 'MISS'}, {log[-1]['transitions']:,} transitions in {seconds:.0f} s")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps({"ruleset": setup.hash.hex(), "seed": args.seed, "episodes": log[-1]["episodes"], "transitions": log[-1]["transitions"], "training_seconds": round(seconds), "passed": passed, "best": round(float(best.mean()), 3),
                                  "lost": {k: round(v, 4) for k, v in lost.items()}, "starts": [{**{k: round(v, 3) for k, v in j.items()}, "agent": round(float(v), 3)} for j, v in zip(judged, values, strict=True)],
                                  "curve": log[4::5]}, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
