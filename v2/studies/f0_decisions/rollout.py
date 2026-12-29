"""Plays the branches of the decision experiment (docs/v2/f0_decisions.md section 4).

    "$LANESIM_PY" v2/studies/f0_decisions/rollout.py --check                     # the checks of section 5, on the CPU
    "$LANESIM_PY" v2/studies/f0_decisions/rollout.py --out DIR --device cuda     # everything. No training.

One rollout plays one branch of every situation with one policy: the side that decides
follows a script for the window, or its own choice, and then the policy plays both sides.
Two rollouts of a policy share the states, the decision phases and the random draws, and
the policy reads the observations of both seats at every decision of every branch.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

import lanesim
from lanesim.rl import evaluate, policy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "f0_pilots"))
from common import FIELD, REPOSITORY, RULES  # noqa: E402
from scripts import ALTERNATIVES, SECTION, STEPS_PER_SECOND, FarmPlayer, LastHit, View  # noqa: E402
from situations import SITUATIONS, Situation, states  # noqa: E402

SECONDS, EVERY = 300, 10  # the horizon from the decision, and the time between readings
HALF_LIFE = 60.0  # seconds, the training discount
BRANCHES = ("A", "B", "own")
RUNS = REPOSITORY / "runs" / "v2"
ACTORS = {"P1b": RUNS / "f0_b2" / "p1b" / "actors" / "000266.pt",
          "40M": RUNS / "f0_selfplay" / "from_p1b" / "actors" / "000174.pt",
          "60M": RUNS / "f0_selfplay" / "from_p1b" / "actors" / "000261.pt"}
PLAYERS = ("last-hitter", "P1b greedy", "40M greedy", "60M greedy", "P1b sampled", "40M sampled", "60M sampled")
QUANTITIES = ("gold", "discounted", "xp", "level", "hp_share", "deaths", "kills", "creep_score", "front", "our_minions", "their_minions", "own_hp", "in_reach")


def player(name: str, games: int, device: str, seed: int):
    """What plays both seats of every game: rows 2g and 2g + 1 of its input are the seats of game g."""
    if name == "last-hitter":
        return FarmPlayer()
    which, how = name.split()
    if which == "untrained":  # for the checks, which must run without the trained actors
        torch.manual_seed(seed)
        actor = policy.Actor(128).to(device)
    else:
        weights = torch.load(ACTORS[which], map_location=device, weights_only=True)
        actor = policy.Actor(weights["encoder.weight"].shape[0]).to(device)
        actor.load_state_dict(weights)
    return evaluate.ActorPlayer(actor, 2 * games, torch.device(device), how == "greedy", seed)


class Forced:
    """Gives recorded actions back, to check that forcing a champion changes nothing by itself."""

    def __init__(self, actions: np.ndarray):
        self.actions = actions

    def act(self, step: int, v: View) -> np.ndarray:
        return self.actions[step]


def scripts_of(branch: str, situations: tuple[Situation, ...], per: int) -> list:
    """(rows, script, steps of the window) of each situation, and none for the policy's own choice."""
    if branch == "own":
        return []
    out = []
    for index, situation in enumerate(situations):
        *pair, window = ALTERNATIVES[situation.decision]
        out.append((slice(index * per, (index + 1) * per), pair[BRANCHES.index(branch)][1](per), int(window * STEPS_PER_SECOND)))
    return out


def rollout(starts: list[bytes], who, scripts: list, seconds: int = SECONDS, seed: int = 41, random_phases: bool = True, record: int = 0,
            watch=None) -> tuple[np.ndarray, np.ndarray | None]:
    """The readings, (times, games, QUANTITIES), each a lead of the side that decides unless the name says otherwise.

    The side that decides sits at seat 0 of the even games and at seat 1 of the odd ones.
    `record` returns its first actions too. `watch` is called with the environment after every step.
    """
    games, steps, every = len(starts), int(seconds * STEPS_PER_SECOND), int(EVERY * STEPS_PER_SECOND)
    env = lanesim.VecEnv(RULES, games, seed=seed, episode_ticks=seconds * lanesim.TICKS_PER_SECOND + 100, random_phases=random_phases, threads=4,
                         starts=starts, starts_in_order=True)
    rows, us = np.arange(games), np.arange(games) % 2
    readings = np.zeros((steps // every + 1, games, len(QUANTITIES)), dtype=np.float32)
    recorded = np.zeros((record, games, 4), dtype=np.int32) if record else None
    lead = discounted = np.zeros(games)
    gamma, reach_steps = 2.0 ** (-1.0 / (STEPS_PER_SECOND * HALF_LIFE)), np.zeros(games)
    for step in range(steps + 1):
        if step % every == 0:
            readings[step // every] = read(env, rows, us, discounted, reach_steps / max(step, 1))
            if step == steps:
                break
        obs, mask = env.obs.copy(), env.mask.copy()
        actions = who.act(obs.reshape(2 * games, -1), mask.reshape(2 * games, -1)).reshape(games, 2, 4).astype(np.int32)
        for part, script, window in scripts:
            if step < window:
                actions[rows[part], us[part]] = script.act(step, View(obs[rows[part], us[part]], mask[rows[part], us[part]]))
        if step < record:
            recorded[step] = actions[rows, us]
        foe = obs[rows, us][:, SECTION["enemy_champion"]]
        reach_steps = reach_steps + ((foe[:, 0] > 0) & (np.hypot(foe[:, 1], foe[:, 2]) <= 0.68))
        env.step(actions)
        if watch:
            watch(env)
        gold = env.info[:, :, FIELD["gold"]]
        now = (gold[rows, us] - gold[rows, 1 - us]).astype(float)
        discounted = discounted + gamma**step * (now - lead)
        lead = now
        if env.ended.any():
            raise RuntimeError("a game ended before its horizon")
    return readings, recorded


def read(env, rows: np.ndarray, us: np.ndarray, discounted: np.ndarray, in_reach: np.ndarray) -> np.ndarray:
    info, obs = env.info, env.obs[rows, us]
    out = {name: info[rows, us, FIELD[name]] - info[rows, 1 - us, FIELD[name]] for name in ("gold", "xp", "level", "hp_share", "deaths", "kills", "creep_score")}
    ours, theirs = (obs[:, SECTION[name]].reshape(-1, 16, 10) for name in ("ally_minions", "enemy_minions"))
    x = obs[:, SECTION["self"]][:, 0] * RULES.values["lane.fountain_x"]
    front = [np.where(m[..., 0] > 0, sign * m[..., 4] * 1000.0, -np.inf).max(1) * sign + x for m, sign in ((ours, 1.0), (theirs, -1.0))]
    # Where the waves meet: halfway between the foremost minions, unknown when one side has none.
    middle = np.isfinite(front[0]) & np.isfinite(front[1])
    front = np.where(middle, (np.where(middle, front[0], 0) + np.where(middle, front[1], 0)) / 2, np.nan)
    out |= {"discounted": discounted, "front": front, "our_minions": (ours[..., 0] > 0).sum(1), "their_minions": (theirs[..., 0] > 0).sum(1),
            "own_hp": info[rows, us, FIELD["hp_share"]], "in_reach": in_reach}
    return np.stack([out[name] for name in QUANTITIES], axis=1)


def build(situations: tuple[Situation, ...], variants: int) -> list[bytes]:
    return [state for situation in situations for state in states(situation, variants)]


def check(device: str) -> None:
    """The checks of section 5. They read no decision value."""
    starts = build(SITUATIONS, 2)
    games, per = len(starts), 4
    for name in ("last-hitter", "untrained sampled"):
        first, own = rollout(starts, player(name, games, device, 7), [], 60, record=300)
        again, _ = rollout(starts, player(name, games, device, 7), [], 60)
        forced, _ = rollout(starts, player(name, games, device, 7), [(slice(0, games), Forced(own), 300)], 60)
        assert np.array_equal(first, again, equal_nan=True), f"{name}: the same branch twice differs"
        assert np.array_equal(first, forced, equal_nan=True), f"{name}: forcing the policy's own actions changes the game"
        print(f"{name}: a branch repeats exactly, and forcing the policy's own actions for 40 s changes nothing")
    for branch in BRANCHES:
        got, _ = rollout(starts, FarmPlayer(), scripts_of(branch, SITUATIONS, per), 120, random_phases=False)
        assert np.allclose(got[:, 0::2], got[:, 1::2], atol=0.05, equal_nan=True), f"branch {branch}: the mirror image differs"
    print("every script plays the mirror image of a state as the state itself")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out")
    parser.add_argument("--head-to-head", action="store_true", help="the last-hitting script against each policy from wave_even, for the whole horizon")
    parser.add_argument("--players", nargs="+", default=list(PLAYERS), choices=PLAYERS)
    parser.add_argument("--variants", type=int, default=128, help="states per situation. Each is played from both seats.")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.check:
        check(args.device)
        return 0
    if args.head_to_head:
        starts = states(next(s for s in SITUATIONS if s.name == "wave_even"), args.variants)
        for name in args.players:
            end = rollout(starts, player(name, len(starts), args.device, 43), [(slice(0, len(starts)), LastHit(len(starts)), 10**6)])[0][-1].reshape(args.variants, 2, -1).mean(1)
            print(name + ": " + ", ".join(f"{q} {end[:, i].mean():.2f} ± {1.96 * end[:, i].std(ddof=1) / len(end)**0.5:.2f}"
                                          for i, q in enumerate(QUANTITIES) if q in ("gold", "xp", "creep_score", "deaths", "own_hp")), flush=True)
        return 0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    starts = build(SITUATIONS, args.variants)
    for name in args.players:
        begin = time.monotonic()
        readings = np.stack([rollout(starts, player(name, len(starts), args.device, 43), scripts_of(branch, SITUATIONS, 2 * args.variants))[0] for branch in BRANCHES])
        # (branch, time, situation, variant, seat, quantity)
        np.savez_compressed(out / f"{name.replace(' ', '_')}.npz", readings=readings.reshape(3, readings.shape[1], len(SITUATIONS), args.variants, 2, len(QUANTITIES)))
        print(f"{name}: {len(starts) * 3} games of {SECONDS} s in {time.monotonic() - begin:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
