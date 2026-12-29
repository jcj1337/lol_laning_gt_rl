"""Potential-based shaping on a game small enough to solve exactly (docs/v2/rewards.md section 4).

The toy has the one decision that matters for reward design here: go on farming, or try to end the
game. A state is a lead of 0 to 20. Farming usually adds one. An attempt to finish wins with a chance that
grows with the lead, and a failed attempt costs three. A step stands for ten seconds.

Part 1 solves it exactly under several rewards and compares the best policies. Part 2 trains
a tabular actor-critic with GAE, to see what a potential does to learning when it changes nothing about
what is best.

    "$LANESIM_PY" studies/rift_rewards/shaping.py          # from v2/, about ten seconds
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LEADS = 21
FARM, FINISH = 0, 1
STEP_SECONDS = 10.0
WIN = 10.0
FARM_WORKS = 0.8
FALL = 3


def chance(lead: np.ndarray) -> np.ndarray:
    """The chance that an attempt to finish wins: 2% without a lead, 62% with the largest."""
    return 0.02 + 0.03 * lead


def discount(half_life: float) -> float:
    return float(2.0 ** (-STEP_SECONDS / half_life))


@dataclass(frozen=True)
class Reward:
    """win at the end, plus `lead` for each point of lead by its difference, plus a potential phi."""

    name: str
    win: float = WIN
    lead: float = 0.0
    phi: np.ndarray | None = None
    phi_discount: float | None = None
    """The discount inside the potential term. None is the learner's own, which is the correct one."""
    phi_at_the_end: bool = False
    """The mistake of keeping the last state's potential when the game ends."""


def transitions() -> tuple[np.ndarray, np.ndarray]:
    """The chance of each next lead, shape (actions, leads, leads), and the chance to win, shape (actions, leads)."""
    move, won = np.zeros((2, LEADS, LEADS)), np.zeros((2, LEADS))
    for lead in range(LEADS):
        move[FARM, lead, min(lead + 1, LEADS - 1)] += FARM_WORKS
        move[FARM, lead, lead] += 1.0 - FARM_WORKS
        won[FINISH, lead] = chance(np.float64(lead))
        move[FINISH, lead, max(lead - FALL, 0)] = 1.0 - won[FINISH, lead]
    return move, won


MOVE, WON = transitions()


def expected_pay(r: Reward, g: float) -> np.ndarray:
    """The expected reward of each action in each state, shape (actions, leads)."""
    leads = np.arange(LEADS, dtype=float)
    out = WON * r.win + r.lead * (MOVE * (leads - leads[:, None])).sum(axis=-1)
    if r.phi is not None:
        inner = g if r.phi_discount is None else r.phi_discount
        end = r.phi if r.phi_at_the_end else np.zeros(LEADS)
        out = out + inner * (MOVE @ r.phi + WON * end) - r.phi
    return out


def solve(r: Reward, g: float) -> tuple[np.ndarray, np.ndarray]:
    """The value of each action in each state, shape (leads, actions), and the best policy, by policy iteration."""
    pay = expected_pay(r, g)
    policy = np.zeros(LEADS, dtype=int)
    every = np.arange(LEADS)
    while True:
        v = np.linalg.solve(np.eye(LEADS) - g * MOVE[policy, every], pay[policy, every])
        q = (pay + g * MOVE @ v).T
        better = np.where(q.max(axis=1) > q[every, policy] + 1e-10, q.argmax(axis=1), policy)
        if (better == policy).all():
            return q, policy
        policy = better


def first_finish(policy: np.ndarray) -> str:
    where = np.flatnonzero(policy == FINISH)
    return "never" if len(where) == 0 else f"from a lead of {where[0]}"


def worth(finish: np.ndarray, g: float) -> float:
    """What a policy, given by its chance to finish in each state, is worth from an even game when only winning counts."""
    weights = np.stack([1.0 - finish, finish])[:, :, None]
    return float(np.linalg.solve(np.eye(LEADS) - g * (weights * MOVE).sum(axis=0), finish * WON[FINISH] * WIN)[0])


def part_one(out: dict) -> None:
    leads = np.arange(LEADS, dtype=float)
    phis = {"0.5 per point of lead": 0.5 * leads, "a random potential": np.random.default_rng(1).normal(0.0, 5.0, LEADS), "the exact value itself": None}
    rows = []
    for half_life in (60.0, 180.0, 300.0):
        g = discount(half_life)
        q, best = solve(Reward("win"), g)
        phis["the exact value itself"] = q.max(axis=1)
        rewards = [Reward("win alone")]
        rewards += [Reward(f"win + potential, {name}", phi=phi) for name, phi in phis.items()]
        rewards += [Reward(f"win + {weight} per point of lead, by its difference", lead=weight) for weight in (0.1, 0.5, 1.0, 2.0)]
        rewards += [Reward("win + potential with discount 1 inside", phi=0.5 * leads, phi_discount=1.0), Reward("win + potential, not 0 at the end", phi=0.5 * leads, phi_at_the_end=True),
                    Reward("only the lead, by its difference", win=0.0, lead=0.5)]
        top = worth(best.astype(float), g)
        print(f"\nHalf-life {half_life:.0f} s (discount {g:.4f} per step). Best when only winning counts: finish {first_finish(best)}.")
        for r in rewards:
            q, policy = solve(r, g)
            share = worth(policy.astype(float), g) / top
            rows.append({"half_life": half_life, "reward": r.name, "finish": first_finish(policy), "same_policy": bool((policy == best).all()), "share_of_best": round(share, 4)})
            print(f"  {r.name:52s} finish {first_finish(policy):20s} worth {share:6.1%} of the best")
        shaped = solve(Reward("x", phi=0.5 * leads), g)[0]
        plain = solve(Reward("win"), g)[0]
        assert np.abs(shaped - (plain - (0.5 * leads)[:, None])).max() < 1e-9, "Q with a potential is Q minus the potential"
    out["exact"] = rows


def train(phi: np.ndarray, start: np.ndarray, g: float, trace: float, updates: int, seeds: int = 20, games: int = 8, steps: int = 64, critic_rate: float = 0.5, actor_rate: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    """Tabular actor-critics with GAE, one for each seed, side by side.

    Returns the chance to finish, shape (updates, seeds, leads), and the last critics. The random numbers
    do not depend on the reward, so two rewards meet the same luck.
    """
    rng = np.random.default_rng(2026)
    logits, v = np.zeros((seeds, LEADS)), np.tile(start, (seeds, 1))
    who = np.arange(seeds)[:, None]
    lead = np.zeros((seeds, games), dtype=int)
    history = np.empty((updates, seeds, LEADS))
    for u in range(updates):
        s, n = np.empty((2, steps, seeds, games), dtype=int)
        a, won = np.empty((2, steps, seeds, games), dtype=bool)
        for t in range(steps):
            draw = rng.random((2, seeds, games))
            finish = draw[0] < 1.0 / (1.0 + np.exp(-logits[who, lead]))
            s[t], a[t] = lead, finish
            won[t] = finish & (draw[1] < chance(lead))
            up = np.where(draw[1] < FARM_WORKS, np.minimum(lead + 1, LEADS - 1), lead)
            n[t] = np.where(finish, np.maximum(lead - FALL, 0), up)
            lead = np.where(won[t], 0, n[t])
        r = WIN * won + np.where(won, 0.0, g * phi[n]) - phi[s]
        error = r + np.where(won, 0.0, g * v[who, n]) - v[who, s]
        advantage = np.empty_like(error)
        following = np.zeros((seeds, games))
        for t in range(steps - 1, -1, -1):
            following = error[t] + np.where(won[t], 0.0, g * trace * following)
            advantage[t] = following
        chance_now = 1.0 / (1.0 + np.exp(-logits[who, s]))
        every = np.broadcast_to(who, s.shape)
        visits, moved = np.zeros((seeds, LEADS)), np.zeros((seeds, LEADS))
        np.add.at(visits, (every, s), 1.0)
        np.add.at(moved, (every, s), advantage)
        v += critic_rate * moved / np.maximum(visits, 1.0)
        np.add.at(logits, (every, s), actor_rate * advantage * (a - chance_now) / (steps * games))
        logits = np.clip(logits, -6.0, 6.0)
        history[u] = 1.0 / (1.0 + np.exp(-logits))
    return history, v


def part_two(out: dict) -> None:
    g = discount(180.0)
    exact = solve(Reward("win"), g)[0].max(axis=1)
    top = worth((solve(Reward("win"), g)[1] == FINISH).astype(float), g)
    leads = np.arange(LEADS, dtype=float)
    zero = np.zeros(LEADS)
    potentials = {"no potential": zero, "0.25 per point of lead": 0.25 * leads, "the exact value": exact, "the exact value, wrong sign": -exact}
    seeds, updates = 20, 300
    print(f"\nA learner with GAE, half-life 180 s, {seeds} seeds. Updates until the policy is worth 90% of the best, and its worth after {updates}.")
    rows = []
    for trace in (0.95, 0.5):
        for name, phi in potentials.items():
            history = train(phi, zero, g, trace, updates, seeds)[0][::5]
            curves = np.array([[worth(at[seed], g) / top for at in history] for seed in range(seeds)])
            reached = [5 * int(np.argmax(c >= 0.9)) if (c >= 0.9).any() else updates for c in curves]
            rows.append({"trace": trace, "potential": name, "updates_to_90": float(np.median(reached)), "at_20": round(float(curves[:, 4].mean()), 3), "at_the_end": round(float(curves[:, -1].mean()), 3)})
            print(f"  trace {trace:.2f}  {name:30s} median {np.median(reached):5.0f} updates, {curves[:, 4].mean():.0%} after 20, {curves[:, -1].mean():.1%} at the end")
    # A potential in the reward and the same function in the first critic are one learner (Wiewiora 2003).
    phi = 0.25 * leads
    shaped, v_shaped = train(phi, zero, g, 0.95, updates, 3)
    warm, v_warm = train(zero, phi, g, 0.95, updates, 3)
    gap = float(np.abs(shaped - warm).max())
    print(f"  Potential in the reward against the same function as the critic's start: the policies differ by at most {gap:.1e} over {updates} updates, the critics by the potential (at most {np.abs(v_warm - v_shaped - phi).max():.1e} besides).")
    out["learner"] = rows
    out["warm_start_gap"] = gap


def main() -> None:
    out: dict = {}
    part_one(out)
    part_two(out)
    target = Path(__file__).resolve().parent / "results" / "shaping.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
