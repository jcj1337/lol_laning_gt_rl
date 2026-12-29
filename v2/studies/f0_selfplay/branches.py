"""One game, two branches: what does a player do because the enemy spent its attack? (docs/v2/f0_pilots.md section 3.4, H-11 and H-13)

    "$LANESIM_PY" v2/studies/f0_selfplay/branches.py agent=runs/v2/f0_selfplay/seed0/actors/000400.pt

The enemy champion has just begun an attack on a minion, 680 to 1,000 units away. The game
is copied. In branch A the enemy finishes the attack and stands still. In branch B it is
told to stop at once and stands still. The player goes on in both with the same memory.

    response = distance in branch B - distance in branch A, 48 ticks later

A positive response means that the player came closer because the attack was spent. The
second number is how often it launched an attack on the enemy champion within the window.
The timed last-hitter in the same kind of moment is the control: it ignores the enemy
champion. Cases in which the enemy's attack killed the minion are reported apart, because
the player may answer the minion's death.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

import lanesim
from lanesim import start_book
from lanesim.rl import evaluate
from lanesim.rl.ppo import Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "f0_pilots"))
from common import REPOSITORY, RULES, RULESET_PATH, SUBTICKS  # noqa: E402
from record import CHAMPION, MINION, REACH_ON_CHAMPION, WINDING, Player, Seat, describe  # noqa: E402
from state_layout import ticks_of  # noqa: E402

BOOK = REPOSITORY / "runs" / "v2" / "f0_selfplay" / "books" / "c_held_out_stopping.book"
WINDOW, EVERY = 12, 6  # environment steps
STOP = int(lanesim.Verb.STOP)


def branch(copy: lanesim.VecEnv, snapshot: bytes, player: Seat | None, memory, responder: int, stop_at: int, delay: int) -> dict[str, np.ndarray]:
    """Plays the window from the snapshot. The enemy gives one Stop at step `stop_at` and nothing else."""
    copy.restore(snapshot)
    if player:
        player.actor.h = memory.clone()
    actions = np.zeros((copy.games, 2, 4), dtype=np.int32)
    launched = np.zeros(copy.games, dtype=bool)
    before, creep = None, None
    for step in range(WINDOW):
        if player:
            actions[:, responder] = player.act(copy.obs[:, responder].copy(), copy.mask[:, responder].copy())
        actions[:, 1 - responder, 0] = STOP if step == stop_at else 0
        copy.step(actions)
        for state in ticks_of(copy, delay):
            seen = describe(state)
            if before is not None:
                launched |= ((before["action"][:, responder] == WINDING) & (seen["action"][:, responder] != WINDING)
                             & (before["target_kind"][:, responder] == CHAMPION) & (before["attack_ready_at"][:, responder] == seen["attack_ready_at"][:, responder]))
            before = seen
            creep = seen["creep_score"][:, 1 - responder]
    return {"distance": before["distance"], "alive": (before["alive"] == 1).all(1), "launched": launched, "creep": creep}


def respond(book, cfg, player: Player, enemy: Player, seed: int, device: str) -> dict[str, np.ndarray]:
    """Every branch point: the response in units, whether the player attacked in A and in B, and whether the enemy's hit killed."""
    # A controller can sit only at seat 1, so a controller that responds faces the forced enemy at seat 0.
    responder = 1 if player.kind == "controller" else 0
    envs = [evaluate.build_env(RULES, cfg, book, None, seed, 2) for _ in range(2)]
    if responder == 1:
        for env in envs:
            for game in range(env.games):
                env.set_opponent(game, lanesim.BotKind[player.name], timed=True)
    env, copy = envs
    env.reset()
    me = None if responder == 1 else Seat(player, env.games, torch.device(device), seed)
    foe = Seat(enemy, env.games, torch.device(device), seed + 1)
    actions = np.zeros((env.games, 2, 4), dtype=np.int32)
    found = {name: [] for name in ("response", "attacks_a", "attacks_b", "killed", "game")}
    steps = cfg.episode_ticks // cfg.decision_interval
    for step in range(steps - 1):
        if step % EVERY == 0 and 0 < step < steps - WINDOW - 2:
            seen = describe(ticks_of(env, cfg.observation_delay)[-1])
            left = seen["windup_ends_at"][:, 1 - responder] - seen["tick"] * SUBTICKS
            at = ((seen["alive"] == 1).all(1) & (seen["distance"] >= REACH_ON_CHAMPION) & (seen["distance"] <= 1000.0) & (seen["action"][:, 1 - responder] == WINDING)
                  & (seen["target_kind"][:, 1 - responder] == MINION) & (left > cfg.decision_interval * SUBTICKS))
            if at.any():
                snapshot, memory = env.snapshot(), None if me is None else me.actor.h.clone()
                a = branch(copy, snapshot, me, memory, responder, 4, cfg.observation_delay)
                b = branch(copy, snapshot, me, memory, responder, 0, cfg.observation_delay)
                if me:
                    me.actor.h = memory
                good = at & a["alive"] & b["alive"]
                found["response"].append((b["distance"] - a["distance"])[good])
                found["attacks_a"].append(a["launched"][good])
                found["attacks_b"].append(b["launched"][good])
                found["killed"].append((a["creep"] > b["creep"])[good])
                found["game"].append(np.flatnonzero(good))
        if me:
            actions[:, responder] = me.act(env.obs[:, responder].copy(), env.mask[:, responder].copy())
        actions[:, 1 - responder] = foe.act(env.obs[:, 1 - responder].copy(), env.mask[:, 1 - responder].copy())
        env.step(actions)
    return {name: np.concatenate(parts) if parts else np.zeros(0) for name, parts in found.items()}


def interval(values: np.ndarray, games: np.ndarray, rng: np.random.Generator) -> str:
    """The mean, with a 95% bootstrap interval over games."""
    names = np.unique(games)
    if len(names) < 10:
        return f"not estimable ({len(names)} games)"
    total = np.array([values[games == game].sum() for game in names])
    count = np.array([(games == game).sum() for game in names])
    draws = rng.integers(0, len(names), size=(2000, len(names)))
    low, high = np.percentile(total[draws].sum(1) / count[draws].sum(1), (2.5, 97.5))
    return f"{values.mean():8.3f} [{low:.3f}, {high:.3f}]"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("player", metavar="NAME=ACTOR")
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    book = start_book.read(BOOK, RULES)
    cfg = Config(ruleset=str(RULESET_PATH), episode_ticks=18000)
    name, _, path = args.player.partition("=")
    agent, rng = Player(name, "actor", path), np.random.default_rng(args.seed)
    for player in (agent, Player("LAST_HITTER", "controller")):
        found = respond(book, cfg, player, agent, args.seed, args.device)
        print(f"\n{player.name}, the enemy played by {name}: {len(found['response'])} branch points")
        for label, chosen in (("all", np.ones(len(found["response"]), dtype=bool)), ("the enemy's hit did not kill", ~found["killed"].astype(bool))):
            games = found["game"][chosen]
            print(f"  {label:<30}response in units     {interval(found['response'][chosen].astype(float), games, rng)}, median {np.median(found['response'][chosen]) if chosen.any() else float('nan'):.1f}")
            for branch_name, what in (("attacks_a", "attack finished"), ("attacks_b", "attack stopped")):
                print(f"  {'':<30}attacks, {what:<16}{interval(found[branch_name][chosen].astype(float), games, rng)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
