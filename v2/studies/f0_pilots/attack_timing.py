"""Does an agent time its attacks, or attack without pause? (docs/v2/f0_pilots.md section 10.10)

    "$LANESIM_PY" v2/studies/f0_pilots/attack_timing.py --run runs/v2/f0_b2/p1b
    "$LANESIM_PY" v2/studies/f0_pilots/attack_timing.py --run runs/v2/f0_b2/p1b --example 20

Plays every start of the stopping book of P1b with the run's agent, greedy and sampled, and
with the timed last-hitter and the timed `Pusher` on the mirror book. It reads the true
state of every tick and follows each attack on a minion from its launch to its landing. No
agent sees any of this. The actors that the run saved at its evaluations are played too.

An attack is a last hit when the creep score rises in the tick its missile lands. A minion
is killable when its HP is at most the champion's attack damage. A decision to hold is a
tick in which the attack is ready, an enemy minion is inside the reach, and the champion is
not winding up. The share of such ticks says how patient a player is, and patience that
depends on whether a killable minion is there is what timing means here.
"""

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import lanesim
from lanesim import MinionKind, start_book
from lanesim.rl import checkpoint, evaluate, policy

from common import FIELD, KIND_NAMES, ON_MINION, REPOSITORY, RULES, SUBTICKS, WINDING_UP, reach

BOOKS = REPOSITORY / "runs" / "v2" / "f0_pilots" / "books"
CHAMPION_SHOT = int(lanesim.ProjectileSource.CHAMPION)
REACH = np.array([reach(MinionKind(kind)) for kind in range(len(KIND_NAMES))])
HEADER_BYTES, STATE = 136, lanesim.STATE_SIZE


def ticks_of(env: lanesim.VecEnv, game: lanesim.Game, index: int, snapshot: bytes, delay: int):
    """The states after each tick of the latest environment step, oldest first, loaded into `game`."""
    kept = max(delay + 1, 2)
    per_game = int.from_bytes(snapshot[40:48], "little")
    history = HEADER_BYTES + (index + 1) * per_game - kept * STATE
    game.restore(snapshot[history - STATE : history])
    now = game.tick
    for tick in range(now - env.decision_interval + 1, now + 1):
        at = history + (tick % kept) * STATE
        game.restore(snapshot[at : at + STATE])
        if game.tick != tick:
            raise RuntimeError("the history of a snapshot is not laid out as expected")
        yield tick


class Follower:
    """The attacks of one champion in one game, and the ticks in which it could have begun one."""

    def __init__(self, seat: int):
        self.seat = seat
        self.winding_on = None  # the target and its state while the champion winds up
        self.shots = 0
        self.creep_score = None
        self.in_flight = []
        self.attacks = []
        self.windups = 0
        self.ready = defaultdict(int)  # by whether a killable minion was inside the reach
        self.held = defaultdict(int)

    def tick(self, game: lanesim.Game) -> None:
        me = game.champions()[self.seat]
        minions = game.minions()
        shots = game.projectiles()
        shots = shots[(shots["team"] == self.seat) & (shots["source"] == CHAMPION_SHOT)]
        winding = me["action"] == WINDING_UP
        credited = 0 if self.creep_score is None else int(me["creep_score"]) - self.creep_score
        # Landings first: a missile that is gone has hit, or its target died before it.
        left = sorted(int(serial) for serial in shots["target_serial"])
        for attack in list(self.in_flight):
            if attack["serial"] in left:
                left.remove(attack["serial"])
                continue
            self.in_flight.remove(attack)
            attack["last_hit"] = credited > 0
            credited -= attack["last_hit"]
            attack["landed"] = game.tick
        if self.winding_on is not None and not winding and left:
            self.attacks.append({**self.winding_on, "launched": game.tick, "last_hit": False, "landed": None})
            self.in_flight.append(self.attacks[-1])
        self.creep_score = int(me["creep_score"])
        if winding and me["target_kind"] == ON_MINION:
            # Each team numbers its own minions, so a serial alone names two of them.
            target = minions[(minions["team"] != self.seat) & (minions["serial"] == me["target_serial"])]
            if self.winding_on is None:
                self.windups += 1
            if len(target):
                self.winding_on = {"serial": int(target["serial"][0]), "hp": float(target["hp"][0]) / float(me["attack_damage"]),
                                   "share": float(target["hp"][0]) / float(target["max_hp"][0]), "kind": KIND_NAMES[MinionKind(int(target["kind"][0]))]}
        else:
            self.winding_on = None
        if me["alive"]:
            enemies = minions[minions["team"] != self.seat]
            near = enemies[np.hypot(enemies["x"] - me["x"], enemies["y"] - me["y"]) <= REACH[enemies["kind"]]]
            if len(near) and (winding or me["attack_ready_at"] <= game.tick * SUBTICKS):
                killable = bool((near["hp"] <= me["attack_damage"]).any())
                self.ready[killable] += 1
                self.held[killable] += not winding


def follow(book, cfg, seat: int, player, controller: str, timed: bool) -> tuple[list[Follower], np.ndarray]:
    env = evaluate.build_env(RULES, cfg, book, None, cfg.seed + 1, 2)
    for game in range(env.games):
        env.set_opponent(game, lanesim.BotKind[controller], timed=timed)
    env.reset()
    followers = [Follower(seat) for _ in range(env.games)]
    state = lanesim.Game(RULES)
    actions = np.zeros((env.games, lanesim.SEATS, 4), dtype=np.int32)
    # The last step is left out: the environment has already begun the next episode after it.
    for _ in range(math.ceil(cfg.episode_ticks / cfg.decision_interval) - 1):
        actions[:, 0] = player.act(env.obs[:, 0].copy(), env.mask[:, 0].copy())
        env.step(actions)
        snapshot = env.snapshot()
        for index, follower in enumerate(followers):
            for _ in ticks_of(env, state, index, snapshot, cfg.observation_delay):
                follower.tick(state)
    final = env.info[:, seat].copy()
    return followers, final


def share(top: float, bottom: float) -> str:
    return f"{top / bottom:6.0%}" if bottom else "     -"


def summary(name: str, followers: list[Follower], final: np.ndarray) -> str:
    attacks = [attack for follower in followers for attack in follower.attacks if attack["landed"]]
    hp = np.array([attack["hp"] for attack in attacks]) if attacks else np.zeros(0)
    hits = sum(attack["last_hit"] for attack in attacks)
    games = len(followers)
    ready = {key: sum(f.ready[key] for f in followers) for key in (True, False)}
    held = {key: sum(f.held[key] for f in followers) for key in (True, False)}
    return (f"{name:<22}{final[:, FIELD['creep_score']].mean():>7.2f}{share(final[:, FIELD['creep_score']].sum(), final[:, FIELD['enemy_minion_deaths_in_range']].sum()):>9}"
            f"{len(attacks) / games:>10.1f}{share(hits, len(attacks)):>10}{(float(np.median(hp)) if len(hp) else float('nan')):>10.2f}{share((hp <= 1).sum(), len(hp)):>11}"
            f"{share(held[False], ready[False]):>14}{share(held[True], ready[True]):>13}{final[:, FIELD['deaths']].mean():>8.2f}")


HEADING = (f"{'player':<22}{'CS':>7}{'capture':>9}{'attacks':>10}{'last hit':>10}{'HP at it':>10}{'killable':>11}{'held, none':>14}{'held, some':>13}{'deaths':>8}\n"
           f"{'':<22}{'':>7}{'':>9}{'landed':>10}{'share':>10}{'median':>10}{'at launch':>11}{'killable':>14}{'killable':>13}")


def example(name: str, follower: Follower, start_tick: int) -> None:
    print(f"  {name}")
    for attack in follower.attacks:
        at = (attack["launched"] - start_tick) / lanesim.TICKS_PER_SECOND
        print(f"    {at:5.1f} s  {attack['kind']:<6} at {attack['share']:4.0%} HP, {attack['hp']:4.1f} attacks from death: {'LAST HIT' if attack['last_hit'] else 'no'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--example", type=int, help="also list every attack from this start of the book")
    parser.add_argument("--history", action="store_true", help="also play the actors saved during the run, greedy")
    args = parser.parse_args()
    run = Path(args.run)
    cfg = checkpoint.saved_config(run / "checkpoint.pt")
    path = BOOKS / "p1b_held_out_stopping.book"
    book, mirror = start_book.read(path, RULES), start_book.read(path.with_name(path.stem + "_mirror.book"), RULES)
    actors = sorted((run / "actors").glob("*.pt"))

    def agent(file: Path, greedy: bool):
        actor = policy.Actor(cfg.width)
        actor.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        return evaluate.ActorPlayer(actor, len(book), torch.device("cpu"), greedy, seed=cfg.seed)

    players = {"agent, greedy": (book, 0, agent(actors[-1], True), "STILL", False), "agent, sampled": (book, 0, agent(actors[-1], False), "STILL", False),
               "last-hitter, timed": (mirror, 1, evaluate.ContinuePlayer(), "LAST_HITTER", True), "Pusher, timed": (mirror, 1, evaluate.ContinuePlayer(), "PUSHER", True)}
    if args.history:
        players |= {f"  update {int(file.stem)}, greedy": (book, 0, agent(file, True), "STILL", False) for file in actors[:-1]}
    print(f"{book.name}, {len(book)} starts, one draw of the phases. HP is in attacks of the champion.\n{HEADING}")
    followed = {}
    for name, (starts, seat, player, controller, timed) in players.items():
        followed[name], final = follow(starts, cfg, seat, player, controller, timed)
        print(summary(name, followed[name], final), flush=True)
    if args.example is not None:
        row = book.table[args.example]
        print(f"\nstart {args.example}: {row}")
        for name in ("agent, greedy", "last-hitter, timed", "Pusher, timed"):
            example(name, followed[name][args.example], row["tick"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
