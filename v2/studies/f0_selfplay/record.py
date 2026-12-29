"""Plays matches between any two players and keeps the true state of every tick (docs/v2/f0_selfplay.md section 5).

    from record import Player, play_match

A player is an actor, the uniform-random policy, or one of the scripted controllers. Every
start of a book is played once. The result holds one array per quantity, of shape (games,
ticks) or (games, ticks, 2 seats), and the states themselves for the games that are asked
for, from which `export_replays.py` makes files for the viewer. No player sees any of it.

A position is given from the seat's own side: its own base is at negative x.
"""

from dataclasses import dataclass, field

import numpy as np
import torch

import lanesim
from lanesim.rl import evaluate, policy
from lanesim.rl.random_policy import random_actions

from common import RULES, VALUES
from state_layout import STATE, ticks_of

CHAMPION, MINION, TOWER = int(lanesim.RefKind.CHAMPION), int(lanesim.RefKind.MINION), int(lanesim.RefKind.TOWER)
WINDING, ATTACK, RECALL = int(lanesim.Action.WINDING_UP), int(lanesim.Order.ATTACK), int(lanesim.Order.RECALL)
SIDE = np.array([1.0, -1.0], dtype=np.float32)
KINDS = ("melee", "caster", "siege")
OUTER = np.array([[-VALUES["lane.outer_tower_x"], VALUES["lane.outer_tower_y"]], [VALUES["lane.outer_tower_x"], -VALUES["lane.outer_tower_y"]]], dtype=np.float32)
INNER = np.array([[-VALUES["lane.inner_tower_x"], VALUES["lane.inner_tower_y"]], [VALUES["lane.inner_tower_x"], -VALUES["lane.inner_tower_y"]]], dtype=np.float32)
TOWER_REACH = float(VALUES["tower.attack_range"] + VALUES["champion.radius"])
REACH_ON_MINION = np.array([VALUES["champion.attack_range"] + VALUES["champion.radius"] + VALUES[f"{kind}.radius"] for kind in KINDS], dtype=np.float32)
REACH_ON_CHAMPION = float(VALUES["champion.attack_range"] + 2 * VALUES["champion.radius"])


@dataclass
class Player:
    name: str
    kind: str  # "actor", "random" or "controller"
    path: str = ""  # of an actor's saved parameters
    greedy: bool = True


class Seat:
    """One seat of every game, played from Python."""

    def __init__(self, player: Player, games: int, device: torch.device, seed: int):
        self.player = player
        self.rng = np.random.default_rng(seed)
        self.actor = None
        if player.kind == "actor":
            weights = torch.load(player.path, map_location=device, weights_only=True)
            actor = policy.Actor(weights["encoder.weight"].shape[0]).to(device)
            actor.load_state_dict(weights)
            self.actor = evaluate.ActorPlayer(actor, games, device, player.greedy, seed)

    def act(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return self.actor.act(obs, mask) if self.actor else random_actions(mask, self.rng)


@dataclass
class Match:
    players: tuple[str, str]
    table: list[dict]
    data: dict[str, np.ndarray]
    states: dict[int, np.ndarray] = field(default_factory=dict)  # by game: (ticks + 1,) of STATE


def describe(s: np.ndarray) -> dict[str, np.ndarray]:
    """What is kept of these states. `s` is any shape of STATE, and a quantity per seat gets a last axis of 2."""
    c, m = s["champions"], s["minions"]
    x, y = c["x"] * SIDE, c["y"] * SIDE
    alive = m["alive"] == 1
    out = {name: c[name].astype(np.int64) for name in ("hp", "gold", "xp", "creep_score", "kills", "attack_ready_at", "windup_ends_at", "champion_hit_at",
                                                       "alive", "level", "order", "action")}
    out |= {"x": x, "y": y, "tick": s["tick"].astype(np.int64), "target_kind": c["target"]["kind"].astype(np.int64), "target_serial": c["target"]["serial"].astype(np.int64)}
    out["distance"] = np.hypot(c["x"][..., 0] - c["x"][..., 1], c["y"][..., 0] - c["y"][..., 1])
    out["minions"] = alive.sum(-1)
    # The foremost minion of each team, from its own side. An empty lane has none.
    front = np.where(alive, m["x"] * SIDE[:, None], -np.inf).max(-1)
    out["front"] = np.where(np.isfinite(front), front, np.nan)
    # The enemy team's minions as each seat meets them.
    foe, foe_alive = m[..., ::-1, :], alive[..., ::-1, :]
    away = np.hypot(foe["x"] - c["x"][..., None], foe["y"] - c["y"][..., None])
    out["minions_on_champion"] = (foe_alive & (foe["target"]["kind"] == CHAMPION)).sum(-1)
    reach = foe_alive & (away <= REACH_ON_MINION[foe["kind"]])
    attack_damage = DAMAGE[c["level"]][..., None]
    out["enemy_in_reach"] = reach.sum(-1)
    out["killable_in_reach"] = (reach & (foe["hp"] <= attack_damage)).sum(-1)
    # Melee minions that would answer an attack on the enemy champion: near the victim, and with us in their search range.
    victim_x, victim_y = c["x"][..., ::-1, None], c["y"][..., ::-1, None]
    out["melee_called"] = (foe_alive & (foe["kind"] == 0) & (np.hypot(foe["x"] - victim_x, foe["y"] - victim_y) <= VALUES["minion.help_range"])
                           & (away <= VALUES["melee.acquisition_range"])).sum(-1)
    towers = s["towers"]
    enemy_outer, enemy_inner = OUTER[::-1], INNER[::-1]
    out["to_enemy_outer"] = np.where(towers["alive"][..., ::-1, 0] == 1, np.hypot(c["x"] - enemy_outer[:, 0], c["y"] - enemy_outer[:, 1]), np.inf)
    out["to_enemy_inner"] = np.hypot(c["x"] - enemy_inner[:, 0], c["y"] - enemy_inner[:, 1])
    out["to_own_outer"] = np.hypot(c["x"] - OUTER[:, 0], c["y"] - OUTER[:, 1])
    out["tower_on_champion"] = (towers["target"]["kind"][..., ::-1, :] == CHAMPION).any(-1)
    out["tower_hp"] = towers["hp"][..., 0].astype(np.int64)
    return out


def by_level(name: str) -> np.ndarray:
    """A champion's value at each level, 0 at the index 0."""
    game = lanesim.Game(RULES)
    out = [0]
    for level in range(1, 19):
        game.step([lanesim.set_champion_level(0, level)], 1)
        out.append(int(game.champions()[name][0]))
    return np.array(out, dtype=np.int64)


DAMAGE, MAX_HP = by_level("attack_damage"), by_level("max_hp")


def play_match(book, cfg, players: tuple[Player, Player], seed: int, device: str = "cpu", keep_states: tuple[int, ...] = (), threads: int = 2) -> Match:
    """Every start of the book once, `players[0]` at seat 0. A controller can sit only at seat 1, and is timed."""
    env = evaluate.build_env(RULES, cfg, book, None, seed, threads)
    first, second = players
    if first.kind == "controller":
        raise ValueError("a scripted controller sits at seat 1")
    for game in range(env.games):
        env.set_opponent(game, lanesim.BotKind[second.name] if second.kind == "controller" else None, timed=second.kind == "controller")
    env.reset()
    seats = [Seat(player, env.games, torch.device(device), seed + index) if player.kind != "controller" else None for index, player in enumerate(players)]
    steps = cfg.episode_ticks // cfg.decision_interval
    ticks = steps * cfg.decision_interval
    begin = ticks_of(env, cfg.observation_delay)[-1]
    data: dict[str, np.ndarray] = {}
    kept = {game: np.zeros(ticks + 1, dtype=STATE) for game in keep_states}
    for game in kept:
        kept[game][0] = begin[game]
    actions = np.zeros((env.games, 2, 4), dtype=np.int32)
    failed = np.zeros(env.games, dtype=bool)
    for step in range(steps):
        obs, mask = env.obs.copy(), env.mask.copy()
        for index, seat in enumerate(seats):
            if seat:
                actions[:, index] = seat.act(obs[:, index], mask[:, index])
        env.step(actions)
        if step == steps - 1:
            break  # the last step begins every game's next episode
        failed |= env.ended != 0
        states = ticks_of(env, cfg.observation_delay)
        at = step * cfg.decision_interval
        for name, value in describe(states).items():
            if name not in data:
                kind = np.float32 if value.dtype.kind == "f" else (bool if value.dtype == bool else np.int32)
                data[name] = np.zeros((env.games, ticks - cfg.decision_interval, *value.shape[2:]), dtype=kind)
            data[name][:, at : at + cfg.decision_interval] = np.moveaxis(value, 0, 1)
        for game in kept:
            kept[game][at + 1 : at + 1 + cfg.decision_interval] = states[:, game]
    if failed.any():
        raise RuntimeError(f"{int(failed.sum())} games did not run to their time limit")
    kept = {game: states[: ticks - cfg.decision_interval + 1] for game, states in kept.items()}
    return Match((first.name, second.name), book.table, data, kept)
