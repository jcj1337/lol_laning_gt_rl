"""The engine's state as NumPy records, and the true state of every tick of a batch of games.

`State` in v2/engine/core/state.hpp is plain bytes without padding, and a snapshot of a
`VecEnv` holds the last states of every game. Reading them in place gives every tick of
many games at once, which `Game.restore` in a loop would make far too slow. `check_layout`
compares the records with what the engine's own views say.
"""

import numpy as np

import lanesim

REF = np.dtype([("serial", "<u4"), ("kind", "u1"), ("slot", "u1"), ("reserved", "<u2")])
CHAMPION = np.dtype([("x", "<f4"), ("y", "<f4"), ("destination_x", "<f4"), ("destination_y", "<f4"), ("target", REF), ("hp", "<i4"), ("gold", "<i4"),
                     ("xp", "<i4"), ("creep_score", "<u4"), ("kills", "<u4"), ("attack_ready_at", "<u4"), ("windup_began_at", "<u4"),
                     ("windup_ends_at", "<u4"), ("respawn_at", "<u4"), ("recall_ends_at", "<u4"), ("fountain_heal_at", "<u4"), ("help_until", "<u4"),
                     ("champion_hit_at", "<u4"), ("regen_carry", "<u4"),
                     ("mana", "<i4"), ("mana_regen_carry", "<u4"), ("orb_ready_at", "<u4"),
                     ("gold_spent", "<i4"), ("items", "u1", 8), ("alive", "u1"), ("level", "u1"), ("order", "u1"), ("action", "u1")])
TOWER = np.dtype([("hp", "<i4"), ("target", REF), ("attack_ready_at", "<u4"), ("windup_ends_at", "<u4"), ("alive", "u1"), ("action", "u1"),
                  ("engaged", "u1"), ("ramp", "u1"), ("ramp_resets_at", "<u4")])
MINION = np.dtype([("x", "<f4"), ("y", "<f4"), ("serial", "<u4"), ("hp", "<i4"), ("target", REF), ("attack_ready_at", "<u4"), ("windup_ends_at", "<u4"),
                   ("retarget_at", "<u4"), ("dies_at", "<u4"), ("alive", "u1"), ("kind", "u1"), ("action", "u1"), ("engaged", "u1"), ("upgrades", "u1"),
                   ("reserved", "u1", 3)])
PROJECTILE = np.dtype([("x", "<f4"), ("y", "<f4"), ("target", REF), ("attack_damage", "<i4"), ("began_at", "<u4"), ("alive", "u1"), ("source", "u1"),
                       ("tower_slot", "u1"), ("reserved", "u1")])
AREA = np.dtype([("x", "<f4"), ("y", "<f4"), ("lands_at", "<u4"), ("cast_at", "<u4"), ("damage", "<i4"), ("alive", "<u4")])
STATE = np.dtype([("mechanics_version", "<u4"), ("tick", "<u4"), ("ruleset_hash", "u1", 32), ("failure", "u1"), ("reserved", "u1", 3),
                  ("next_serial", "<u4", 2), ("spawner", "u1", 24), ("champions", CHAMPION, 2), ("towers", TOWER, (2, lanesim.TOWERS_PER_TEAM)),
                  ("minions", MINION, (2, lanesim.MINIONS_PER_TEAM)), ("projectiles", PROJECTILE, (2, lanesim.PROJECTILES_PER_TEAM)), ("areas", AREA, 2)])
assert STATE.itemsize == lanesim.STATE_SIZE
BATCH_HEADER = 136


def ticks_of(env: lanesim.VecEnv, delay: int) -> np.ndarray:
    """The states after each tick of the latest environment step: (decision interval, games) of STATE, oldest first."""
    snapshot = np.frombuffer(env.snapshot(), dtype=np.uint8)
    kept = max(delay + 1, 2)
    if env.decision_interval > kept:
        raise ValueError("the snapshot keeps fewer states than an environment step has ticks")
    per_game = snapshot[BATCH_HEADER:].reshape(env.games, -1)
    states = np.ascontiguousarray(per_game[:, -kept * STATE.itemsize:]).view(STATE).reshape(env.games, kept)
    now = states["tick"].max(axis=1)
    back = np.arange(env.decision_interval - 1, -1, -1)[:, None]
    ticks = now[None] - back
    chosen = states[np.arange(env.games)[None], ticks % kept]
    # A game that began a new episode in this step has no states of its own from before.
    return chosen


def check_layout(rules: lanesim.Ruleset) -> None:
    """Plays a minute of two scripted controllers and compares the records with the engine's views."""
    game = lanesim.Game(rules)
    bots = (lanesim.BotKind.LAST_HITTER, lanesim.BotKind.PUSHER)
    game.step([lanesim.buy_item(1, lanesim.ITEM_KEYS.index("ruby_crystal"))])
    for _ in range(20):
        game.step(ticks=151, bots=bots)
        state = np.frombuffer(game.snapshot(), dtype=STATE)[0]
        champions = game.champions()
        for name in ("x", "y", "hp", "gold", "xp", "creep_score", "attack_ready_at", "windup_ends_at", "help_until", "mana", "orb_ready_at", "alive", "level", "order", "action"):
            assert (state["champions"][name] == champions[name]).all(), name
        assert (state["champions"]["items"] == champions["items"]).all() and state["champions"]["gold_spent"].tolist() == [0, 40000]
        minions = state["minions"][state["minions"]["alive"] == 1]
        view = game.minions()
        for name in ("x", "y", "serial", "hp", "kind", "action", "attack_ready_at"):
            assert (minions[name] == view[name]).all(), name
        assert (minions["target"]["kind"] == view["target_kind"]).all()
        assert (state["towers"]["hp"].ravel() == game.towers()["hp"]).all()
