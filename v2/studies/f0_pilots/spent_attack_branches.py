"""The two-branch test of docs/v2/f0_pilots.md section 3.4, on two scripts.

    "$LANESIM_PY" v2/studies/f0_pilots/spent_attack_branches.py

The same game is played twice from the tick at which the enemy begins an attack on a
minion. In one branch the enemy carries it out, in the other it is told to stop. The enemy
stands still afterwards in both, so a difference in distance 45 ticks later is seat 0's
doing. The control without the behaviour is the scripted last-hitter, which never reads
the enemy champion. The control with it is a script that walks in while the enemy's
attack is down and out while it is up.
"""

import numpy as np

import lanesim
from lanesim import BotKind, MinionKind

from common import ON_MINION, RULES, SUBTICKS, VALUES, WINDING_UP

LAST_HITTER = BotKind.LAST_HITTER
# Ticks from the start of the enemy's windup until its attack is available again at level 1.
HORIZON = 45
# How far apart the centres of two champions may be for an attack to begin: 680 units.
REACH = float(VALUES["champion.attack_range"] + 2 * VALUES["champion.radius"])
# Events are taken with the champions from the reach to this far apart.
FARTHEST = 1000.0


def tether(game):
    """In to 40 units inside the reach while the enemy's attack is down, out to 80 beyond it while it is up."""
    c = game.champions()
    me, foe = c[0], c[1]
    if not me["alive"] or not foe["alive"]:
        return None
    dx, dy = me["x"] - foe["x"], me["y"] - foe["y"]
    d = float(np.hypot(dx, dy))
    if d > 1100 or d < 1:
        return None
    want = REACH - 40.0 if foe["attack_ready_at"] > game.tick * SUBTICKS else REACH + 80.0
    return lanesim.move(0, float(np.clip(foe["x"] + dx / d * want, -9000, 9000)), float(np.clip(foe["y"] + dy / d * want, -600, 600)))


def advance(game, player, foe_bot, commands=()):
    commands = list(commands)
    if player == "tether" and game.champions()["alive"][0]:
        order = tether(game)
        if order is not None:
            commands.append(order)
            return game.step(commands, 1, (None, foe_bot))
    return game.step(commands, 1, (LAST_HITTER, foe_bot))


def distance(game):
    c = game.champions()
    return float(np.hypot(c["x"][0] - c["x"][1], c["y"][0] - c["y"][1]))


def main() -> None:
    rng = np.random.default_rng(1)
    setups = [[lanesim.place_minion(int(rng.integers(0, 2)), MinionKind.CASTER, float(rng.uniform(-600, 600)), 0.0)
               for _ in range(int(rng.integers(1, 4)))] for _ in range(6)]
    for player in ("last_hitter", "tether"):
        responses = []
        index = np.zeros(4)
        for setup in setups:
            game = lanesim.Game(RULES)
            advance(game, player, LAST_HITTER, setup)
            last = -1000
            for t in range(6000):
                before = game.snapshot()
                was = game.champions()["action"][1] == WINDING_UP
                if advance(game, player, LAST_HITTER) != 1:
                    break
                c = game.champions()
                if c["alive"].all():
                    inside = distance(game) <= REACH
                    busy = c["attack_ready_at"][1] > game.tick * SUBTICKS
                    index += [inside and busy, busy, inside and not busy, not busy]
                began = not was and c["action"][1] == WINDING_UP and c["target_kind"][1] == ON_MINION and c["alive"][0]
                if began and REACH <= distance(game) <= FARTHEST and t - last > 90:
                    last = t
                    keep = game.snapshot()
                    ends = []
                    for attack in (True, False):
                        game.restore(before)
                        if attack:
                            advance(game, player, LAST_HITTER)
                        else:
                            advance(game, player, None, [lanesim.stop(1)])
                        for u in range(HORIZON):
                            # The attacker launches on the ninth tick after it began, then stands.
                            stand = [lanesim.stop(1)] if attack and u == 10 and game.champions()["alive"][1] else []
                            advance(game, player, None, stand)
                        ends.append(distance(game))
                    game.restore(keep)
                    responses.append(ends[1] - ends[0])
        responses = np.array(responses)
        print(f"{player}: {len(responses)} events, response mean {responses.mean():.1f} units, "
              f"standard error {responses.std(ddof=1) / np.sqrt(len(responses)):.1f}, median {np.median(responses):.1f}, "
              f"tether index of the same games {index[0] / index[1] - index[2] / index[3]:.3f}")


if __name__ == "__main__":
    main()
