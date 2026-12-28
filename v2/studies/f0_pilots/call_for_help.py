"""One attack on the enemy champion beside its wave (docs/v2/f0_pilots.md section 5).

    "$LANESIM_PY" v2/studies/f0_pilots/call_for_help.py

How many of the minions that the call for help reaches turn on the attacker, when the
attacker then stands and when it walks away? A minion is reached when the attacker is
inside its search range and the attacked champion is within 1,000 units of it.
"""

import numpy as np

import lanesim
from lanesim import MinionKind

from common import ON_CHAMPION, RULES, WINDING_UP

SEARCH_RANGE = {int(MinionKind.MELEE): 500.0, int(MinionKind.CASTER): 700.0, int(MinionKind.SIEGE): 500.0}


def one_attack(y: float, enemy_x: float, walk_away: bool) -> tuple[set, set]:
    """The serials of the enemy minions the call reached, and of those that then targeted a champion."""
    game = lanesim.Game(RULES)
    commands = []
    for team, side in ((0, -1), (1, 1)):
        for i in range(3):
            commands.append(lanesim.place_minion(team, MinionKind.MELEE, side * (100.0 + 40 * i), 0.0))
            commands.append(lanesim.place_minion(team, MinionKind.CASTER, side * (450.0 + 40 * i), 0.0))
    commands += [lanesim.place_champion(0, enemy_x - 660.0, y), lanesim.place_champion(1, enemy_x, y)]
    game.step(commands, 1)
    game.step([], 60)
    game.step([lanesim.attack_champion(0)], 1)
    for _ in range(60):
        if game.champions()["action"][0] == WINDING_UP:
            break
        game.step([], 1)
    c = game.champions()
    foes = game.minions()
    foes = foes[foes["team"] == 1]
    reached = {int(m["serial"]) for m in foes
               if np.hypot(m["x"] - c["x"][0], m["y"] - c["y"][0]) <= SEARCH_RANGE[int(m["kind"])]
               and np.hypot(m["x"] - c["x"][1], m["y"] - c["y"][1]) <= 1000}
    turned = set()
    for t in range(75):
        order = [lanesim.move(0, -5000.0, y)] if walk_away and t == 10 and game.champions()["alive"][0] else []
        game.step(order, 1)
        turned |= {int(m["serial"]) for m in game.minions() if m["team"] == 1 and m["target_kind"] == ON_CHAMPION}
    return reached, turned


def main() -> None:
    for walk_away in (False, True):
        tally = {}
        for y in (0.0, 150.0, 300.0, 450.0):
            for enemy_x in (300.0, 450.0, 600.0):
                reached, turned = one_attack(y, enemy_x, walk_away)
                row = tally.setdefault(len(reached), [0, 0, 0, 0])
                row[0] += 1
                row[1] += len(reached & turned)
                row[2] += len(turned - reached)
                row[3] += bool(turned)
        print("the attacker walks away after 10 ticks:" if walk_away else "the attacker stands:")
        for reached_count, (attacks, turned, others, drew) in sorted(tally.items()):
            print(f"  {attacks} attacks that reached {reached_count} minions each: {turned} of {attacks * reached_count} reached minions turned, "
                  f"{others} others turned, {drew} attacks drew at least one")


if __name__ == "__main__":
    main()
