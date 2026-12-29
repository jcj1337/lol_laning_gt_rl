"""O-53, measurement 1: one enemy minion and one champion, no wave and no tower.

The tower range is set to 1 so that no tower shoots, as in the audit's probe P2, and the scene stays out of the
minion's reach of any tower. Everything else is the base ruleset. The champion is team 0 and the minion team 1.
The champion stands, walks away along the lane, steps out and back on a fixed rhythm, or steps away only while the
minion winds up on it.
"""
from __future__ import annotations

import lanesim

from o53_common import CHAMPION, KINDS, WINDING_UP, Tally, hit_on_champion, quiet_rules

TICKS = lanesim.TICKS_PER_SECOND
RULES = quiet_rules({"tower.attack_range": 1})
VALUES = RULES.values
X0 = 7000.0
FAR = -9000.0


def reach(kind: str) -> float:
    return VALUES[f"{kind}.attack_range"] + VALUES[f"{kind}.radius"] + VALUES["champion.radius"]


def run(kind: str, start_distance: float, seconds: int, plan) -> dict:
    """`plan(tick, game)` gives the champion's x offset from its start to walk to, or None to give no order."""
    game = lanesim.Game(RULES)
    start_x = X0 - start_distance
    game.step([lanesim.place_minion(1, KINDS[kind], X0, 0.0), lanesim.place_champion(0, start_x, 0.0)])
    tally = Tally(1)
    drops = 0
    last = None
    for tick in range(seconds * TICKS):
        goal = plan(tick, game)
        commands = []
        if goal != last and goal is not None:
            commands.append(lanesim.move(0, start_x + goal, 0.0))
        last = goal
        hp = int(game.champions()[0]["hp"])
        tally.before(game)
        assert game.step(commands) == 1, game.failure
        tally.after(game)
        drops += max(hp - int(game.champions()[0]["hp"]), 0)
    champion = game.champions()[0]
    minion = game.minions()[0]
    # The minion is taken away, and the shots it has in the air land.
    tail = [[lanesim.remove_minion(1, int(minion["serial"]))]] + [[]] * (2 * TICKS)
    for commands in tail:
        hp = int(game.champions()[0]["hp"])
        game.step(commands)
        drops += max(hp - int(game.champions()[0]["hp"]), 0)
    hits = tally.completed[(kind, "champion")]
    return {"hits": hits, "damage": hits * hit_on_champion(VALUES, kind) / 100, "hp_drops": drops / 100,
            "cancelled": tally.cancelled[kind], "targeting_s": round(tally.targeting_ticks[kind] / TICKS, 1),
            "minion_moved": round(float(X0 - minion["x"]), 1), "gap": round(float(minion["x"] - champion["x"]), 1)}


def stand(_tick: int, _game):
    return None


def walk_away(_tick: int, _game):
    return FAR


def stutter(half_period: int):
    step = VALUES["champion.move_speed"] / TICKS * half_period
    return lambda tick, _game: -step if (tick // half_period) % 2 == 0 else 0.0


def dodge(_tick: int, game):
    """Walks away while the minion winds up on the champion, and back to the start otherwise."""
    minion = game.minions()[0]
    return FAR if int(minion["action"]) == WINDING_UP and int(minion["target_kind"]) == CHAMPION else 0.0


def main() -> None:
    print("ruleset: base, with tower.attack_range = 1 and no waves. champion level 1, walks at",
          VALUES["champion.move_speed"], "units/s; minions at", VALUES["minion.move_speed"])
    print("hp_drops is the sum of the champion's falls in HP, a check on hits x damage (regeneration hides a little)")
    print("\nper kind: reach on a champion (centres), search range, windup ms, period ms, damage per hit on the champion")
    for kind in KINDS:
        print(f"  {kind:6s} reach {reach(kind):5.0f}  search {VALUES[f'{kind}.acquisition_range']:4d}  "
              f"windup {VALUES[f'{kind}.attack_windup_ms']:4d}  period {VALUES[f'{kind}.attack_period_ms']:5d}  "
              f"hit {hit_on_champion(VALUES, kind) / 100:.2f}")

    print("\n(a) stands still for 10 s, 5 units inside the minion's reach")
    for kind in KINDS:
        print(f"  {kind:6s}", run(kind, reach(kind) - 5, 10, stand))

    print("\n(b) walks away at once for 20 s, toward its own side, from several starting distances")
    for kind in KINDS:
        for d in sorted({100.0, 250.0, 400.0, reach(kind) - 150, reach(kind) - 50, reach(kind) - 5}):
            if d < reach(kind):
                print(f"  {kind:6s} start {d:5.0f}", run(kind, d, 20, walk_away))

    print("\n(c) steps out and back on a fixed rhythm for 20 s, from 5 units inside the reach; half period in ticks, depth in units")
    for kind in KINDS:
        for half in (2, 6, 15, 25):
            depth = VALUES["champion.move_speed"] / TICKS * half
            print(f"  {kind:6s} half {half:2d} depth {depth:5.0f}", run(kind, reach(kind) - 5, 20, stutter(half)))

    print("\n(d) for 20 s, walks away only while the minion winds up on it, and back to its start otherwise")
    for kind in KINDS:
        for inside in (5.0, 100.0):
            print(f"  {kind:6s} start {reach(kind) - inside:5.0f}", run(kind, reach(kind) - inside, 20, dodge))


if __name__ == "__main__":
    main()
