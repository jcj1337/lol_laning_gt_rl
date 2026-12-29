"""O-53, measurement 2: champion 0 attacks champion 1 beside two waves that are fighting.

The base ruleset with no spawned waves. Both waves are placed as mirror images and fight for 2 s before champion 0
acts. Champion 1 never acts. No tower reaches anything in the scene. Each policy of champion 0 is run for 20 s and
read at 10 s and at 20 s.

Policies of champion 0:
  none            stands where it was placed and gives no order (the baseline for the wave fight)
  stand, 1 attack one attack on champion 1, then stands
  stand, trade    keeps attacking champion 1 and never moves
  walk, cancel    starts an attack, cancels it by walking away on the next tick, keeps walking (the audit's probe P10)
  walk, 1 attack  one attack, walks away as its missile leaves, stays away
  in and out N    one attack, walks away for N ticks as its missile leaves, comes back and attacks again, and so on
  in and out, free one attack, walks away until no minion has it as a target, comes back and attacks again, and so on
"""
from __future__ import annotations

import lanesim

from o53_common import CHAMPION, KIND_NAME, KINDS, WINDING_UP, Tally, hit_on_champion, quiet_rules

TICKS = lanesim.TICKS_PER_SECOND
RULES = quiet_rules()
VALUES = RULES.values
SETTLE = 2 * TICKS
RETREAT_X = -900.0
CHAMPION_0_X = -175.0
CHAMPION_1_X = 500.0
ROWS = (-80.0, 0.0, 80.0)


def scene(siege: bool, y: float) -> list:
    commands = [lanesim.place_champion(0, CHAMPION_0_X, y), lanesim.place_champion(1, CHAMPION_1_X, y)]
    for team, side in ((0, -1.0), (1, 1.0)):
        commands += [lanesim.place_minion(team, KINDS["melee"], side * 100.0, y) for y in ROWS]
        if siege:
            commands.append(lanesim.place_minion(team, KINDS["siege"], side * 300.0, 0.0))
        commands += [lanesim.place_minion(team, KINDS["caster"], side * 450.0, y) for y in ROWS]
    return commands


class Policy:
    """`away` is None (never walks away), a number of ticks, or "free" (until no minion targets the champion)."""

    def __init__(self, y: float, attacks: bool, cancel: bool = False, stop_after: bool = False, away=None, repeat: bool = False):
        self.retreat = (RETREAT_X, y)
        self.attacks, self.cancel, self.stop_after, self.away, self.repeat = attacks, cancel, stop_after, away, repeat
        self.state = "start"
        self.was_winding = False
        self.left_at = 0

    def commands(self, game: lanesim.Game) -> list:
        me = game.champions()[0]
        if int(me["alive"]) == 0:
            self.state = "done"
        winding = int(me["action"]) == WINDING_UP
        launched = self.was_winding and not winding
        self.was_winding = winding
        if self.state == "start":
            self.state = "attacking" if self.attacks else "done"
            return [lanesim.attack_champion(0)] if self.attacks else []
        if self.state == "attacking" and ((self.cancel and winding) or (not self.cancel and launched)):
            if self.away is not None or self.cancel:
                self.state, self.left_at = "away", game.tick
                return [lanesim.move(0, *self.retreat)]
            if self.stop_after:
                self.state = "done"
                return [lanesim.stop(0)]
        if self.state == "away" and self.repeat:
            minions = game.minions()
            chased = bool(((minions["team"] == 1) & (minions["target_kind"] == CHAMPION)).any())
            back = (not chased) if self.away == "free" else game.tick - self.left_at >= self.away
            if back:
                self.state = "attacking"
                return [lanesim.attack_champion(0)]
        return []


POLICIES = {
    "none": lambda y: Policy(y, False),
    "stand, 1 attack": lambda y: Policy(y, True, stop_after=True),
    "stand, trade": lambda y: Policy(y, True),
    "walk, cancel": lambda y: Policy(y, True, cancel=True),
    "walk, 1 attack": lambda y: Policy(y, True, away=0),
    "in and out 10": lambda y: Policy(y, True, away=10, repeat=True),
    "in and out 20": lambda y: Policy(y, True, away=20, repeat=True),
    "in and out 30": lambda y: Policy(y, True, away=30, repeat=True),
    "in and out, free": lambda y: Policy(y, True, away="free", repeat=True),
}


def snapshot(game, tally, dealt, runs, longest) -> dict:
    minions = game.minions()
    me = game.champions()[0]
    longest_now = max([longest] + list(runs.values()))
    out = {"dealt": round(dealt / 100, 1), "hp0": int(me["hp"]) // 100 if int(me["alive"]) else 0,
           "taken": {k: round(tally.completed[(k, "champion")] * hit_on_champion(VALUES, k) / 100, 1) for k in KINDS},
           "cancelled": dict(tally.cancelled),
           "chase_s": {k: round(tally.targeting_ticks[k] / TICKS, 1) for k in KINDS},
           "longest_chase_s": round(longest_now / TICKS, 1),
           "t1_attacks_on_minions": sum(tally.completed[(k, "minion")] for k in KINDS)}
    for team in (0, 1):
        mine = minions[minions["team"] == team]
        out[f"wave{team}"] = f"{len(mine)} alive, {int(mine['hp'].sum()) // 100} hp"
    out["taken_total"] = round(sum(out["taken"].values()), 1)
    return out


def run(name: str, siege: bool, y: float) -> dict:
    game = lanesim.Game(RULES)
    game.step(scene(siege, y))
    game.step(ticks=SETTLE)
    policy = POLICIES[name](y)
    tally = Tally(1)
    runs: dict[int, int] = {}
    longest = 0
    dealt = 0
    result = {}
    called = None
    for tick in range(20 * TICKS):
        commands = policy.commands(game)
        hp1 = int(game.champions()[1]["hp"])
        tally.before(game)
        assert game.step(commands) == 1, game.failure
        tally.after(game)
        dealt += max(hp1 - int(game.champions()[1]["hp"]), 0)
        minions = game.minions()
        chasing = {int(m["serial"]): KIND_NAME[int(m["kind"])] for m in minions[(minions["team"] == 1) & (minions["target_kind"] == CHAMPION)]}
        if called is None and chasing:
            called = sorted(chasing.values())
        for serial in list(runs):
            if serial not in chasing:
                longest = max(longest, runs.pop(serial))
        for serial in chasing:
            runs[serial] = runs.get(serial, 0) + 1
        if tick + 1 in (10 * TICKS, 20 * TICKS):
            result[(tick + 1) // TICKS] = snapshot(game, tally, dealt, runs, longest)
    result["first_called"] = called
    return result


def main() -> None:
    print("damage per hit on a level-1 champion:", {k: hit_on_champion(VALUES, k) / 100 for k in KINDS},
          "| champion 0's own hit on champion 1: 43.2")
    print("dealt = HP champion 1 lost. taken = hits and launches by team 1's minions on champion 0, times the hit.")
    print("chase_s = minion-seconds with champion 0 as the target. t1_attacks_on_minions = attacks team 1's minions")
    print("finished against team 0's minions.")
    for siege, y in ((False, 200.0), (True, 200.0), (False, 450.0)):
        print(f"\n=== waves of 3 melee{', 1 siege' if siege else ''} and 3 casters a side, champions at y = {y:.0f} ===")
        for name in POLICIES:
            r = run(name, siege, y)
            print(f"\n{name}   (minions that first took champion 0: {r['first_called']})")
            for second in (10, 20):
                s = r[second]
                print(f"  at {second:2d} s: dealt {s['dealt']:6.1f}  taken {s['taken_total']:6.1f} {s['taken']}  hp0 {s['hp0']}")
                print(f"           cancelled windups {s['cancelled']}  chase_s {s['chase_s']}  longest {s['longest_chase_s']}")
                print(f"           t1_attacks_on_minions {s['t1_attacks_on_minions']}  team 0 wave: {s['wave0']}  team 1 wave: {s['wave1']}")


if __name__ == "__main__":
    main()
