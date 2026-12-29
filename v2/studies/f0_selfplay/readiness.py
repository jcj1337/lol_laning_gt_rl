"""Which open rules of the S3 engine can an agent use, at an agent's timing? (docs/v2/f0_selfplay.md section 1)

    "$LANESIM_PY" v2/studies/f0_selfplay/readiness.py

The closeout measured its exploits with scripts that act on every tick from the present
state. An agent orders every 4 ticks from a view 5 ticks old, and sees only its own order
and timers without delay. This script repeats the exploits under both timings, over the
four phases of the decision interval.

1. O-53: step out of reach only when a minion is seen to wind up on the champion.
2. O-56: attack a champion that stands near its tower and step out of the tower's reach
   while the missile flies. Then the same with one duration changed at a time, to find
   which one allows it: the champion's missile, the tower's windup or the tower's timer.
3. What a kill is worth beside a wave, and what a death costs, from the ruleset.

artifacts/v2/f0/c_selfplay/readiness_candidate_rules.txt holds an earlier run that also
measured two rules the owner declined, a tower memory and a minion that finishes its attack.
"""

import math
import re
import sys
from pathlib import Path

import lanesim

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "f0_pilots"))
from common import KIND_NAMES, RULESET_PATH, SUBTICKS, VALUES, WINDING_UP  # noqa: E402

DELAY, INTERVAL = 5, 4
CHAMPION, ATTACKING = int(lanesim.RefKind.CHAMPION), int(lanesim.Order.ATTACK)
TOWER_REACH = VALUES["tower.attack_range"] + VALUES["champion.radius"]


def with_values(**changes: int) -> lanesim.Ruleset:
    text = RULESET_PATH.read_text(encoding="utf-8")
    for key, value in changes.items():
        text, count = re.subn(rf"(\[{re.escape(key.replace('__', '.'))}\]\nvalue = )-?\d+", rf"\g<1>{value}", text)
        assert count == 1, key
    return lanesim.Ruleset.parse(text)


class Played:
    """A game in which seat 0 decides at an agent's timing, or on every tick when `agent` is false."""

    def __init__(self, rules: lanesim.Ruleset, setup: list, phase: int, agent: bool):
        self.game, self.old = lanesim.Game(rules), lanesim.Game(rules)
        self.phase, self.agent = phase, agent
        self.tick(setup)
        self.history = [self.game.snapshot()] * (DELAY + 1)

    def tick(self, commands: list) -> None:
        if self.game.step(commands, 1) != 1:
            raise RuntimeError(f"the game failed: {self.game.failure!r}")

    def run(self, policy, seconds: float) -> None:
        for tick in range(int(seconds * lanesim.TICKS_PER_SECOND)):
            commands = []
            me = self.game.champions()[0]
            if me["alive"] and (not self.agent or tick % INTERVAL == self.phase):
                self.old.restore(self.history[0] if self.agent else self.history[-1])
                order = policy(me, self.old)
                commands = [order] if order is not None else []
            self.tick(commands)
            self.history = [*self.history[1:], self.game.snapshot()]
            yield self.game


def dodge_minion(kind: lanesim.MinionKind, inside: float, agent: bool, phase: int) -> tuple[int, float]:
    """20 s beside one minion: its attacks that began, and the HP the champion lost."""
    rules = with_values(waves__first_spawn_ms=3_600_000, tower__attack_range=1)
    home = -reach_on_champion(kind) + inside
    play = Played(rules, [lanesim.place_minion(1, kind, 0.0, 0.0), lanesim.place_champion(0, home, 0.0)], phase, agent)

    def policy(me, seen):
        enemies = seen.minions()
        threatened = len(enemies) and enemies["action"][0] == WINDING_UP and enemies["target_kind"][0] == CHAMPION
        spot = float(enemies["x"][0]) if len(enemies) else 0.0
        return lanesim.move(0, float(me["x"]) - 400.0, 0.0) if threatened else lanesim.move(0, spot + home, 0.0)

    windups, lost, winding = 0, 0, False
    hp = int(play.game.champions()[0]["hp"])
    for game in play.run(policy, 20):
        now = int(game.champions()[0]["hp"])
        lost, hp = lost + max(hp - now, 0), now
        minions = game.minions()
        winds = bool(len(minions)) and minions["action"][0] == WINDING_UP
        windups, winding = windups + (winds and not winding), winds
    return windups, lost / 100


def reach_on_champion(kind: lanesim.MinionKind) -> float:
    name = KIND_NAMES[kind]
    return float(VALUES[name + ".attack_range"] + VALUES[name + ".radius"] + VALUES["champion.radius"])


def dodge_tower(depth: float, stays_out: float | None, agent: bool, phase: int, **changes: int) -> tuple[float, float, float]:
    """25 s against a victim near its tower: HP the victim lost, HP the attacker lost, deepest point inside the reach.

    `stays_out` is None for an attacker that never leaves, or how many seconds it waits outside after each attack.
    """
    rules = with_values(siege__tower_shot_share=0, **changes)  # the minions never run out
    game = lanesim.Game(rules)
    towers = game.towers()
    tower = towers[(towers["team"] == 1) & (towers["slot"] == 0)][0]
    tx, ty = float(tower["x"]), float(tower["y"])
    range_on_champion = VALUES["champion.attack_range"] + 2 * VALUES["champion.radius"]
    victim_x = tx - TOWER_REACH + depth + range_on_champion
    setup = [lanesim.place_champion(1, victim_x, ty), lanesim.place_champion(0, tx - TOWER_REACH - 60.0, ty)]
    setup += [lanesim.place_minion(0, lanesim.MinionKind.SIEGE, tx - 400.0 - 20.0 * i, ty + 60.0 * (i - 3)) for i in range(7)]
    play = Played(rules, setup, phase, agent)
    outside = tx - TOWER_REACH - 40.0

    back_at = [0]

    def policy(me, seen):
        # The champion knows its own timer without delay. After a launch the timer runs and the windup is over.
        fired = me["action"] != WINDING_UP and int(me["attack_ready_at"]) > (play.game.tick + 12) * SUBTICKS
        if stays_out is None:
            return lanesim.attack_champion(0)
        if fired and play.game.tick >= back_at[0] and int(me["order"]) == ATTACKING:
            back_at[0] = play.game.tick + int(stays_out * lanesim.TICKS_PER_SECOND)
        return lanesim.move(0, outside, ty) if fired or play.game.tick < back_at[0] else lanesim.attack_champion(0)

    lost, hp, deepest = [0, 0], [int(play.game.champions()[team]["hp"]) for team in (0, 1)], -1000.0
    for now in play.run(policy, 25):
        champions = now.champions()
        for team in (0, 1):
            after = int(champions[team]["hp"])
            lost[team] += max(hp[team] - after, 0)
            hp[team] = after
        if champions[0]["alive"]:
            deepest = max(deepest, TOWER_REACH - math.hypot(float(champions[0]["x"]) - tx, float(champions[0]["y"]) - ty))
        if not champions["alive"].all():
            break
    return lost[1] / 100, lost[0] / 100, deepest


def worth() -> None:
    v = VALUES
    wave = {name: v[f"waves.{name}_count"] for name in ("melee", "caster") if f"waves.{name}_count" in v} or {"melee": 3, "caster": 3}
    gold = sum(count * v[f"{name}.gold"] for name, count in wave.items()) / 100
    xp = sum(count * v[f"{name}.xp"] for name, count in wave.items()) / 100
    print(f"\n3. A first wave without a siege minion pays {gold:.0f} gold and {xp:.0f} experience to a champion that gets all of it.")
    for level in (1, 2, 3, 6, 9):
        kill = v["champion.kill_gold"] + max(level - v["champion.kill_gold_flat_levels"], 0) * v["champion.kill_gold_per_level"]
        print(f"   a level {level} victim pays {kill / 100:.0f} gold ({kill / 100 / gold:.1f} waves) and {v[f'champion.kill_xp_level_{level}'] / 100:.0f} "
              f"experience ({v[f'champion.kill_xp_level_{level}'] / 100 / xp:.1f} waves), and is away for {v[f'champion.respawn_level_{level}_ms'] / 1000:.0f} s")


def spread(values: list[float]) -> str:
    return f"{min(values):.0f}" if max(values) - min(values) < 1 else f"{min(values):.0f} to {max(values):.0f}"


def main() -> int:
    phases = range(INTERVAL)
    print("1. O-53. 20 s beside one minion, stepping away only when it is seen to wind up. HP lost over the four phases.")
    print(f"   {'minion':<8}{'inside':>7}{'agent timing':>14}{'every tick':>12}")
    for kind in KIND_NAMES:
        for inside in (5.0, 50.0, 100.0):
            timed = spread([dodge_minion(kind, inside, True, phase)[1] for phase in phases])
            print(f"   {KIND_NAMES[kind]:<8}{inside:>7.0f}{timed:>14}{dodge_minion(kind, inside, False, 0)[1]:>12.0f}")

    flight = (VALUES["champion.attack_range"] + 2 * VALUES["champion.radius"]) / VALUES["champion.missile_speed"]
    print("\n2. O-56. Attack a champion near its tower for 25 s, or until one dies. The tower always has a minion to shoot.")
    print("   Depth is how far inside the tower's reach the attacker has to stand. HP lost by victim / attacker, agent timing, four phases.")
    print(f"   The missile flies {flight * 1000:.0f} ms from full range, in which the attacker walks {flight * VALUES['champion.move_speed']:.0f} units.")
    print(f"   The tower turns on the tick after the damage, winds up {VALUES['tower.attack_windup_ms']} ms and fires at most every {VALUES['tower.attack_period_ms']} ms.")
    variants = {
        "as it is, stays": (None, {}),
        "as it is, steps out": (0.0, {}),
        "champion missile x 20": (0.0, {"champion__missile_speed": 36_000}),
        "tower windup 1 ms": (0.0, {"tower__attack_windup_ms": 1}),
        "tower period 300 ms": (0.0, {"tower__attack_period_ms": 300}),
        "both tower times": (0.0, {"tower__attack_windup_ms": 1, "tower__attack_period_ms": 300}),
    }
    depths = (5.0, 60.0, 100.0, 150.0, 200.0, 300.0)
    print(f"   {'steps out, with':<24}" + "".join(f"{'depth ' + format(depth, '.0f'):>24}" for depth in depths))
    for name, (stays_out, changes) in variants.items():
        cells = []
        for depth in depths:
            played = [dodge_tower(depth, stays_out, True, phase, **changes) for phase in phases]
            cells.append(f"{spread([p[0] for p in played])} / {spread([p[1] for p in played])}")
        print(f"   {name:<24}" + "".join(f"{cell:>24}" for cell in cells))
    worth()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
