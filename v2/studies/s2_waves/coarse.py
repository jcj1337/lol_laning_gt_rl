"""The coarse wave model of stage S2: a one-dimensional, unit-level model of the lane.

It exists to make numeric predictions before the engine runs a scenario
(docs/v2/wave_model.md). It reads the same ruleset file and the same scenario scripts as
the engine, and it shares no code with it. What it leaves out on purpose: the y axis,
collision and separation, attack windups, missile flight, the acquisition range, the
target priority list (a unit attacks the nearest enemy), the retarget interval and the
last-hit grace. A difference between this model and the engine is therefore a statement
about what those mechanics do.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

RULESET = Path(__file__).resolve().parents[2] / "data" / "ruleset.toml"
TICKS = 30
KINDS = ("melee", "caster", "siege")


def load_rules(overrides: dict[str, int] | None = None) -> dict[str, int]:
    tables = tomllib.loads(RULESET.read_text(encoding="utf-8"))
    rules = {f"{group}.{name}": entry["value"] for group, values in tables.items() for name, entry in values.items()}
    for key, value in (overrides or {}).items():
        if key not in rules:
            raise KeyError(key)
        rules[key] = value
    return rules


@dataclass
class Unit:
    team: int
    serial: int
    kind: str
    x: float
    hp: float
    max_hp: float
    ad: float
    ready: float = 0.0  # seconds: when it may attack next


def upgrades_at(r: dict[str, int], ms: float) -> int:
    if ms < r["minion.upgrade_first_ms"]:
        return 0
    return 1 + int((ms - r["minion.upgrade_first_ms"]) // r["minion.upgrade_interval_ms"])


def stats(r: dict[str, int], kind: str, n: int) -> tuple[float, float]:
    early = min(n, r["minion.early_upgrades"])
    hp = min(r[f"{kind}.hp"] + n * r[f"{kind}.hp_per_upgrade"], r[f"{kind}.hp_max"])
    ad = min(r[f"{kind}.ad"] + early * r[f"{kind}.ad_per_upgrade"] + (n - early) * r[f"{kind}.ad_per_late_upgrade"], r[f"{kind}.ad_max"])
    return hp / 100, ad / 100


class Lane:
    def __init__(self, overrides: dict[str, int] | None = None):
        self.r = r = load_rules(overrides)
        self.tick = 0
        self.units: list[Unit] = []
        self.next_serial = [1, 1]
        self.spawn_x = r["lane.minion_spawn_x"]
        # A tower's reach along the lane: it stands beside the minion path.
        reach = r["tower.attack_range"] + 48
        self.tower_x = r["lane.outer_tower_x"]
        self.tower_reach = (reach**2 - r["lane.outer_tower_y"] ** 2) ** 0.5
        self.inner_x = r["lane.inner_tower_x"]
        self.inner_reach = (reach**2 - r["lane.inner_tower_y"] ** 2) ** 0.5
        self.tower_hp = [r["tower.outer_hp"] / 100, r["tower.outer_hp"] / 100]
        # Per team: the outer tower, then the inner one, which cannot be damaged.
        self.tower_ready = [[0.0, 0.0], [0.0, 0.0]]
        self.tower_target: list[list[Unit | None]] = [[None, None], [None, None]]
        self.next_wave_ms = float(r["waves.first_spawn_ms"])
        self.waves = 0
        self.since_siege = 0
        self.pending: list[tuple[float, str, int]] = []  # (due ms, kind, upgrades)

    def place(self, team: int, kind: str, x: float) -> None:
        hp, ad = stats(self.r, kind, upgrades_at(self.r, self.tick * 1000 / TICKS))
        self._add(team, kind, x, hp, ad)

    def _add(self, team: int, kind: str, x: float, hp: float, ad: float) -> None:
        self.units.append(Unit(team, self.next_serial[team], kind, x, hp, hp, ad))
        self.next_serial[team] += 1

    def find(self, team: int, serial: int) -> Unit | None:
        return next((u for u in self.units if u.team == team and u.serial == serial), None)

    def _spawn(self, now_ms: float) -> None:
        r = self.r
        if not self.pending and self.next_wave_ms <= now_ms:
            t = self.next_wave_ms
            self.waves += 1
            self.since_siege += 1
            late = t >= r["waves.late_siege_from_ms"]
            siege = self.since_siege >= (r["waves.late_siege_every"] if late else r["waves.siege_every"])
            if siege:
                self.since_siege = 0
            melee = r["waves.late_siege_melee_count"] if late and siege else r["waves.melee_count"]
            kinds = ["melee"] * melee + (["siege"] if siege else []) + ["caster"] * r["waves.caster_count"]
            n = upgrades_at(r, t)
            self.pending = [(t + i * r["waves.spacing_ms"], kind, n) for i, kind in enumerate(kinds)]
            self.next_wave_ms = t + (r["waves.late_interval_ms"] if t >= r["waves.late_interval_from_ms"] else r["waves.interval_ms"])
        while self.pending and self.pending[0][0] <= now_ms:
            _, kind, n = self.pending.pop(0)
            hp, ad = stats(r, kind, n)
            self._add(0, kind, -self.spawn_x, hp, ad)
            self._add(1, kind, self.spawn_x, hp, ad)

    def speed(self, now_ms: float) -> float:
        r = self.r
        steps = 0
        if now_ms >= r["minion.move_speed_first_step_ms"]:
            steps = min(r["minion.move_speed_max_steps"], 1 + int((now_ms - r["minion.move_speed_first_step_ms"]) // r["minion.move_speed_step_interval_ms"]))
        return r["minion.move_speed"] + steps * r["minion.move_speed_step"]

    def step(self) -> None:
        r = self.r
        now_ms = self.tick * 1000 / TICKS
        now = now_ms / 1000
        self._spawn(now_ms)
        step = self.speed(now_ms) / TICKS
        damage: dict[int, float] = {}
        alive = list(self.units)
        # Every unit decides from the positions at the start of the tick, so neither team moves first.
        at = {id(u): u.x for u in alive}
        tower_damage = [0.0, 0.0]
        for u in alive:
            sign = 1 if u.team == 0 else -1
            here = at[id(u)]
            enemies = [e for e in alive if e.team != u.team]
            target = min(enemies, key=lambda e: (abs(at[id(e)] - here), e.serial), default=None)
            reach = r[f"{u.kind}.attack_range"] + r[f"{u.kind}.radius"]
            if target is not None and abs(at[id(target)] - here) <= reach + r[f"{target.kind}.radius"]:
                if u.ready <= now:
                    u.ready = now + r[f"{u.kind}.attack_period_ms"] / 1000
                    hit = u.ad + target.hp * r[f"{u.kind}.minion_bonus_share"] / 10000
                    damage[id(target)] = damage.get(id(target), 0.0) + hit
                continue
            # The enemy tower stops a minion that has no minion to fight. The tower stands
            # beside the path, so a minion stops this far short of the tower's x. The 250
            # stands for the sideways walk the model does not have.
            outer_stands = self.tower_hp[1 - u.team] > 0
            tower = sign * (self.tower_x if outer_stands else self.inner_x)
            if abs(tower - here) <= reach + r["tower.radius"] + 250:
                if outer_stands and u.ready <= now:
                    u.ready = now + r[f"{u.kind}.attack_period_ms"] / 1000
                    armor = r["tower.armor"] / 1000
                    tower_damage[1 - u.team] += u.ad * 100 / (100 + armor) * r[f"{u.kind}.tower_damage_share"] / 10000
                continue
            u.x = max(-self.spawn_x, min(self.spawn_x, here + sign * step))
        for team in (0, 1):
            for slot, (tx, treach) in enumerate(((self.tower_x, self.tower_reach), (self.inner_x, self.inner_reach))):
                if slot == 0 and self.tower_hp[team] <= 0:
                    continue
                tower = (-1 if team == 0 else 1) * tx
                in_reach = [e for e in alive if e.team != team and abs(at[id(e)] - tower) <= treach]
                if self.tower_target[team][slot] not in in_reach:
                    tier = {"siege": 0, "melee": 1, "caster": 2}
                    self.tower_target[team][slot] = min(in_reach, key=lambda e: (tier[e.kind], abs(at[id(e)] - tower), e.serial), default=None)
                    self.tower_ready[team][slot] = max(self.tower_ready[team][slot], now)
                target = self.tower_target[team][slot]
                if target is not None and self.tower_ready[team][slot] <= now:
                    self.tower_ready[team][slot] = now + r["tower.attack_period_ms"] / 1000
                    damage[id(target)] = damage.get(id(target), 0.0) + target.max_hp * r[f"{target.kind}.tower_shot_share"] / 10000
        for team in (0, 1):
            self.tower_hp[team] -= tower_damage[team]
        for u in alive:
            u.hp -= damage.get(id(u), 0.0)
        self.units = [u for u in alive if u.hp > 0]
        self.tick += 1

    def front(self, team: int) -> float:
        xs = [u.x for u in self.units if u.team == team]
        if not xs:
            return -self.spawn_x if team == 0 else self.spawn_x
        return max(xs) if team == 0 else min(xs)

    def count(self, team: int) -> int:
        return sum(1 for u in self.units if u.team == team)
