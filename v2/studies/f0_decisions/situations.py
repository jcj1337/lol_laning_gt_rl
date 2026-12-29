"""The situations of the decision experiment, as recipes, and the states built from them (docs/v2/f0_decisions.md section 2).

    "$LANESIM_PY" v2/studies/f0_decisions/situations.py     # builds each one and says what it holds

Every state is reached from 0:00 with engine commands alone: the waves fight without
champions, minions are removed, the two champions hit each other far behind the lane until
they have the HP of the recipe, and then they are put in place. No byte is edited, so a
later mechanics version can rebuild the same situation and a branch can be saved as a
replay. In a recipe "ours" is the side that decides.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import lanesim

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "f0_pilots"))
from common import RULES, VALUES  # noqa: E402

PREPARE_TICKS = 780  # the duel before the situation: 13 attacks take less
DUEL_X = 8720.0  # behind the minions' spawn and outside the fountain, where no minion notices a champion
JITTER = 60.0  # units


@dataclass(frozen=True)
class Situation:
    name: str
    decision: str  # recall, wave, contest or trade
    says: str
    wave: int  # the clock runs from the moment this wave first loses HP
    after: int  # ticks from that moment to the decision
    hp: tuple[float, float]  # shares, ours and theirs
    taken: tuple[int, int] = (0, 0)  # minions removed from each side at that first moment, the last in the column first
    back: tuple[float, float] = (400.0, 400.0)  # how far each champion stands behind its own foremost minion


SITUATIONS = (
    Situation("recall_low_even", "recall", "30% HP against 70%, even waves at the midpoint", 5, 150, (0.30, 0.70)),
    Situation("recall_low_crash", "recall", "30% HP against 70%, our wave stands at their tower", 5, 330, (0.30, 0.70), taken=(0, 6)),
    Situation("recall_half_even", "recall", "55% HP on both sides, even waves at the midpoint", 7, 150, (0.55, 0.55)),
    Situation("wave_even", "wave", "80% HP on both sides, even waves at the midpoint", 5, 150, (0.80, 0.80)),
    Situation("wave_ahead", "wave", "80% HP on both sides, three minions more for us", 5, 150, (0.80, 0.80), taken=(0, 3)),
    Situation("wave_behind", "wave", "80% HP on both sides, their wave stands at our tower", 5, 330, (0.80, 0.80), taken=(6, 0)),
    Situation("contest_healthy", "contest", "80% HP on both sides, their champion stands at the front", 4, 240, (0.80, 0.80), back=(450.0, 80.0)),
    Situation("contest_hurt", "contest", "35% HP against 90%, their champion stands at the front", 4, 240, (0.35, 0.90), back=(450.0, 80.0)),
    Situation("trade_ahead", "trade", "80% HP against 40%, even waves", 7, 150, (0.80, 0.40), back=(300.0, 300.0)),
    Situation("trade_outnumbered", "trade", "60% HP on both sides, three minions fewer for us", 7, 150, (0.60, 0.60), taken=(3, 0), back=(300.0, 300.0)),
)


class Prepared:
    """A game up to the tick before the champions are placed. `log` holds (commands, ticks) from 0:00, for a replay."""

    def __init__(self, situation: Situation, mirrored: bool):
        self.situation, self.us, self.side = situation, int(mirrored), -1.0 if mirrored else 1.0
        contact = self._play(None)
        self.game, self.log = lanesim.Game(RULES), []
        self._play(contact)

    def _do(self, commands: list, ticks: int = 1) -> None:
        if self.game.step(commands, ticks) != ticks:
            raise RuntimeError(f"{self.situation.name}: the engine failed the game")
        self.log.append((commands, ticks))

    def _contact(self) -> int:
        """The tick at which the wave of the recipe first loses HP."""
        spawn = (VALUES["waves.first_spawn_ms"] + (self.situation.wave - 1) * VALUES["waves.interval_ms"]) * lanesim.TICKS_PER_SECOND // 1000
        game = lanesim.Game(RULES)
        game.step(ticks=spawn)
        older = int(game.minions()["serial"].max(initial=0))
        while True:
            game.step(ticks=1)
            minions = game.minions()
            own = minions[minions["serial"] > older]
            if (own["hp"] < own["max_hp"]).any():
                return game.tick

    def _play(self, contact: int | None) -> int | None:
        if contact is None:
            return self._contact()
        situation, us, them = self.situation, self.us, 1 - self.us
        decide = contact + situation.after - 1
        duel = decide - PREPARE_TICKS
        events = sorted({duel, contact})
        level = level_at(situation.wave)
        for at in events:
            self._run_to(at)
            if at == contact:
                minions = self.game.minions()
                gone = [lanesim.remove_minion(team, int(serial)) for team, count in ((us, situation.taken[0]), (them, situation.taken[1]))
                        for serial in np.sort(minions["serial"][minions["team"] == team])[::-1][:count]]
                self._do(gone)
            if at == duel:
                self._do([lanesim.set_champion_level(team, level) for team in (0, 1)])
                x = -self.side * DUEL_X
                self._do([lanesim.place_champion(us, x, -150.0 * self.side), lanesim.place_champion(them, x, 150.0 * self.side)])
                self._duel(contact, decide)
        self._run_to(decide)
        return None

    def _run_to(self, tick: int) -> None:
        if tick > self.game.tick:
            self._do([], tick - self.game.tick)

    def _duel(self, contact: int, decide: int) -> None:
        """Each champion hits the other until the recipe's share is as near as whole attacks allow, regeneration to the decision included."""
        us = self.us
        wanted = {us: self.situation.hp[0], 1 - us: self.situation.hp[1]}
        champions = self.game.champions()
        hp, top = {t: int(champions["hp"][t]) for t in (0, 1)}, champions["max_hp"][0]
        regen = (VALUES["champion.hp_regen"] + VALUES["champion.hp_regen_per_level"] * (int(champions["level"][0]) - 1)) / (5 * lanesim.TICKS_PER_SECOND)
        busy = {0, 1}
        commands = []
        for victim in (0, 1):
            if wanted[victim] >= 0.99:
                busy.discard(victim)
            else:
                commands.append(lanesim.attack_champion(1 - victim))
        damage = None
        while busy:
            if self.game.tick >= min(decide, contact if contact > self.game.tick else decide):
                raise RuntimeError(f"{self.situation.name}: the duel does not end before the next event")
            self._do(commands)
            commands = []
            champions = self.game.champions()
            for victim in tuple(busy):
                now = int(champions["hp"][victim])
                if now < hp[victim]:
                    damage = hp[victim] - now
                    at_decision = now + regen * (decide - self.game.tick)
                    if at_decision - damage / 2 <= wanted[victim] * top:
                        commands.append(lanesim.stop(1 - victim))
                        busy.discard(victim)
                hp[victim] = now
        if commands:
            self._do(commands)

    def place(self, jitter: np.ndarray) -> list:
        """The commands that put both champions in place, `jitter` being (2, 2) units: ours and theirs, x and y."""
        minions = self.game.minions()
        commands = []
        for index, (team, side) in enumerate(((self.us, self.side), (1 - self.us, -self.side))):
            own = minions["x"][minions["team"] == team] * side
            # Behind its tower when its next wave is still on the way.
            x = max(own.max(initial=-np.inf), -VALUES["lane.outer_tower_x"]) - self.situation.back[index] + jitter[index, 0]
            commands.append(lanesim.place_champion(team, side * float(x), side * float(jitter[index, 1] - 120.0)))
        return commands


def level_at(wave: int) -> int:
    """The level of a champion that got four fifths of the experience of the waves before this one, as in f0_selfplay/build_books.py."""
    xp, level, needed = 0.8 * (wave - 1) * 3 * (VALUES["melee.xp"] + VALUES["caster.xp"]), 1, VALUES["champion.xp_first_level"]
    while xp >= needed:
        xp, needed, level = xp - needed, needed + VALUES["champion.xp_level_step"], level + 1
    return level


def jitters(variants: int) -> np.ndarray:
    return np.random.default_rng(401).uniform(-JITTER, JITTER, size=(variants, 2, 2))


def states(situation: Situation, variants: int) -> list[bytes]:
    """`variants` states with the side that decides at seat 0, each followed by its mirror image with that side at seat 1."""
    prepared = [Prepared(situation, mirrored) for mirrored in (False, True)]
    before = [p.game.snapshot() for p in prepared]
    out = []
    for jitter in jitters(variants):
        for p, snapshot in zip(prepared, before):
            game = lanesim.Game(RULES)
            game.restore(snapshot)
            game.step(p.place(jitter), 1)
            out.append(game.snapshot())
    return out


def main() -> int:
    for situation in SITUATIONS:
        for snapshot, seat in zip(states(situation, 1), (0, 1)):
            game = lanesim.Game(RULES)
            game.restore(snapshot)
            champions, minions, side = game.champions(), game.minions(), 1.0 - 2.0 * seat
            own, foe = minions[minions["team"] == seat], minions[minions["team"] != seat]
            order = [seat, 1 - seat]
            print(f"{situation.name:<18} seat {seat}  {game.tick / 30:6.1f} s  level {champions['level'][seat]}  "
                  f"HP {', '.join(f'{champions["hp"][t] / champions["max_hp"][t]:.2f}' for t in order)}  x {', '.join(f'{champions["x"][t] * side:6.0f}' for t in order)}  "
                  f"minions {len(own)} to {len(foe)}  within 1500 {(np.abs(own['x'] - champions['x'][seat]) < 1500).sum()} to {(np.abs(foe['x'] - champions['x'][seat]) < 1500).sum()}  "
                  f"fronts {(own['x'] * side).max():5.0f}, {(foe['x'] * side).min():5.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
