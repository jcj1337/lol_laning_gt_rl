"""Three checks behind the pilot plan (docs/v2/f0_pilots.md sections 8.4, 10.2 and 10.4).

    "$LANESIM_PY" v2/studies/f0_pilots/pilot_floors.py

1. P1a: one lone damaged enemy minion and one Attack order given 9 ticks after the start.
   How long until the minion dies, by kind, HP, distance and side, and is the champion paid?
2. The uniform-random policy over whole ten-minute games against a champion that stands
   still, at a decision every 4, 2 and 1 ticks.
3. How often a uniform-random policy lets a windup end in a launch, beside a healthy minion.
"""

import math

import numpy as np

import lanesim
from lanesim import BotKind, MinionKind
from lanesim.rl.random_policy import random_actions

from common import FIELD, RULES, WINDING_UP


def lone_minion_kills() -> None:
    print("1. ticks until one Attack order kills (distance@angle: ticks; 0 degrees is toward the enemy, 180 toward our base; '!' = no gold paid)")
    for kind in (MinionKind.MELEE, MinionKind.CASTER, MinionKind.SIEGE):
        for hp in (50, 100):
            line = []
            for dist in (400, 640, 720, 850):
                for angle in (0, 90, 180):
                    game = lanesim.Game(RULES)
                    x, y = dist * math.cos(math.radians(angle)), dist * math.sin(math.radians(angle))
                    if abs(y) > 600:
                        y = math.copysign(600, y)
                        x = math.sqrt(max(dist * dist - 360000, 0))
                    game.step([lanesim.place_champion(0, 0.0, 0.0), lanesim.place_minion(1, kind, x, y)], 1)
                    minion = game.minions()[0]
                    game.step([lanesim.damage_minion(1, int(minion["serial"]), int(minion["hp"]) - hp * 100)], 9)
                    game.step([lanesim.attack_minion(0, int(minion["serial"]))], 1)
                    ticks = 10
                    while len(game.minions()) and ticks < 600:
                        game.step([], 1)
                        ticks += 1
                    paid = "" if game.champions()["creep_score"][0] else "!"
                    line.append(f"{dist}@{angle}: {ticks if ticks < 600 else 'never'}{paid}")
            print(f"   {kind.name} with {hp} HP   " + "   ".join(line))


def random_policy_from_the_start() -> None:
    print("2. the uniform-random policy, ten minutes from 0:00, 48 games against STILL")
    games = 48
    for interval in (4, 2, 1):
        env = lanesim.VecEnv(RULES, games, decision_interval=interval, seed=5, threads=4)
        for game in range(games):
            env.set_opponent(game, BotKind.STILL)
        rng = np.random.default_rng(0)
        nonzero = steps = 0
        final = np.zeros((games, 2, lanesim.INFO_SIZE))
        for _ in range(18000 // interval):
            env.step(random_actions(env.mask, rng))
            nonzero += int((env.reward[:, 0] != 0).sum())
            steps += games
            ended = env.ended != 0
            final[ended] = env.final_info[ended]
        creep_score = final[:, 0, FIELD["creep_score"]]
        print(f"   decision every {interval} ticks: creep score per game mean {creep_score.mean():.2f}, max {creep_score.max():.0f}, "
              f"{int((creep_score == 0).sum())} of {games} games with none, deaths {final[:, 0, FIELD['deaths']].mean():.2f}, "
              f"{nonzero} of {steps} agent transitions with a reward")


def random_policy_windups() -> None:
    print("3. windups of a uniform-random policy beside a healthy siege minion, 120 trials of 600 ticks")
    for interval in (4, 2, 1):
        rng = np.random.default_rng(1)
        began = launched = 0
        for _ in range(120):
            game = lanesim.Game(RULES)
            game.step([lanesim.place_champion(0, 0.0, 0.0), lanesim.place_minion(1, MinionKind.SIEGE, 450.0, 100.0)], 1)
            serial = int(game.minions()[0]["serial"])
            was = False
            for t in range(600):
                commands = []
                if t % interval == 0:
                    verb = rng.integers(5)
                    if verb == 1:
                        commands = [lanesim.stop(0)]
                    elif verb == 2:
                        angle, far = rng.integers(16) * math.pi / 8, (50, 150, 400, 1000)[rng.integers(4)]
                        p = game.champions()[0]
                        commands = [lanesim.move(0, float(np.clip(p["x"] + far * math.cos(angle), -9800, 9800)),
                                                 float(np.clip(p["y"] + far * math.sin(angle), -600, 600)))]
                    elif verb == 3:
                        unit = rng.integers(3)
                        targets = [lanesim.attack_minion(0, serial), lanesim.attack_champion(0), lanesim.attack_tower(0, 0)]
                        commands = [targets[unit]] if any(game.minions()["serial"] == serial) or unit else []
                    elif verb == 4:
                        commands = [lanesim.recall(0)]
                if not game.champions()["alive"][0]:
                    break
                shots = len(game.projectiles()[game.projectiles()["team"] == 0])
                game.step(commands, 1)
                now = game.champions()["action"][0] == WINDING_UP
                if now and not was:
                    began += 1
                if was and not now and len(game.projectiles()[game.projectiles()["team"] == 0]) > shots:
                    launched += 1
                was = now
        print(f"   decision every {interval} ticks: {began} windups begun, {launched} launched, share {launched / max(began, 1):.4f}")


if __name__ == "__main__":
    lone_minion_kills()
    random_policy_from_the_start()
    random_policy_windups()
