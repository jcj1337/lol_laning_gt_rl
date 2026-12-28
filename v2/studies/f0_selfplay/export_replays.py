"""Turns the recorded states of a game into a replay file that the viewer opens.

A learning environment does not say which engine commands its players gave. This script
finds them from the states: it plays each tick without a command, compares the result with
the recorded state, and where they differ it tries the orders that the recorded state shows.
A command is accepted only when the engine's whole state then equals the recorded one, so
the file replays the same game byte for byte or is not written.

A replay file begins at 0:00 by its format, so only games from the standard start can be
exported.
"""

import itertools

import numpy as np

import lanesim

from common import RULES, RULESET_PATH
from state_layout import STATE

NONE, MOVE, ATTACK, RECALL = (int(getattr(lanesim.Order, name)) for name in ("NONE", "MOVE", "ATTACK", "RECALL"))


def candidates(team: int, before: np.ndarray, after: np.ndarray) -> list:
    """The orders that could have led champion `team` to what it is doing after the tick. None is no order."""
    now, was = after["champions"][team], before["champions"][team]
    order = int(now["order"])
    found = []
    if order == MOVE:
        found.append(lanesim.move(team, float(now["destination_x"]), float(now["destination_y"])))
    if order == RECALL:
        found.append(lanesim.recall(team))
    if order == ATTACK:
        kind, target = int(now["target"]["kind"]), now["target"]
        if kind == int(lanesim.RefKind.CHAMPION):
            found.append(lanesim.attack_champion(team))
        elif kind == int(lanesim.RefKind.TOWER):
            found.append(lanesim.attack_tower(team, int(target["slot"])))
        else:
            found.append(lanesim.attack_minion(team, int(target["serial"])))
    if order == NONE:
        found.append(lanesim.stop(team))
        # An order that ended within the tick: a short walk, or an attack whose target died.
        found.append(lanesim.move(team, float(now["x"]), float(now["y"])))
        if int(was["alive"]):
            found.append(lanesim.attack_champion(team))
    return [None, *found]


def commands_between(game: lanesim.Game, before: np.ndarray, after: np.ndarray) -> list:
    options = [candidates(team, before, after) for team in (0, 1)]
    wanted = after.tobytes()
    for pair in sorted(itertools.product(*options), key=lambda pair: sum(command is not None for command in pair)):
        commands = [command for command in pair if command is not None]
        game.restore(before.tobytes())
        try:
            if game.step(commands, 1) == 1 and game.snapshot() == wanted:
                return commands
        except ValueError:
            continue  # the engine refuses this order in this state
    raise RuntimeError(f"no pair of orders explains tick {int(after['tick'])}")


def replay_of(states: np.ndarray) -> bytes:
    """The replay file of these consecutive states, which must begin at tick 0."""
    assert states.dtype == STATE and int(states["tick"][0]) == 0, "a replay begins at 0:00"
    recorder = lanesim.Recorder(RULESET_PATH.read_bytes().decode("utf-8"))
    game = lanesim.Game(RULES)
    for before, after in zip(states, states[1:]):
        recorder.step(commands_between(game, before, after), 1)
    game.restore(states[-1].tobytes())
    if recorder.digest() != game.digest():
        raise RuntimeError("the recorded game is not the one that was played")
    data = recorder.save()
    if lanesim.Player(data).run_to_end() != "finished":
        raise RuntimeError("the replay does not verify")
    return data
