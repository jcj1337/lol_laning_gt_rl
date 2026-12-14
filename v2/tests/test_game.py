"""The engine through its Python interface: stepping, snapshots, failures, the thread guard."""

import sys
import threading

import numpy as np
import pytest

import lanesim
from lanesim import Failure, MinionKind, place_minion


def test_a_new_game_is_at_tick_zero_and_steps_one_tick_at_a_time(game):
    assert game.tick == 0
    assert game.step() == 1
    assert game.step(ticks=29) == 29
    assert game.tick == 30
    assert game.failure == Failure.NONE


def test_many_ticks_in_one_call_equal_the_same_ticks_one_by_one(rules):
    a, b = lanesim.Game(rules), lanesim.Game(rules)
    a.step(ticks=5000)
    for _ in range(5000):
        b.step()
    assert a.digest() == b.digest()
    assert len(a.digest()) == 32


def test_reset_returns_to_the_first_digest(game):
    first = game.digest()
    game.step(ticks=2000)
    assert game.digest() != first
    game.reset()
    assert game.tick == 0 and game.digest() == first


def test_a_restored_snapshot_continues_to_the_same_digest(rules):
    original = lanesim.Game(rules)
    original.step([place_minion(0, MinionKind.SIEGE, -500.0, 40.0)], ticks=1500)
    saved = original.snapshot()
    assert len(saved) == lanesim.STATE_SIZE
    original.step(ticks=1500)

    restored = lanesim.Game(rules)
    restored.restore(saved)
    assert restored.tick == 1500
    restored.step(ticks=1500)
    assert restored.digest() == original.digest()


def test_restore_refuses_damaged_bytes_and_leaves_the_game_alone(game):
    game.step(ticks=1000)
    before = game.digest()
    good = game.snapshot()
    with pytest.raises(ValueError, match="size"):
        game.restore(good[:-1])
    flipped_version = bytes([good[0] ^ 1]) + good[1:]
    with pytest.raises(ValueError, match="mechanics version"):
        game.restore(flipped_version)
    with pytest.raises(ValueError):
        game.restore(b"\xff" * len(good))
    assert game.digest() == before


def test_a_snapshot_from_another_ruleset_is_refused(ruleset_text, game):
    faster = lanesim.Game(lanesim.Ruleset.parse(ruleset_text.replace("value = 350", "value = 400")))
    with pytest.raises(ValueError, match="ruleset"):
        game.restore(faster.snapshot())


def test_the_first_minions_meet_at_the_midpoint_at_0_54(game):
    game.step(ticks=1620)
    minions = game.minions()
    first = minions[minions["serial"] == 1]
    assert sorted(first["team"]) == [0, 1]
    assert np.all(np.abs(first["x"]) < 350 / 30)
    assert np.all(first["y"] == 0)
    assert set(minions["kind"]) == {MinionKind.MELEE, MinionKind.CASTER}


def test_a_refused_command_raises_and_changes_nothing(game):
    before = game.digest()
    with pytest.raises(ValueError):
        game.step([place_minion(0, MinionKind.MELEE, 0.0, 601.0)])
    with pytest.raises(ValueError):
        game.step([place_minion(3, MinionKind.MELEE, 0.0, 0.0)])
    with pytest.raises(ValueError):
        game.step([place_minion(0, MinionKind.MELEE, float("nan"), 0.0)])
    assert game.tick == 0 and game.digest() == before


def test_a_full_team_fails_the_game_and_the_failure_is_reported(game):
    one = [place_minion(1, MinionKind.CASTER, 100.0, 0.0)]
    for _ in range(lanesim.MINIONS_PER_TEAM):
        assert game.step(one) == 1
    assert game.step(one) == 0
    assert game.failure == Failure.MINION_CAPACITY
    assert len(game.minions()) == lanesim.MINIONS_PER_TEAM
    assert game.step(ticks=10) == 0


def test_a_second_thread_cannot_enter_a_game_that_is_stepping(game):
    """The interpreter lock is released during a step, so the game guards itself."""
    refused = []
    stepping = threading.Event()

    def long_step():
        stepping.set()
        game.step(ticks=lanesim.MAX_TICK)

    worker = threading.Thread(target=long_step)
    worker.start()
    stepping.wait()
    while worker.is_alive() and not refused:
        try:
            game.digest()
        except RuntimeError as error:
            refused.append(str(error))
    worker.join()
    assert refused and "in use" in refused[0]
    assert game.tick == lanesim.MAX_TICK
    game.digest()


def test_lanesim_does_not_import_v1():
    assert "lanegame" not in sys.modules
    assert "experiments" not in sys.modules


def test_commands_with_zero_ticks_are_refused_not_dropped(game):
    with pytest.raises(ValueError, match="at least one tick"):
        game.step([place_minion(0, MinionKind.MELEE, 0.0, 0.0)], ticks=0)
    assert game.step(ticks=0) == 0
    assert game.tick == 0 and len(game.minions()) == 0
