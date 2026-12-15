"""Replays through Python, and replays made by the other builds (native C++ and the browser module)."""

import os
from pathlib import Path

import pytest

import lanesim
from lanesim import MinionKind, damage_minion, place_minion, remove_minion

from conftest import with_value

CROSS_BUILD_DIR = os.environ.get("LANESIM_CROSS_BUILD_DIR")


def record(ruleset_text: str, ticks: int) -> tuple[lanesim.Recorder, int]:
    """Records a game with all three commands. Returns the recorder and how many commands it took."""
    recorder = lanesim.Recorder(ruleset_text)
    count = 0
    for t in range(0, ticks, 100):
        n = t // 100
        side = n % 2
        commands = [place_minion(side, MinionKind(n % 3), (-1) ** side * 25.0 * n, 7.5 * (n % 9) - 30)]
        # The hand tool on the oldest living minion of the other team: a hit, or a removal.
        minions = recorder.minions()
        others = minions[minions["team"] == 1 - side]
        if len(others) > 0:
            serial = int(others["serial"].min())
            commands.append(remove_minion(1 - side, serial) if n % 4 < 2 else damage_minion(1 - side, serial, 100 * n + 1))
        recorder.step(commands, ticks=100)
        count += len(commands)
    return recorder, count


def test_a_recorded_game_verifies_and_reaches_the_recorded_state(ruleset_text):
    recorder, count = record(ruleset_text, 4000)
    assert count > 60
    player = lanesim.verify_replay(recorder.save())
    assert player.status == "finished"
    assert player.tick == player.tick_count == 4000
    assert player.command_count == count
    assert player.digest() == recorder.digest()


def test_a_replay_survives_a_file(ruleset_text, tmp_path):
    data = record(ruleset_text, 1000)[0].save()
    lanesim.write_replay(tmp_path / "game.lsreplay", data)
    assert lanesim.read_replay(tmp_path / "game.lsreplay") == data


def test_a_replay_can_be_played_in_pieces(ruleset_text):
    player = lanesim.Player(record(ruleset_text, 900)[0].save())
    assert player.step(ticks=450) == "playing"
    assert player.tick == 450
    assert len(player.towers()) == 4
    assert player.step(ticks=10_000) == "finished"
    assert player.tick == 900


def test_a_changed_replay_diverges_or_is_refused(ruleset_text):
    data = bytearray(record(ruleset_text, 2000)[0].save())
    wrong_final = bytes(data[:-1]) + bytes([data[-1] ^ 1])
    assert lanesim.verify_replay(wrong_final).status == "diverged"
    with pytest.raises(ValueError):
        lanesim.Player(bytes(data[:-5]))
    with pytest.raises(ValueError, match="not a lanesim replay"):
        lanesim.Player(b"something else entirely, long enough to hold a header")
    older_format = bytes(data[:4]) + (1).to_bytes(4, "little") + bytes(data[8:])
    with pytest.raises(ValueError, match="format version 1"):
        lanesim.Player(older_format)


def test_a_replay_carries_its_own_ruleset(ruleset_text):
    recorder = lanesim.Recorder(with_value(ruleset_text, "minion.move_speed", 420))
    recorder.step(ticks=1500)
    player = lanesim.verify_replay(recorder.save())
    assert player.status == "finished"
    assert player.ruleset.values["minion.move_speed"] == 420


def test_a_game_that_failed_is_recorded_and_plays_back_to_the_same_failure(ruleset_text):
    text = with_value(with_value(ruleset_text, "caster.missile_speed", 1), "minion.separation_speed", 0)
    recorder = lanesim.Recorder(text)
    casters = [place_minion(0, MinionKind.CASTER, -300.0, 0.0) for _ in range(40)]
    assert recorder.step([place_minion(1, MinionKind.SIEGE, 300.0, 0.0), *casters], ticks=300) == 60
    assert recorder.failure == lanesim.Failure.PROJECTILE_CAPACITY
    player = lanesim.verify_replay(recorder.save())
    assert player.status == "finished"
    assert player.failure == lanesim.Failure.PROJECTILE_CAPACITY
    assert player.digest() == recorder.digest()


@pytest.mark.skipif(CROSS_BUILD_DIR is None, reason="set LANESIM_CROSS_BUILD_DIR, as v2/tools/accept_s2.sh does")
def test_replays_recorded_by_the_other_builds_verify_here():
    files = sorted(Path(CROSS_BUILD_DIR).glob("*.lsreplay"))
    recorded_elsewhere = [f for f in files if not f.name.startswith("python")]
    assert {f.name.split("_")[0] for f in recorded_elsewhere} >= {"native", "wasm"}, files
    for file in recorded_elsewhere:
        player = lanesim.verify_replay(lanesim.read_replay(file))
        assert player.status == "finished", file.name
        assert player.tick_count > 1000 and player.command_count > 0, file.name


@pytest.mark.skipif(CROSS_BUILD_DIR is None, reason="set LANESIM_CROSS_BUILD_DIR, as v2/tools/accept_s2.sh does")
def test_record_a_replay_for_the_other_builds_to_verify(ruleset_text):
    lanesim.write_replay(Path(CROSS_BUILD_DIR) / "python_scene.lsreplay", record(ruleset_text, 6000)[0].save())
