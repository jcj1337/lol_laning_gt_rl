"""Replays through Python, and replays made by the other builds (native C++ and the browser module)."""

import os
from pathlib import Path

import pytest

import lanesim
from lanesim import MinionKind, place_minion

CROSS_BUILD_DIR = os.environ.get("LANESIM_CROSS_BUILD_DIR")


def record(ruleset_text: str, ticks: int) -> lanesim.Recorder:
    recorder = lanesim.Recorder(ruleset_text)
    for t in range(0, ticks, 100):
        side = (t // 100) % 2
        commands = [place_minion(side, MinionKind(t // 100 % 3), (-1) ** side * 25.0 * (t // 100), 7.5 * (t // 100 % 9) - 30)]
        recorder.step(commands, ticks=100)
    return recorder


def test_a_recorded_game_verifies_and_reaches_the_recorded_state(ruleset_text):
    recorder = record(ruleset_text, 4000)
    player = lanesim.verify_replay(recorder.save())
    assert player.status == "finished"
    assert player.tick == player.tick_count == 4000
    assert player.command_count == 40
    assert player.digest() == recorder.digest()


def test_a_replay_survives_a_file(ruleset_text, tmp_path):
    data = record(ruleset_text, 1000).save()
    lanesim.write_replay(tmp_path / "game.lsreplay", data)
    assert lanesim.read_replay(tmp_path / "game.lsreplay") == data


def test_a_replay_can_be_played_in_pieces(ruleset_text):
    player = lanesim.Player(record(ruleset_text, 900).save())
    assert player.step(ticks=450) == "playing"
    assert player.tick == 450
    assert player.step(ticks=10_000) == "finished"
    assert player.tick == 900


def test_a_changed_replay_diverges_or_is_refused(ruleset_text):
    data = bytearray(record(ruleset_text, 2000).save())
    wrong_final = bytes(data[:-1]) + bytes([data[-1] ^ 1])
    assert lanesim.verify_replay(wrong_final).status == "diverged"
    with pytest.raises(ValueError):
        lanesim.Player(bytes(data[:-5]))
    with pytest.raises(ValueError, match="not a lanesim replay"):
        lanesim.Player(b"something else entirely, long enough to hold a header")


def test_a_replay_carries_its_own_ruleset(ruleset_text):
    recorder = lanesim.Recorder(ruleset_text.replace("value = 350", "value = 420"))
    recorder.step(ticks=1500)
    player = lanesim.verify_replay(recorder.save())
    assert player.status == "finished"
    assert player.ruleset.values["minion.move_speed"] == 420


@pytest.mark.skipif(CROSS_BUILD_DIR is None, reason="set LANESIM_CROSS_BUILD_DIR, as v2/tools/accept_s1.sh does")
def test_replays_recorded_by_the_other_builds_verify_here():
    files = sorted(Path(CROSS_BUILD_DIR).glob("*.lsreplay"))
    recorded_elsewhere = [f for f in files if not f.name.startswith("python")]
    assert {f.name.split("_")[0] for f in recorded_elsewhere} >= {"native", "wasm"}, files
    for file in recorded_elsewhere:
        player = lanesim.verify_replay(lanesim.read_replay(file))
        assert player.status == "finished", file.name
        assert player.tick_count > 1000 and player.command_count > 0, file.name


@pytest.mark.skipif(CROSS_BUILD_DIR is None, reason="set LANESIM_CROSS_BUILD_DIR, as v2/tools/accept_s1.sh does")
def test_record_a_replay_for_the_other_builds_to_verify(ruleset_text):
    lanesim.write_replay(Path(CROSS_BUILD_DIR) / "python_scene.lsreplay", record(ruleset_text, 6000).save())
