"""The full map from Python: loading, playing with scripts, snapshots, replays and the batch."""

from pathlib import Path

import numpy as np
import pytest

from lanesim import RefKind, rift

DATA = Path(__file__).resolve().parents[1] / "data"
CHAMPION = {name: i for i, name in enumerate(rift.CHAMPION_FIELDS)}
TEAM = {name: i for i, name in enumerate(rift.TEAM_FIELDS)}


@pytest.fixture(scope="module")
def setup() -> rift.RiftSetup:
    return rift.load_setup(DATA)


def test_a_wrong_override_is_refused():
    with pytest.raises(ValueError, match="does not name a value"):
        rift.load_setup(DATA, {"game.no_such_value": 1})


def test_a_game_continues_from_a_snapshot_as_it_would_have(setup):
    game = rift.RiftGame(setup, 7)
    assert game.play(3000) == 3000
    saved = game.snapshot()
    game.play(3000)
    again = rift.RiftGame(setup, 1)
    again.restore(saved)
    again.play(3000)
    assert again.digest() == game.digest()
    assert game.winner is None
    with pytest.raises(ValueError):
        again.restore(saved[:-1])


def test_a_job_moves_one_champion_and_leaves_the_state_of_the_others_to_the_script(setup):
    game = rift.RiftGame(setup, 7)
    jobs = [None] * 10
    jobs[2] = (rift.Task.GUARD, 0, *setup.camps[rift.DRAGON])
    game.play(2700, jobs)
    champions = game.champions()
    x, y = setup.camps[rift.DRAGON]
    assert np.hypot(champions[2, CHAMPION["x"]] - x, champions[2, CHAMPION["y"]] - y) < 1500
    with pytest.raises(ValueError, match="lane"):
        game.play(8, [(rift.Task.PUSH, 3, 0.0, 0.0)] + [None] * 9)


def test_a_recorded_game_verifies_and_a_changed_one_does_not(setup):
    recorder = rift.RiftRecorder(setup, 3)
    recorder.play(2000)
    replay = recorder.save()
    assert rift.verify_rift_replay(replay)
    with pytest.raises(ValueError):
        rift.verify_rift_replay(replay[: len(replay) // 2])


def test_commands_are_checked(setup):
    game = rift.RiftGame(setup, 3)
    with pytest.raises(ValueError, match="refused"):
        game.step([rift.RiftCommand(rift.RiftTag.CAST_ORB, 0, 0, x=90000.0)])
    assert game.tick == 0
    game.step([rift.RiftCommand(rift.RiftTag.GIVE_GOLD, 0, 1, amount=100_000)])
    assert game.champions()[1, CHAMPION["gold_to_spend"]] == 1500.0


def test_a_command_can_name_a_monster():
    alone = {"game.lane_top": 0, "game.lane_mid": 0, "game.lane_bot": 0, "game.objectives": 0}
    game = rift.RiftGame(rift.load_setup(DATA, alone), 1)
    game.step([], 2400)
    camp = rift.CAMP_NAMES.index("blue_side_gromp")
    x, y = game.setup.camps[camp]
    game.step([rift.RiftCommand(rift.RiftTag.PLACE_CHAMPION, 0, 1, x=x + 300, y=y)])
    game.step([], 4)
    (serial,) = [int(m[0]) for m in game.monsters() if m[1] == camp]
    before = game.champions()[1, CHAMPION["damage_monsters"]]
    game.step([rift.RiftCommand(rift.RiftTag.ATTACK, 0, 1, target_kind=RefKind.MONSTER, serial=serial)], 90)
    assert game.champions()[1, CHAMPION["damage_monsters"]] > before


def test_the_batch_plays_agents_jobs_and_scripts(setup):
    batch = rift.RiftVecEnv(setup, 2, decision_interval=30, episode_ticks=1800, seed=5, threads=2)
    for seat in range(10):
        batch.set_control(1, seat, rift.Control.SCRIPT if seat >= 5 else rift.Control.JOB)
    assert batch.obs.shape == (2, 10, rift.RIFT_OBS_SIZE)
    assert batch.mask.shape == (2, 10, rift.RIFT_MASK_SIZE)
    assert not batch.obs[1, 5:].any() and batch.obs[1, :5].any()
    rng = np.random.default_rng(1)
    ends = []
    for _ in range(61):
        actions = np.stack([rng.integers(0, size, (2, 10)) for size in rift.RIFT_HEAD_SIZES], axis=-1).astype(np.int32)
        batch.step(actions)
        ends.append(batch.ended.copy())
    ends = np.array(ends)
    assert (ends[59] == rift.RiftEnd.TRUNCATED).all() and (np.delete(ends, 59, axis=0) == rift.RiftEnd.NONE).all()
    assert batch.final_teams[0, 0, TEAM["seconds"]] == 60.0 and batch.teams[0, 0, TEAM["seconds"]] == 1.0
    with pytest.raises(ValueError):
        batch.step(np.full((2, 10, 4), 99, dtype=np.int32))


def test_a_batch_begins_from_given_states(setup):
    game = rift.RiftGame(setup, 9)
    game.play(1500)
    first = game.snapshot()
    game.play(1500)
    batch = rift.RiftVecEnv(setup, 2, starts=[first, game.snapshot()])
    assert batch.teams[:, 0, TEAM["seconds"]].tolist() == [50.0, 100.0]
    assert batch.snapshot(0) == first
