"""lanesim.VecEnv as Python sees it. NumPy only, so it runs where PyTorch is absent."""

import numpy as np
import pytest

import lanesim
from lanesim import BotKind, EpisodeEnd, Verb
from lanesim.rl.random_policy import random_actions


def play_random(env, steps, seed=0):
    """Steps `env` with random allowed actions and returns everything it showed, step by step."""
    rng = np.random.default_rng(seed)
    seen = []
    for _ in range(steps):
        env.step(random_actions(env.mask, rng))
        seen.append((env.obs.copy(), env.reward.copy(), env.mask.copy(), env.info.copy(), env.ended.copy()))
    return seen


def idle(games):
    return np.zeros((games, lanesim.SEATS, 4), dtype=np.int32)


def test_the_arrays_have_the_documented_shapes_and_types(rules):
    env = lanesim.VecEnv(rules, 3)
    env.step(idle(3))
    expected = {
        "obs": ((3, 2, lanesim.OBS_SIZE), np.float32),
        "final_obs": ((3, 2, lanesim.OBS_SIZE), np.float32),
        "mask": ((3, 2, lanesim.MASK_SIZE), np.uint8),
        "reward": ((3, 2), np.float32),
        "info": ((3, 2, lanesim.INFO_SIZE), np.float32),
        "final_info": ((3, 2, lanesim.INFO_SIZE), np.float32),
        "ended": ((3,), np.uint8),
    }
    for name, (shape, dtype) in expected.items():
        array = getattr(env, name)
        assert array.shape == shape, name
        assert array.dtype == dtype, name
    assert lanesim.MASK_SIZE == lanesim.HEAD_SIZES[0] + lanesim.HEAD_SIZES[3]
    assert lanesim.HEAD_SIZES == (5, 16, 4, 18)
    assert env.games == 3
    assert env.decision_interval == 4


def test_the_arrays_cannot_be_written(rules):
    env = lanesim.VecEnv(rules, 2)
    for name in ("obs", "final_obs", "mask", "reward", "info", "final_info", "ended"):
        array = getattr(env, name)
        with pytest.raises(ValueError):
            array[...] = 0


def test_the_arrays_show_the_latest_step_without_a_new_read(rules):
    env = lanesim.VecEnv(rules, 1)
    obs = env.obs
    before = obs.copy()
    for _ in range(20):
        env.step(idle(1))
    assert not np.array_equal(obs, before)


def test_a_bad_action_array_raises_and_changes_nothing(rules):
    env = lanesim.VecEnv(rules, 2)
    digest = env.digest(0)
    with pytest.raises(ValueError):
        env.step(np.zeros((1, lanesim.SEATS, 4), dtype=np.int32))
    for head, size in enumerate(lanesim.HEAD_SIZES):
        for bad in (size, -1):
            actions = idle(2)
            actions[1, 1, head] = bad
            with pytest.raises(ValueError):
                env.step(actions)
    assert env.tick(0) == 0
    assert env.digest(0) == digest


def test_the_thread_count_does_not_change_the_games(rules):
    one = lanesim.VecEnv(rules, 5, seed=3, threads=1)
    two = lanesim.VecEnv(rules, 5, seed=3, threads=2)
    for game in (3, 4):
        one.set_opponent(game, BotKind.PUSHER)
        two.set_opponent(game, BotKind.PUSHER)
    for a, b in zip(play_random(one, 300), play_random(two, 300)):
        for x, y in zip(a, b):
            assert np.array_equal(x, y)
    assert [one.digest(g) for g in range(5)] == [two.digest(g) for g in range(5)]


def test_a_controller_at_seat_1_plays_instead_of_the_actions(rules):
    agent = lanesim.VecEnv(rules, 1)
    controlled = lanesim.VecEnv(rules, 1)
    controlled_other_actions = lanesim.VecEnv(rules, 1)
    controlled.set_opponent(0, BotKind.PUSHER)
    controlled_other_actions.set_opponent(0, BotKind.PUSHER)

    walk = idle(1)
    walk[0, 1] = (int(Verb.MOVE), 0, 3, 0)
    for _ in range(100):
        agent.step(idle(1))
        controlled.step(idle(1))
        controlled_other_actions.step(walk)
    assert controlled.digest(0) != agent.digest(0)
    assert controlled.digest(0) == controlled_other_actions.digest(0)

    controlled.set_opponent(0, None)
    controlled_other_actions.set_opponent(0, None)
    for _ in range(100):
        controlled.step(idle(1))
        controlled_other_actions.step(walk)
    assert controlled.digest(0) != controlled_other_actions.digest(0)


def test_the_reward_is_zero_sum_and_follows_the_earned_gold(rules):
    env = lanesim.VecEnv(rules, 2, episode_ticks=9000)
    env.set_opponent(0, BotKind.LAST_HITTER)
    env.set_opponent(1, BotKind.PUSHER)
    total = np.zeros((2, 2))
    for _ in range(9000 // 4 - 1):
        env.step(idle(2))
        assert np.array_equal(env.reward[:, 0], -env.reward[:, 1])
        total += env.reward
    assert (env.ended == EpisodeEnd.NONE).all()
    lead = env.info[:, 0, 0] - env.info[:, 1, 0]
    assert (lead < 0).all(), "the controllers earn gold and the idle seat earns none"
    assert total[:, 0] == pytest.approx(lead / lanesim.REWARD_GOLD_SCALE, abs=1e-3)


def test_a_cut_reports_the_game_at_the_cut_and_starts_the_next_episode(rules):
    env = lanesim.VecEnv(rules, 2, episode_ticks=40)
    first_obs = env.obs.copy()
    for step in range(1, 10):
        env.step(idle(2))
        assert (env.ended == EpisodeEnd.NONE).all()
        assert env.tick(0) == 4 * step
    at_step_9 = env.obs.copy()

    env.step(idle(2))
    assert (env.ended == EpisodeEnd.TRUNCATED).all()
    assert env.tick(0) == 0
    assert np.array_equal(env.obs, first_obs), "obs is already the next episode's first view"
    assert not np.array_equal(env.final_obs, first_obs)
    assert not np.array_equal(env.final_obs, at_step_9), "final_obs is the game after the last step, not before it"

    env.step(idle(2))
    assert (env.ended == EpisodeEnd.NONE).all()
    assert env.tick(0) == 4


def test_every_seat_may_always_continue(rules):
    env = lanesim.VecEnv(rules, 4)
    env.set_opponent(3, BotKind.PUSHER)
    assert (env.mask[:, :, int(Verb.CONTINUE)] == 1).all()
    for _, _, mask, _, _ in play_random(env, 400):
        assert (mask[:, :, int(Verb.CONTINUE)] == 1).all()
        no_unit = mask[:, :, lanesim.HEAD_SIZES[0]:].sum(axis=-1) == 0
        assert (mask[:, :, int(Verb.ATTACK)][no_unit] == 0).all()


def test_random_allowed_actions_cause_no_masked_orders(rules):
    env = lanesim.VecEnv(rules, 3)
    play_random(env, 1500)
    assert (env.info[:, :, 6] == 0).all()


def test_reset_starts_every_game_again(rules):
    env = lanesim.VecEnv(rules, 2)
    first_obs, first_digest = env.obs.copy(), env.digest(1)
    play_random(env, 50)
    env.reset()
    assert env.tick(1) == 0
    assert env.digest(1) == first_digest
    assert np.array_equal(env.obs, first_obs)
