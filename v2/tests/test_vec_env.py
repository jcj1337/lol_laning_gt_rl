"""lanesim.VecEnv as Python sees it. NumPy only, so it runs where PyTorch is absent."""

import numpy as np
import pytest

import lanesim
from conftest import with_value
from lanesim import BotKind, EpisodeEnd, Verb
from lanesim.rl.random_policy import random_actions

FIELD = {name: index for index, name in enumerate(lanesim.info_fields())}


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
    assert lanesim.HEAD_SIZES == (7 + len(lanesim.ITEM_KEYS), 16, 4, 18)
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
    lead = env.info[:, 0, FIELD["gold"]] - env.info[:, 1, FIELD["gold"]]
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
    assert (env.info[:, :, FIELD["masked_orders"]] == 0).all()


def test_reset_starts_every_game_again(rules):
    env = lanesim.VecEnv(rules, 2)
    first_obs, first_digest = env.obs.copy(), env.digest(1)
    play_random(env, 50)
    env.reset()
    assert env.tick(1) == 0
    assert env.digest(1) == first_digest
    assert np.array_equal(env.obs, first_obs)


def bot_game_snapshots(rules, ticks):
    """The snapshots of a game between two scripted controllers at these ticks."""
    game = lanesim.Game(rules)
    snapshots = []
    for tick in ticks:
        game.step(ticks=tick - game.tick, bots=(BotKind.LAST_HITTER, BotKind.PUSHER))
        snapshots.append(game.snapshot())
    return snapshots


def test_the_info_fields_are_named_in_order():
    fields = lanesim.info_fields()
    assert len(fields) == lanesim.INFO_SIZE == len(set(fields))
    assert fields[:9] == ("gold", "creep_score", "xp", "level", "hp_share", "deaths", "masked_orders", "stale_orders", "ticks")
    for name in ("orders_accepted", "enemy_minion_deaths", "enemy_minion_deaths_in_range", "views_with_dropped_minions",
                 "views_with_dropped_projectiles", "start_index"):
        assert name in fields


def test_episodes_begin_from_the_start_book_and_run_their_full_length(rules):
    ticks = (900, 2100, 3300)
    env = lanesim.VecEnv(rules, 8, episode_ticks=200, seed=1, starts=bot_game_snapshots(rules, ticks))
    used = set()
    for _ in range(3):
        starts = env.info[:, 0, FIELD["start_index"]].astype(int)
        used.update(starts.tolist())
        assert [env.tick(g) for g in range(8)] == [ticks[i] for i in starts]
        assert (env.info[:, :, FIELD["ticks"]] == 0).all()
        for _ in range(49):
            env.step(idle(8))
            assert (env.ended == EpisodeEnd.NONE).all()
        env.step(idle(8))
        assert (env.ended == EpisodeEnd.TRUNCATED).all()
        assert (env.final_info[:, :, FIELD["ticks"]] == 200).all()
    assert used == {0, 1, 2}


def test_a_start_book_read_in_order_gives_every_start_equally_often(rules):
    ticks = (900, 2100, 3300)
    snapshots = bot_game_snapshots(rules, ticks)
    for seed in (1, 2):
        env = lanesim.VecEnv(rules, 6, episode_ticks=8, seed=seed, starts=snapshots, starts_in_order=True)
        for episode in range(4):
            assert env.info[:, 0, FIELD["start_index"]].tolist() == [(game + episode) % 3 for game in range(6)]
            assert [env.tick(g) for g in range(6)] == [ticks[(game + episode) % 3] for game in range(6)]
            env.step(idle(6))
            env.step(idle(6))
            assert (env.ended == EpisodeEnd.TRUNCATED).all()
    scrambled = lanesim.VecEnv(rules, 6, episode_ticks=8, seed=1, starts=snapshots)
    with pytest.raises(ValueError, match="configuration"):
        scrambled.restore(env.snapshot())


def test_a_bad_start_is_refused(rules, ruleset_text):
    good = bot_game_snapshots(rules, (300,))[0]
    other_rules = lanesim.Ruleset.parse(with_value(ruleset_text, "waves.first_spawn_ms", 3_600_000))
    with pytest.raises(ValueError, match="start 1"):
        lanesim.VecEnv(rules, 2, starts=[good, good[:-1]])
    with pytest.raises(ValueError, match="start 0"):
        lanesim.VecEnv(other_rules, 2, starts=[good])
    damaged = bytearray(good)
    damaged[4:8] = (lanesim.MAX_TICK + 1).to_bytes(4, "little")
    with pytest.raises(ValueError, match="start 1"):
        lanesim.VecEnv(rules, 2, starts=[good, bytes(damaged)])


@pytest.mark.parametrize("with_book", [False, True])
def test_a_restored_batch_continues_as_the_saved_one(rules, with_book):
    games, steps, saved_at = 6, 420, 170
    settings = dict(episode_ticks=600, seed=12, stagger_first_episode=True,
                    starts=bot_game_snapshots(rules, (600, 1500, 2400)) if with_book else [])

    def build(threads):
        return lanesim.VecEnv(rules, games, threads=threads, **settings)

    def set_opponents(env):
        env.set_opponent(1, BotKind.PUSHER)
        env.set_opponent(4, BotKind.LAST_HITTER, timed=True)

    def shown(env):
        cut = env.ended != EpisodeEnd.NONE
        return (env.obs.copy(), env.reward.copy(), env.mask.copy(), env.info.copy(), env.ended.copy(),
                env.final_obs[cut].copy(), env.final_info[cut].copy())

    def same(a, b):
        return all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))

    # The action stream is fixed in advance: any allowed or forbidden choice of every head.
    rng = np.random.default_rng(7)
    stream = np.stack([rng.integers(0, size, size=(steps, games, lanesim.SEATS), dtype=np.int32) for size in lanesim.HEAD_SIZES], axis=-1)

    unbroken = build(1)
    set_opponents(unbroken)
    expected = []
    for actions in stream:
        unbroken.step(actions)
        expected.append(shown(unbroken))
    cuts = np.array([(e[4] == EpisodeEnd.TRUNCATED).sum() for e in expected])
    assert cuts[:saved_at].sum() >= games and cuts[saved_at:].sum() >= games
    assert all(((e[4] == EpisodeEnd.NONE) | (e[4] == EpisodeEnd.TRUNCATED)).all() for e in expected)

    saved = build(3)
    set_opponents(saved)
    for actions in stream[:saved_at]:
        saved.step(actions)
    snapshot = saved.snapshot()
    assert same(shown(saved), expected[saved_at - 1]), "taking a snapshot changes nothing"

    resumed = build(2)
    resumed.restore(snapshot)
    assert np.array_equal(resumed.obs, saved.obs)
    assert np.array_equal(resumed.mask, saved.mask)
    assert np.array_equal(resumed.info, saved.info)
    assert (resumed.reward == 0).all() and (resumed.ended == EpisodeEnd.NONE).all()
    assert resumed.snapshot() == snapshot

    for step in range(saved_at, steps):
        saved.step(stream[step])
        resumed.step(stream[step])
        assert same(shown(saved), expected[step]), step
        assert same(shown(resumed), expected[step]), step
    assert [resumed.digest(g) for g in range(games)] == [unbroken.digest(g) for g in range(games)]


def test_a_snapshot_of_another_batch_is_refused_and_changes_nothing(rules):
    env = lanesim.VecEnv(rules, 2, seed=1)
    play_random(env, 30)
    own, obs = env.snapshot(), env.obs.copy()
    others = [
        lanesim.VecEnv(rules, 3, seed=1).snapshot(),
        lanesim.VecEnv(rules, 2, seed=2).snapshot(),
        lanesim.VecEnv(rules, 2, seed=1, observation_delay=4).snapshot(),
        lanesim.VecEnv(rules, 2, seed=1, starts=bot_game_snapshots(rules, (300,))).snapshot(),
        own[:-1],
        b"",
    ]
    for other in others:
        with pytest.raises(ValueError):
            env.restore(other)
        assert env.snapshot() == own
        assert np.array_equal(env.obs, obs)


def test_a_timed_controller_differs_from_an_untimed_one_only_under_a_delay(rules):
    def play(timed, **settings):
        env = lanesim.VecEnv(rules, 1, seed=5, **settings)
        env.set_opponent(0, BotKind.LAST_HITTER, timed=timed)
        for _ in range(9000 // env.decision_interval):
            env.step(idle(1))
            assert env.ended[0] == EpisodeEnd.NONE
        return env.digest(0), env.info[0, 1].copy()

    instant = dict(decision_interval=1, observation_delay=0)
    assert play(False, **instant)[0] == play(True, **instant)[0]

    untimed_digest, untimed_info = play(False)
    timed_digest, timed_info = play(True)
    assert timed_digest != untimed_digest
    assert timed_info[FIELD["creep_score"]] > 0
    assert untimed_info[FIELD["stale_orders"]] == 0
    assert timed_info[FIELD["orders_accepted"]] + timed_info[FIELD["stale_orders"]] <= 9000 // 4


def test_a_timed_controller_decides_on_the_tick_of_its_phase_from_the_game_a_delay_before(rules):
    # The same controller driven by hand through a plain game: once per step, on the tick of
    # seat 1's phase, from the state 5 ticks before that tick. An order the engine refuses is dropped.
    interval, delay = 4, 5
    phases_seen = set()
    for seed in range(64):
        env = lanesim.VecEnv(rules, 1, seed=seed, episode_ticks=40_000)
        env.set_opponent(0, BotKind.LAST_HITTER, timed=True)
        phase = env.phases(0)[1]
        if phase in phases_seen:
            continue
        phases_seen.add(phase)

        direct, seen = lanesim.Game(rules), lanesim.Game(rules)
        history = {0: direct.snapshot()}
        stale = 0
        for _ in range(1500):
            env.step(idle(1))
            for offset in range(interval):
                tick = direct.tick
                command = None
                if offset == phase:
                    seen.restore(history[max(tick - delay, 0)])
                    # It shops from its own purse as it is now, and only otherwise plays from what it saw.
                    command = direct.bot_purchase(1) or seen.bot_command(BotKind.LAST_HITTER, 1)
                try:
                    direct.step([command] if command is not None else [])
                except ValueError:
                    stale += 1
                    direct.step()
                history[direct.tick] = direct.snapshot()
                history.pop(direct.tick - delay - 1, None)
            assert env.digest(0) == direct.digest(), (phase, direct.tick)
        assert env.info[0, 1, FIELD["stale_orders"]] == stale > 0
        assert env.info[0, 1, FIELD["creep_score"]] > 0
        if len(phases_seen) == interval:
            break
    assert phases_seen == {0, 1, 2, 3}
