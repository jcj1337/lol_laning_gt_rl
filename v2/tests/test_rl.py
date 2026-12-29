"""The trainer in lanesim.rl, on the CPU with tiny sizes."""

import json
import math

import pytest

torch = pytest.importorskip("torch")

import lanesim  # noqa: E402
from conftest import RULESET_PATH, with_value  # noqa: E402
import numpy as np  # noqa: E402

from lanesim import start_book  # noqa: E402
from lanesim.rl import budget, checkpoint, diagnostics, evaluate, policy, ppo, train, widen  # noqa: E402
from lanesim.rl.ppo import Config  # noqa: E402

torch.set_num_threads(1)

VERBS, DIRECTIONS, DISTANCES, UNITS = lanesim.HEAD_SIZES
CONTINUE, MOVE, ATTACK = int(lanesim.Verb.CONTINUE), int(lanesim.Verb.MOVE), int(lanesim.Verb.ATTACK)
CAST_AT_UNIT, CAST_AT_POINT = int(lanesim.Verb.CAST_AT_UNIT), int(lanesim.Verb.CAST_AT_POINT)


def tiny(out, **changes) -> Config:
    """Four games of ten environment steps each, one of them against a controller."""
    cfg = Config(ruleset=str(RULESET_PATH), out=str(out), games=4, rollout=8, iterations=2, episode_ticks=40, width=16, minibatches=2)
    for name, value in changes.items():
        setattr(cfg, name, value)
    return cfg


def parameters(trainer) -> list:
    return [p.detach().clone() for p in [*trainer.actor.parameters(), *trainer.critic.parameters()]]


def same(a: list, b: list) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


QUIET = {"log": lambda text: None}
WALL_CLOCK_KEYS = ("wall_s", "wall_total_s", "agent_transitions_per_s", "environment_steps_per_s")


def without_wall_clock(lines: list[dict]) -> list[str]:
    """The metrics lines as text, without the keys that hold measured seconds. As text, a NaN equals a NaN."""
    return [json.dumps({key: value for key, value in line.items() if key not in WALL_CLOCK_KEYS}) for line in lines]


def write_book(path, rules, ticks, split="training") -> str:
    """A start book of a game between two scripted controllers at these ticks, when the waves are fighting."""
    game = lanesim.Game(rules)
    snapshots = []
    for tick in ticks:
        game.step(ticks=tick - game.tick, bots=(lanesim.BotKind.LAST_HITTER, lanesim.BotKind.PUSHER))
        snapshots.append(game.snapshot())
    start_book.write(path, start_book.StartBook(path.stem, split, [{"tick": tick} for tick in ticks], snapshots, {"made_by": "test"}), rules)
    return str(path)


def test_sampling_never_picks_a_masked_choice():
    generator = torch.Generator().manual_seed(0)
    rows = 4000
    logits = torch.randn(rows, VERBS + DIRECTIONS + DISTANCES + UNITS, generator=generator)
    mask = (torch.rand(rows, lanesim.MASK_SIZE, generator=generator) < 0.3).to(torch.uint8)
    mask[:, CONTINUE] = 1
    no_unit = mask[:, VERBS:].sum(dim=1) == 0
    mask[no_unit, ATTACK] = 0
    mask[no_unit, CAST_AT_UNIT] = 0
    assert no_unit.any() and (~no_unit).any()

    for greedy in (False, True):
        actions = policy.sample(policy.head_log_probs(logits, mask), generator, greedy=greedy)
        assert (mask.gather(1, actions[:, 0:1]) == 1).all()
        has_unit = ~no_unit
        assert (mask[has_unit, VERBS:].gather(1, actions[has_unit, 3:4]) == 1).all()
        assert ((actions[:, 0] != ATTACK) & (actions[:, 0] != CAST_AT_UNIT))[no_unit].all()


def test_a_mask_without_units_gives_finite_numbers():
    logits = torch.randn(3, VERBS + DIRECTIONS + DISTANCES + UNITS, generator=torch.Generator().manual_seed(1))
    mask = torch.zeros(3, lanesim.MASK_SIZE, dtype=torch.uint8)
    mask[:, CONTINUE] = 1
    log_probs = policy.head_log_probs(logits, mask)
    actions = policy.sample(log_probs, torch.Generator().manual_seed(1))
    action_entropy, per_head = policy.entropy(log_probs)

    assert (actions[:, 0] == CONTINUE).all()
    assert torch.equal(policy.action_log_prob(log_probs, actions), torch.zeros(3)), "the only allowed verb has probability 1"
    assert torch.isfinite(per_head).all()
    assert action_entropy == pytest.approx(torch.zeros(3), abs=1e-6)


def test_the_log_probability_counts_only_the_heads_the_verb_reads():
    logits = torch.zeros(VERBS, VERBS + DIRECTIONS + DISTANCES + UNITS)
    mask = torch.ones(VERBS, lanesim.MASK_SIZE, dtype=torch.uint8)
    log_probs = policy.head_log_probs(logits, mask)
    actions = torch.tensor([[verb, 3, 2, 7] for verb in range(VERBS)])

    expected = [-math.log(VERBS)] * VERBS
    for verb in (MOVE, CAST_AT_POINT):
        expected[verb] -= math.log(DIRECTIONS) + math.log(DISTANCES)
    for verb in (ATTACK, CAST_AT_UNIT):
        expected[verb] -= math.log(UNITS)
    assert policy.action_log_prob(log_probs, actions).tolist() == pytest.approx(expected, rel=1e-5)

    action_entropy, _ = policy.entropy(log_probs)
    whole = math.log(VERBS) + 2 * (math.log(DIRECTIONS) + math.log(DISTANCES) + math.log(UNITS)) / VERBS
    assert action_entropy.tolist() == pytest.approx([whole] * VERBS, rel=1e-5)


def test_masked_choices_are_left_out_of_the_probabilities():
    logits = torch.zeros(1, VERBS + DIRECTIONS + DISTANCES + UNITS)
    mask = torch.zeros(1, lanesim.MASK_SIZE, dtype=torch.uint8)
    mask[0, [CONTINUE, ATTACK]] = 1
    mask[0, [VERBS + 2, VERBS + 5, VERBS + 9, VERBS + 17]] = 1
    log_probs = policy.head_log_probs(logits, mask)
    attack = torch.tensor([[ATTACK, 0, 0, 9]])
    assert policy.action_log_prob(log_probs, attack).item() == pytest.approx(math.log(1 / 2) + math.log(1 / 4), rel=1e-5)


def test_gae_matches_a_case_worked_by_hand():
    # One row, three steps, the episode cut by the second step.
    #   step 2: delta = 3 + 0.5 * 2 - 1.5 = 2.5                  advantage 2.5
    #   step 1: delta = 2 + 0.5 * 4 - 1.0 = 3.0  (cut value 4)   advantage 3.0, nothing carried across the cut
    #   step 0: delta = 1 + 0.5 * 1.0 - 0.5 = 1.0                advantage 1.0 + 0.5 * 0.5 * 3.0 = 1.75
    reward = torch.tensor([[1.0], [2.0], [3.0]])
    value = torch.tensor([[0.5], [1.0], [1.5]])
    ended = torch.tensor([[False], [True], [False]])
    cut_value = torch.tensor([[0.0], [4.0], [0.0]])
    never = torch.zeros_like(ended)
    advantage, returns = ppo.gae(reward, value, ended, never, cut_value, torch.tensor([2.0]), gamma=0.5, lam=0.5)
    assert advantage.squeeze(1).tolist() == pytest.approx([1.75, 3.0, 2.5])
    assert returns.squeeze(1).tolist() == pytest.approx([2.25, 4.0, 4.0])

    # The same episode with a terminal end: the cut value of 4 is worth nothing.
    #   step 1: delta = 2 + 0 - 1.0 = 1.0                        advantage 1.0
    #   step 0: delta = 1.0 as before                            advantage 1.0 + 0.5 * 0.5 * 1.0 = 1.25
    advantage, returns = ppo.gae(reward, value, ended, ended, cut_value, torch.tensor([2.0]), gamma=0.5, lam=0.5)
    assert advantage.squeeze(1).tolist() == pytest.approx([1.25, 1.0, 2.5])
    assert returns.squeeze(1).tolist() == pytest.approx([1.75, 2.0, 4.0])


@pytest.mark.parametrize("terminal", (False, True))
def test_a_time_limit_is_a_truncation_unless_the_run_says_it_is_terminal(tmp_path, terminal):
    trainer = train.Trainer(tiny(tmp_path, time_limit_is_terminal=True) if terminal else tiny(tmp_path))
    rollout, _, _ = trainer.collector.collect(16, trainer.normalizer)
    assert bool(rollout.ended.any())
    assert torch.equal(rollout.terminal, rollout.ended if terminal else torch.zeros_like(rollout.ended))
    assert bool((rollout.cut_value[rollout.ended] != 0).any()), "the critic's value at the end is reported in both cases"


def test_the_half_life_is_in_seconds_of_game_time():
    assert ppo.gamma_from_half_life(30, 1.0) == pytest.approx(0.5)
    steps_per_minute = 60 * 30 / 4
    assert ppo.gamma_from_half_life(4, 60.0) ** steps_per_minute == pytest.approx(0.5)
    assert ppo.gamma_from_half_life(8, 60.0) ** (steps_per_minute / 2) == pytest.approx(0.5)


def test_the_return_normalizer_tracks_mean_and_variance_across_updates():
    normalizer = ppo.ReturnNormalizer()
    normalizer.update(torch.tensor([1.0, 2.0, 3.0]))
    normalizer.update(torch.tensor([4.0, 5.0, 6.0, 7.0, 8.0]))
    assert normalizer.mean == pytest.approx(4.5)
    assert normalizer.var == pytest.approx(5.25)


def test_the_update_runs_the_networks_from_the_hidden_states_the_collector_used(tmp_path):
    trainer = train.Trainer(tiny(tmp_path))
    rollout, _, _ = trainer.collector.collect(24, trainer.normalizer)
    assert int(rollout.ended.sum()) >= 4
    assert bool((rollout.cut_value[~rollout.ended] == 0).all())

    def recomputed(resets):
        logits, _ = trainer.actor(rollout.obs, rollout.actor_h0, resets)
        return policy.action_log_prob(policy.head_log_probs(logits, rollout.mask), rollout.actions)

    with torch.no_grad():
        # The update must clear a row's memory exactly where the collector did, at each cut.
        assert torch.allclose(recomputed(rollout.resets()), rollout.log_prob, atol=1.0e-5)
        assert not torch.allclose(recomputed(torch.zeros_like(rollout.reward)), rollout.log_prob, atol=1.0e-5)


def test_two_tiny_iterations_give_finite_numbers_and_exact_counters(tmp_path):
    trainer = train.Trainer(tiny(tmp_path))
    lines = train.run(trainer, tmp_path, log=lambda text: None)

    assert [line["iteration"] for line in lines] == [1, 2]
    last = lines[-1]
    # 4 games, 1 of them against a controller: 7 agents. 2 iterations of 8 steps of 4 ticks.
    assert last["environment_steps"] == 2 * 8 * 4
    assert last["agent_transitions"] == 2 * 8 * 7
    assert last["simulation_ticks"] == 2 * 8 * 4 * 4
    assert last["game_time_s"] == pytest.approx(2 * 8 * 4 * 4 / 30)
    # The trainer staggers first episodes, so a game's first cut comes within its first ten
    # steps and every later one ten steps after. In 16 steps each of the 4 games is cut once
    # or twice, and never by a failure.
    ends = [line["episode_ends"] for line in lines]
    cuts = ends[0]["TRUNCATED"] + ends[1]["TRUNCATED"]
    assert 4 <= cuts <= 8
    assert all(line_ends["FAILED"] == 0 and line_ends["REFUSED"] == 0 for line_ends in ends)
    # Only episodes of the full ten steps are averaged, and a game has at most one in 16 steps.
    averaged = sum(line["episodes"][kind]["episodes"] for line in lines for kind in ("self_play", "controller"))
    assert 1 <= averaged <= 4
    last = next(line for line in reversed(lines) if line["episodes"]["self_play"]["episodes"] > 0)
    assert {"gold", "creep_score", "deaths", "opportunity_rate", "opportunity_share", "capture", "missed_in_range", "empty_episodes",
            "overflow_minions", "overflow_projectiles", "orders_issued", "masked_rate", "stale_rate"} <= set(last["episodes"]["self_play"]["seat1"])
    assert last["episodes"]["self_play"]["seat0"]["masked_rate"] == 0
    assert last["episodes"]["self_play"]["seat0"]["game_time_s"] == pytest.approx(last["episodes"]["self_play"]["episodes"] * 40 / 30)
    assert last["gae_lambda"] == pytest.approx(0.95) and last["rollout_game_time_s"] == pytest.approx(8 * 4 / 30)
    # Nobody earns gold in the first seconds of a game, and the policy plays seat 1 only in self-play.
    assert last["reward_sparsity"]["self_play"] == {f"seat{seat}": {"own_gold_rate": 0.0, "reward_rate": 0.0} for seat in (0, 1)}
    assert last["reward_sparsity"]["controller"] == {"seat0": {"own_gold_rate": 0.0, "reward_rate": 0.0}, "seat1": {"own_gold_rate": 0.0}}
    for line in lines:
        for key in ("policy_loss", "value_loss", "approx_kl", "clip_fraction", "entropy", "explained_variance"):
            assert math.isfinite(line[key]), key
        assert all(math.isfinite(x) for x in line["entropy_per_head"].values())
        assert set(line["wall_s"]) == {"environment", "inference", "update", "total"}
    assert all(torch.isfinite(p).all() for p in parameters(trainer))

    written = [json.loads(text) for text in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert written == lines


def test_the_same_seed_gives_identical_parameters(tmp_path):
    def trained(seed, name):
        trainer = train.Trainer(tiny(tmp_path / name, seed=seed))
        train.run(trainer, tmp_path / name, log=lambda text: None)
        return parameters(trainer)

    first = trained(5, "a")
    assert same(first, trained(5, "b"))
    assert not same(first, trained(6, "c"))


def test_a_resumed_run_continues_exactly_as_the_unbroken_one(tmp_path, rules):
    book = write_book(tmp_path / "waves.book", rules, (1500, 2400, 3300))
    settings = dict(start_book=book, controllers_timed=True)
    unbroken = train.Trainer(tiny(tmp_path / "a", iterations=4, **settings))
    unbroken_lines = train.run(unbroken, tmp_path / "a", **QUIET)

    first_lines = train.run(train.Trainer(tiny(tmp_path / "b", iterations=2, **settings)), tmp_path / "b", **QUIET)
    resumed = train.Trainer.resume(tmp_path / "b" / "checkpoint.pt")
    assert resumed.iteration == 2
    resumed.cfg.iterations = 4
    lines = train.run(resumed, tmp_path / "b", **QUIET)

    assert [line["iteration"] for line in lines] == [3, 4]
    assert same(parameters(unbroken), parameters(resumed))
    assert without_wall_clock(first_lines + lines) == without_wall_clock(unbroken_lines)
    assert resumed.counters == unbroken.counters
    assert resumed.normalizer.state() == unbroken.normalizer.state()
    assert resumed.env.snapshot() == unbroken.env.snapshot()
    assert torch.equal(resumed.collector.actor_h, unbroken.collector.actor_h)
    assert torch.equal(resumed.collector.critic_h, unbroken.collector.critic_h)


def test_saving_does_not_change_the_run(tmp_path):
    never = train.Trainer(tiny(tmp_path / "a", iterations=4))
    never_lines = train.run(never, tmp_path / "a", **QUIET)
    always = train.Trainer(tiny(tmp_path / "b", iterations=4, checkpoint_every=1))
    always_lines = train.run(always, tmp_path / "b", **QUIET)

    assert same(parameters(never), parameters(always))
    assert without_wall_clock(never_lines) == without_wall_clock(always_lines)
    assert never.env.snapshot() == always.env.snapshot()


def test_the_games_keep_their_age_across_a_checkpoint(tmp_path):
    # An episode is 10 environment steps and an iteration is 8, so every whole episode spans a checkpoint.
    trainer = train.Trainer(tiny(tmp_path, iterations=4, checkpoint_every=1))
    lines = train.run(trainer, tmp_path, **QUIET)
    whole = [line["episodes"][kind] for line in lines for kind in ("self_play", "controller") if line["episodes"][kind]["episodes"]]
    # After its staggered first cut, each of the 4 games finishes 2 or 3 whole episodes in 32 steps.
    assert 8 <= sum(report["episodes"] for report in whole) <= 12
    for report in whole:
        assert report["seat0"]["game_time_s"] == pytest.approx(report["episodes"] * 40 / 30), "each is reported with its full length"

    ticks = diagnostics.FIELD["ticks"]
    resumed = train.Trainer.resume(tmp_path / "checkpoint.pt")
    assert np.array_equal(resumed.env.info, trainer.env.info)
    assert (resumed.env.info[:, 0, ticks] > 0).any(), "the resumed games are part-way through their episodes"
    assert [resumed.env.tick(g) for g in range(4)] == [trainer.env.tick(g) for g in range(4)]


def test_a_checkpoint_whose_games_do_not_fit_is_refused(tmp_path, rules):
    book = write_book(tmp_path / "waves.book", rules, (1500, 2400, 3300))
    train.run(train.Trainer(tiny(tmp_path / "plain", iterations=1)), tmp_path / "plain", **QUIET)
    train.run(train.Trainer(tiny(tmp_path / "book", iterations=1, start_book=book)), tmp_path / "book", **QUIET)
    plain = checkpoint.load(tmp_path / "plain" / "checkpoint.pt", rules)

    with pytest.raises(checkpoint.CheckpointMismatch, match="number of games"):
        train.Trainer(tiny(tmp_path / "other", games=8)).load(plain)
    with pytest.raises(checkpoint.CheckpointMismatch, match="start book"):
        train.Trainer(tiny(tmp_path / "other", start_book=book)).load(plain)
    with pytest.raises(checkpoint.CheckpointMismatch, match="do not fit"):
        train.Trainer(tiny(tmp_path / "other", episode_ticks=80)).load(plain)

    other_book = write_book(tmp_path / "other.book", rules, (1500, 2400, 3301))
    with pytest.raises(checkpoint.CheckpointMismatch, match="start book"):
        train.Trainer.resume(tmp_path / "book" / "checkpoint.pt", start_book=other_book)
    moved = write_book(tmp_path / "moved.book", rules, (1500, 2400, 3300))
    assert train.Trainer.resume(tmp_path / "book" / "checkpoint.pt", start_book=moved).iteration == 1


def test_a_checkpoint_of_the_format_without_games_is_refused(tmp_path, rules):
    train.run(train.Trainer(tiny(tmp_path, iterations=1)), tmp_path, **QUIET)
    path = tmp_path / "checkpoint.pt"
    record = torch.load(path, weights_only=True)
    assert record["games"].dtype == torch.uint8
    old = {key: value for key, value in record.items() if key not in ("games", "actor_h", "critic_h")}
    old["format"] = 1
    torch.save(old, path)
    with pytest.raises(checkpoint.CheckpointMismatch, match="format 1"):
        train.Trainer.resume(path)
    with pytest.raises(checkpoint.CheckpointMismatch, match="format 1"):
        checkpoint.saved_config(path)


def test_the_trace_decay_fades_equally_fast_in_game_time_at_every_interval():
    assert ppo.lambda_for_interval(4, 0.95) == 0.95
    for interval in (1, 2, 8):
        per_reference_step = ppo.lambda_for_interval(interval, 0.95) ** (4 / interval)
        assert per_reference_step == pytest.approx(0.95)
    # The values of docs/v2/f0_pilots.md section 8.2.
    assert ppo.lambda_for_interval(1, 0.95) == pytest.approx(0.98726, abs=5e-6)
    assert ppo.lambda_for_interval(2, 0.95) == pytest.approx(0.97468, abs=5e-6)


def test_the_update_uses_the_converted_trace_decay(tmp_path):
    def gae_lambda_of(interval):
        trainer = train.Trainer(tiny(tmp_path, decision_interval=interval, iterations=1))
        return trainer.iterate()["gae_lambda"]

    assert gae_lambda_of(4) == pytest.approx(0.95)
    assert gae_lambda_of(1) == pytest.approx(0.95 ** 0.25)


def test_the_diagnostics_are_the_ratios_the_pilot_plan_defines():
    names = lanesim.info_fields()

    def episode(**values):
        return [values.get(name, 0) for name in names]

    # Two episodes of one minute each at a decision every 4 ticks: 450 steps, 451 views.
    info = np.array([
        episode(ticks=1800, gold=42, creep_score=2, enemy_minion_deaths=10, enemy_minion_deaths_in_range=4, orders_accepted=6,
                masked_orders=1, stale_orders=1, views_with_dropped_minions=11),
        episode(ticks=1800, enemy_minion_deaths=6, enemy_minion_deaths_in_range=4, orders_accepted=10, stale_orders=2),
    ], dtype=np.float32)
    got = diagnostics.diagnose(info, decision_interval=4, with_se=True)

    assert got["episodes"] == 2 and got["game_time_s"] == 120
    assert got["opportunity_rate"] == pytest.approx(4.0)       # 8 deaths in range in 2 minutes
    assert got["opportunity_share"] == pytest.approx(8 / 16)
    assert got["capture"] == pytest.approx(2 / 8)
    assert got["missed_in_range"] == pytest.approx(3.0)        # (4 - 2) and (4 - 0), per episode
    assert got["empty_episodes"] == pytest.approx(0.5)
    assert got["overflow_minions"] == pytest.approx(11 / 902)
    assert got["overflow_projectiles"] == 0
    assert got["orders_issued"] == pytest.approx(10.0)         # 8 and 12
    assert got["masked_rate"] == pytest.approx(1 / 20)
    assert got["stale_rate"] == pytest.approx(3 / 20)
    # Capture is 0.5 in one episode and 0 in the other, with equal weights: the error of their mean.
    assert got["capture_se"] == pytest.approx(0.25)
    assert got["gold_se"] == pytest.approx(21.0)

    nothing = diagnostics.diagnose(np.array([episode(ticks=1800)], dtype=np.float32), decision_interval=4, with_se=True)
    assert nothing["capture"] is None and nothing["stale_rate"] is None and nothing["opportunity_share"] is None
    assert nothing["opportunity_rate"] == 0 and nothing["gold_se"] is None


def test_a_start_book_is_read_back_as_written_and_refused_under_another_ruleset(tmp_path, rules, ruleset_text):
    path = write_book(tmp_path / "waves.book", rules, (900, 1500), split="held_out_final")
    book = start_book.read(path, rules)
    assert (book.name, book.split, book.table, book.about) == ("waves", "held_out_final", [{"tick": 900}, {"tick": 1500}], {"made_by": "test"})
    assert len(book) == 2
    game = lanesim.Game(rules)
    game.restore(book.snapshots[1])
    assert game.tick == 1500

    other = lanesim.Ruleset.parse(with_value(ruleset_text, "minion.move_speed", 400))
    with pytest.raises(start_book.BookMismatch, match="ruleset hash"):
        start_book.read(path, other)
    damaged = bytearray((tmp_path / "waves.book").read_bytes())
    damaged[:7] = b"ANOTHER"
    (tmp_path / "not.book").write_bytes(damaged)
    with pytest.raises(start_book.BookMismatch, match="not a start book"):
        start_book.read(tmp_path / "not.book", rules)
    with pytest.raises(ValueError, match="split"):
        start_book.write(tmp_path / "bad.book", start_book.StartBook("bad", "test", book.table, book.snapshots), rules)


def test_timed_controllers_play_another_game_than_untimed_ones(tmp_path, rules):
    book = write_book(tmp_path / "waves.book", rules, (2400,))

    def digests(timed):
        cfg = tiny(tmp_path, games=2, controller_share=1.0, controllers=("LAST_HITTER",), controllers_timed=timed,
                   start_book=book, episode_ticks=6000, rollout=150, iterations=1)
        trainer = train.Trainer(cfg)
        trainer.iterate()
        return [trainer.env.digest(g) for g in range(2)]

    assert digests(False) != digests(True)


def test_an_evaluation_plays_every_start_of_a_book_once_and_measures_the_baselines(tmp_path, rules):
    book = write_book(tmp_path / "held_out.book", rules, (2400, 2700, 3000, 3300, 3600), split="held_out_final")
    train.run(train.Trainer(tiny(tmp_path / "run", iterations=1)), tmp_path / "run", **QUIET)
    cfg = checkpoint.saved_config(tmp_path / "run" / "checkpoint.pt")
    cfg.episode_ticks = 900

    env = evaluate.build_env(rules, cfg, start_book.read(book, rules), None, seed=3, threads=1)
    played = evaluate.play(env, evaluate.ContinuePlayer(), 900, "LAST_HITTER", timed=True)
    assert sorted(played.final[:, 0, diagnostics.FIELD["start_index"]].tolist()) == [0, 1, 2, 3, 4]
    assert (played.ends == int(lanesim.EpisodeEnd.TRUNCATED)).all() and (played.final[:, :, diagnostics.FIELD["ticks"]] == 900).all()
    # A last hit pays at one step, so a seat's gold changes in as many steps as it has last hits, or fewer when two land together.
    assert (played.gold_steps[:, 0] == 0).all() and (played.gold_steps[:, 1] > 0).any()
    assert (played.gold_steps[:, 1] <= played.final[:, 1, diagnostics.FIELD["creep_score"]]).all()

    # Both champions of this book's starts are at the wave, so it can stand in for its own mirror book.
    rows = evaluate.evaluate(tmp_path / "run" / "checkpoint.pt", cfg, book, controllers=("LAST_HITTER",), mirror_book_path=book)
    assert [(row["player"], row["seat"], row["timed"]) for row in rows] == [
        (player, seat, timed) for timed in (False, True)
        for player, seat in (("sampled", 0), ("greedy", 0), ("uniform_random", 0), ("always_continue", 0), ("controller", 1))]
    assert all(row["games"] == 5 and row["book"] == "held_out" for row in rows)
    by = {(row["player"], row["timed"]): row for row in rows}
    idle = by["always_continue", False]
    assert idle["gold"] == 0 and idle["empty_episodes"] == 1 and idle["orders_issued"] == 0 and idle["masked_rate"] is None
    assert idle["own_gold_rate"] == 0 and 0 < by["controller", False]["own_gold_rate"] < 1
    assert by["controller", False]["gold_lead_per_10_min"] == -idle["gold_lead_per_10_min"], "one game, read from each seat"
    for timed in (False, True):
        farmer = by["controller", timed]
        assert farmer["creep_score"] > 0 and farmer["capture"] > 0 and farmer["opportunity_rate"] > 0
        assert farmer["creep_score_se"] is not None and farmer["gold_lead_per_10_min"] > 0
    assert by["controller", False]["stale_rate"] == 0, "an untimed controller decides from the present game"

    only_baselines = evaluate.evaluate(None, cfg, book, controllers=("STILL",), timings=(False,))
    assert [row["player"] for row in only_baselines] == ["uniform_random", "always_continue"], "no mirror book, no controller row"
    cfg.episode_ticks = 40
    from_the_start = evaluate.evaluate(None, cfg, None, games=2, controllers=("STILL",), timings=(False,))
    assert [row["player"] for row in from_the_start] == ["uniform_random", "always_continue", "controller"]


def test_the_early_stopping_rule():
    assert train.stop_reason([(100, 0.96), (200, 0.97)], 0.95) == "passed"
    assert train.stop_reason([(100, 0.96), (200, 0.90), (300, 0.96)], 0.95) is None, "two in a row are needed"
    assert train.stop_reason([(100, 0.96)], 0.95) is None
    assert train.stop_reason([(100, 0.96), (200, 0.97)], 0.0) is None, "no pass line, no early stop"
    assert train.stop_reason([(250, 0.50), (500, 0.51), (550, 0.52)], 0.95) is None, "a flat score stops nothing"


def test_a_flat_greedy_score_before_a_jump_does_not_stop_the_run():
    # The greedy scores of the P1a smoke run of 2026-12-28, an evaluation every 8,192 agent transitions.
    recorded = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
    history = [(8192 * (i + 1), score) for i, score in enumerate(recorded)]
    stops = [train.stop_reason(history[:count], 0.95) for count in range(1, len(history) + 1)]
    assert stops == [None, None, None, None, None, None, "passed"]
    # With a budget of 80,000 the plateau reading is true at 40,960, one evaluation before the jump.
    readings = [train.plateau(history[:count], 80_000, 0.95) for count in range(1, len(history) + 1)]
    assert readings == [False, False, False, False, True, False, False]


def test_the_plateau_reading():
    budget_transitions = 1000
    flat = [(250, 0.50), (500, 0.51), (550, 0.52)]
    assert train.plateau(flat, budget_transitions, 0.95), "0.02 gained since the evaluation a quarter of the budget before"
    assert not train.plateau(flat[:2], budget_transitions, 0.95), "not yet past the middle of the budget"
    assert not train.plateau([(250, 0.40), (500, 0.51), (550, 0.52)], budget_transitions, 0.95), "still improving"
    assert not train.plateau([(400, 0.50), (550, 0.50)], budget_transitions, 0.95), "no evaluation a quarter of the budget before"
    assert not train.plateau(flat, budget_transitions, 0.0), "no pass line, no reading"
    assert not train.plateau(flat, budget_transitions, 0.95, least_gain=0.01), "0.02 is above the gain asked for"


def test_the_learning_curve_is_written_and_does_not_change_the_run(tmp_path, rules):
    held_out = write_book(tmp_path / "held_out.book", rules, (2400, 3000, 3600), split="held_out_stopping")
    plain = train.Trainer(tiny(tmp_path / "a", iterations=4))
    plain_lines = train.run(plain, tmp_path / "a", **QUIET)
    watched = train.Trainer(tiny(tmp_path / "b", iterations=4, eval_every=2, eval_book=held_out, eval_controllers=("STILL",)))
    watched_lines = train.run(watched, tmp_path / "b", **QUIET)

    assert same(parameters(plain), parameters(watched))
    assert without_wall_clock(plain_lines) == without_wall_clock(watched_lines)
    points = [json.loads(text) for text in (tmp_path / "b" / "evaluation.jsonl").read_text().splitlines()]
    assert [point["iteration"] for point in points] == [2, 4]
    for point, line in zip(points, watched_lines[1::2]):
        assert (point["agent_transitions"], point["game_time_s"], point["wall_s"]) == (line["agent_transitions"], line["game_time_s"], line["wall_total_s"])
        assert point["sampled"]["games"] == point["greedy"]["games"] == 3
        assert point["score_name"] == "gold_share" and point["score"] == 1.0 - point["greedy"]["empty_episodes"]
        assert point["stopped"] is None and point["plateau"] is False


def test_the_learning_curve_against_several_controllers_scores_the_lowest(tmp_path, rules):
    held_out = write_book(tmp_path / "held_out.book", rules, (2400, 3000), split="held_out_stopping")
    controllers = ("STILL", "LAST_HITTER")
    trainer = train.Trainer(tiny(tmp_path / "run", eval_every=2, eval_book=held_out, eval_controllers=controllers, pass_score="lead_low"))
    point = train.LearningCurve(trainer).line()
    rows = [point["by_controller"][name]["greedy"] for name in controllers]
    assert [row["games"] for row in rows] == [2, 2] and point["greedy"]["games"] == 4
    assert point["score"] == min(row["gold_lead_per_10_min"] - 1.96 * row["gold_lead_per_10_min_se"] for row in rows)
    one = train.Trainer(tiny(tmp_path / "one", eval_every=2, eval_book=held_out, eval_controllers=("LAST_HITTER",)))
    assert train.planned_evaluation_transitions(trainer.cfg) == 2 * train.planned_evaluation_transitions(one.cfg)


def test_a_run_that_stops_improving_runs_to_its_budget_and_says_so(tmp_path):
    # Nobody earns gold in the first seconds of a game, so the score stays 0 below a pass line of 1.
    trainer = train.Trainer(tiny(tmp_path, iterations=8, eval_every=1, pass_line=1.0))
    lines = train.run(trainer, tmp_path, **QUIET)
    assert [line["iteration"] for line in lines] == [1, 2, 3, 4, 5, 6, 7, 8]
    points = [json.loads(text) for text in (tmp_path / "evaluation.jsonl").read_text().splitlines()]
    assert [point["stopped"] for point in points] == [None] * 8
    # Past the middle of the budget, with an evaluation a quarter of the budget before: from iteration 5.
    assert [point["plateau"] for point in points] == [False, False, False, False, True, True, True, True]


def test_a_run_that_meets_the_pass_line_twice_in_a_row_is_stopped_early_with_a_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setitem(evaluate.SCORES, "met_from_the_third", lambda row: 1.0 if trainer.iteration >= 3 else 0.0)
    trainer = train.Trainer(tiny(tmp_path, iterations=8, eval_every=1, pass_score="met_from_the_third", pass_line=1.0))
    lines = train.run(trainer, tmp_path, **QUIET)
    assert [line["iteration"] for line in lines] == [1, 2, 3, 4]
    points = [json.loads(text) for text in (tmp_path / "evaluation.jsonl").read_text().splitlines()]
    assert [point["stopped"] for point in points] == [None, None, None, "passed"]
    assert train.Trainer.resume(tmp_path / "checkpoint.pt").iteration == 4


def test_a_run_pauses_once_at_its_first_plateau_and_goes_on_when_resumed(tmp_path):
    out = tmp_path / "run"
    train.run(train.Trainer(tiny(out, iterations=8, eval_every=1, pass_line=0.5, pause_on_plateau=True)), out, **QUIET)
    points = [json.loads(line) for line in (out / "evaluation.jsonl").read_text().splitlines()]
    assert [point["stopped"] for point in points] == [None] * 4 + ["plateau"]
    train.run(train.Trainer.resume(out / "checkpoint.pt"), out, **QUIET)
    points = [json.loads(line) for line in (out / "evaluation.jsonl").read_text().splitlines()]
    assert len(points) == 8 and [point["stopped"] for point in points[5:]] == [None] * 3
    assert len(list((out / "actors").iterdir())) == 8, "the actor of every evaluation is kept"


def test_a_run_ends_inside_its_time_limit_with_an_evaluation_and_a_checkpoint(tmp_path):
    out = tmp_path / "run"
    train.run(train.Trainer(tiny(out, iterations=100_000, eval_every=1000, max_minutes=0.05)), out, **QUIET)
    points = [json.loads(line) for line in (out / "evaluation.jsonl").read_text().splitlines()]
    assert points[-1]["stopped"] == "time" and points[-1]["run_s"] <= 3.0
    resumed = train.Trainer.resume(out / "checkpoint.pt")
    assert resumed.iteration == points[-1]["iteration"] and resumed.run_s == points[-1]["run_s"]


def test_a_new_run_refuses_a_folder_that_holds_an_earlier_run(tmp_path, capsys):
    train.run(train.Trainer(tiny(tmp_path / "run", iterations=1, eval_every=1)), tmp_path / "run", **QUIET)
    before = {name: (tmp_path / "run" / name).read_bytes() for name in train.RUN_FILES}

    with pytest.raises(train.RunFolderInUse, match="already holds a run"):
        train.run(train.Trainer(tiny(tmp_path / "run", iterations=1, eval_every=1)), tmp_path / "run", **QUIET)
    for name in train.RUN_FILES:
        only_this = tmp_path / name.split(".")[0]
        only_this.mkdir()
        (only_this / name).write_bytes(before[name])
        with pytest.raises(train.RunFolderInUse, match=name):
            train.claim_folder(only_this, 0)

    small = ["--ruleset", str(RULESET_PATH), "--games", "2", "--rollout", "4", "--width", "8", "--iterations", "1"]
    assert train.main(["--out", str(tmp_path / "run"), *small]) == 2
    assert "--resume" in capsys.readouterr().err
    assert {name: (tmp_path / "run" / name).read_bytes() for name in train.RUN_FILES} == before


def test_a_run_can_begin_from_a_saved_actor_and_teach_the_critic_first(tmp_path):
    saved = policy.Actor(16)
    torch.save(saved.state_dict(), tmp_path / "actor.pt")
    out = tmp_path / "run"
    trainer = train.Trainer(tiny(out, iterations=1, init_actor=str(tmp_path / "actor.pt"), critic_warmup=1))
    critic = [p.detach().clone() for p in trainer.critic.parameters()]
    train.run(trainer, out, **QUIET)
    assert same(list(trainer.actor.parameters()), list(saved.parameters()))
    assert not same(list(trainer.critic.parameters()), critic)
    # A resumed run has its own actor and does not read the file again.
    (tmp_path / "actor.pt").unlink()
    resumed = train.Trainer.resume(out / "checkpoint.pt")
    resumed.cfg.iterations = 2
    train.run(resumed, out, **QUIET)
    assert not same(list(resumed.actor.parameters()), list(saved.parameters()))


def test_a_run_resumed_from_an_older_checkpoint_writes_no_iteration_twice(tmp_path):
    settings = dict(eval_every=1, pass_score="gold")
    unbroken_lines = train.run(train.Trainer(tiny(tmp_path / "a", iterations=4, **settings)), tmp_path / "a", **QUIET)

    out = tmp_path / "b"
    train.run(train.Trainer(tiny(out, iterations=2, **settings)), out, **QUIET)
    at_two = (out / "checkpoint.pt").read_bytes()
    for _ in range(2):
        # The run goes on to iteration 4 and is then thrown back to its checkpoint at 2, as after a crash.
        resumed = train.Trainer.resume(out / "checkpoint.pt")
        resumed.cfg.iterations = 4
        train.run(resumed, out, **QUIET)
        (out / "checkpoint.pt").write_bytes(at_two)

    resumed = train.Trainer.resume(out / "checkpoint.pt")
    resumed.cfg.iterations = 4
    train.run(resumed, out, **QUIET)
    metrics = [json.loads(text) for text in (out / "metrics.jsonl").read_text().splitlines()]
    points = [json.loads(text) for text in (out / "evaluation.jsonl").read_text().splitlines()]
    assert [line["iteration"] for line in metrics] == [1, 2, 3, 4]
    assert [point["iteration"] for point in points] == [1, 2, 3, 4]
    assert without_wall_clock(metrics) == without_wall_clock(unbroken_lines)
    unbroken_points = [json.loads(text) for text in (tmp_path / "a" / "evaluation.jsonl").read_text().splitlines()]
    assert [point["greedy"] for point in points] == [point["greedy"] for point in unbroken_points]


def test_a_book_is_taken_only_for_the_use_it_was_built_for(tmp_path, rules, capsys):
    ticks = (2400, 3000, 3600)
    training = write_book(tmp_path / "training.book", rules, ticks)
    stopping = write_book(tmp_path / "stopping.book", rules, (2500, 3100), split="held_out_stopping")
    final = write_book(tmp_path / "final.book", rules, (2600, 3200), split="held_out_final")
    # The training starts again, under another name and another split.
    copy_as_stopping = write_book(tmp_path / "copy_stopping.book", rules, ticks, split="held_out_stopping")
    copy_as_final = write_book(tmp_path / "copy_final.book", rules, ticks, split="held_out_final")
    stopping_as_final = write_book(tmp_path / "stopping_final.book", rules, (2500, 3100), split="held_out_final")

    def trainer(**books):
        return train.Trainer(tiny(tmp_path / "x", iterations=1, eval_every=1, **books))

    with pytest.raises(start_book.WrongSplit, match="training"):
        trainer(start_book=stopping)
    with pytest.raises(start_book.WrongSplit, match="held_out_stopping"):
        trainer(start_book=training, eval_book=final)
    with pytest.raises(start_book.WrongSplit, match="held_out_stopping"):
        trainer(start_book=training, eval_book=training)
    with pytest.raises(start_book.WrongSplit, match="same starts as the run's training book"):
        trainer(start_book=training, eval_book=copy_as_stopping)

    train.run(trainer(start_book=training, eval_book=stopping), tmp_path / "run", **QUIET)
    saved = tmp_path / "run" / "checkpoint.pt"
    cfg = checkpoint.saved_config(saved)
    only = dict(controllers=("STILL",), timings=(False,), baselines=False)
    assert len(evaluate.evaluate(saved, cfg, final, **only)) == 2
    for book, reason in ((training, "held_out_final"), (stopping, "held_out_final"), (copy_as_final, "run's training book"),
                         (stopping_as_final, "run's stopping book")):
        with pytest.raises(start_book.WrongSplit, match=reason):
            evaluate.evaluate(saved, cfg, book, **only)
        assert len(evaluate.evaluate(saved, cfg, book, any_book=True, **only)) == 2
        assert len(evaluate.evaluate(None, cfg, book, controllers=("STILL",), timings=(False,))) == 2, "the baselines may be measured on any book"

    command = ["--checkpoint", str(saved), "--controllers", "STILL", "--timing", "untimed", "--no-baselines"]
    assert evaluate.main([*command, "--book", copy_as_final]) == 2
    assert "training book" in capsys.readouterr().err
    assert evaluate.main([*command, "--book", copy_as_final, "--any-book"]) == 0
    assert train.main(["--out", str(tmp_path / "refused"), "--ruleset", str(RULESET_PATH), "--games", "2", "--rollout", "4", "--episode-ticks", "40",
                       "--start-book", final]) == 2
    assert "'training'" in capsys.readouterr().err


def test_a_checkpoint_from_another_ruleset_is_refused(tmp_path, ruleset_text):
    train.run(train.Trainer(tiny(tmp_path, iterations=1)), tmp_path, log=lambda text: None)
    other = tmp_path / "other.toml"
    other.write_bytes(with_value(ruleset_text, "minion.move_speed", 400).encode("utf-8"))

    with pytest.raises(checkpoint.CheckpointMismatch, match="ruleset hash"):
        train.Trainer.resume(tmp_path / "checkpoint.pt", ruleset=str(other))
    assert train.Trainer.resume(tmp_path / "checkpoint.pt").iteration == 1


def test_a_checkpoint_from_another_layout_or_engine_is_refused(tmp_path, rules, monkeypatch):
    train.run(train.Trainer(tiny(tmp_path, iterations=1)), tmp_path, log=lambda text: None)
    path = tmp_path / "checkpoint.pt"
    record = checkpoint.load(path, rules)
    assert record["trained_under"]["ruleset_hash"] == rules.hash.hex()
    assert record["trained_under"]["mechanics_version"] == lanesim.MECHANICS_VERSION

    sections = lanesim.obs_sections()
    name, offset, rows, width, delayed = sections[-1]
    with monkeypatch.context() as patch:
        patch.setattr(lanesim, "obs_sections", lambda: [*sections[:-1], (name, offset, rows + 1, width, delayed)])
        with pytest.raises(checkpoint.CheckpointMismatch, match="observation layout"):
            checkpoint.load(path, rules)
    with monkeypatch.context() as patch:
        patch.setattr(lanesim, "HEAD_SIZES", (5, 32, 4, 18))
        with pytest.raises(checkpoint.CheckpointMismatch, match="action heads"):
            checkpoint.load(path, rules)
    with monkeypatch.context() as patch:
        patch.setattr(lanesim, "MECHANICS_VERSION", lanesim.MECHANICS_VERSION + 1)
        with pytest.raises(checkpoint.CheckpointMismatch, match="mechanics version"):
            checkpoint.load(path, rules)


def test_a_long_run_is_refused_without_the_owners_flag(tmp_path, capsys):
    # 100 self-play games are 200 agents: 10 iterations of 100 steps are exactly 200,000 agent transitions.
    at_the_limit = Config(games=100, controller_share=0.0, rollout=100, iterations=10)
    train.check_budget(at_the_limit, confirmed=False)
    over = Config(games=100, controller_share=0.0, rollout=100, iterations=11)
    with pytest.raises(budget.BudgetNotApproved):
        train.check_budget(over, confirmed=False)
    train.check_budget(over, confirmed=True)

    code = train.main(["--out", str(tmp_path / "run"), "--ruleset", str(RULESET_PATH), "--games", "64", "--rollout", "64", "--iterations", "100"])
    assert code != 0
    assert "--confirm-long-run" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_the_periodic_evaluations_count_toward_the_size_of_a_run(tmp_path, rules, capsys):
    # 12,800 agent transitions of training. One evaluation from 0:00 plays 32 ten-minute games twice: 288,000 more.
    cfg = Config(games=100, controller_share=0.0, rollout=64, iterations=1, eval_every=5)
    assert train.planned_training_transitions(cfg) == 12_800
    assert train.planned_evaluations(cfg) == 1
    assert train.planned_evaluation_transitions(cfg) == 2 * 32 * 4500
    assert train.planned_agent_transitions(cfg) == 12_800 + 288_000
    with pytest.raises(budget.BudgetNotApproved, match="12,800 of training and 288,000 in its 1 evaluation"):
        train.check_budget(cfg, confirmed=False)
    cfg.eval_every = 0
    train.check_budget(cfg, confirmed=False)

    # With a book, an evaluation plays one game per start: 3 starts of 10 steps, twice.
    book = write_book(tmp_path / "stopping.book", rules, (2400, 3000, 3600), split="held_out_stopping")
    with_book = tiny(tmp_path, iterations=7, eval_every=2, eval_book=book)
    assert train.planned_evaluations(with_book) == 4, "at iterations 2, 4 and 6, and at the last one"
    assert train.planned_evaluation_transitions(with_book) == 4 * 2 * 3 * 10
    assert [train.planned_evaluations(tiny(tmp_path, iterations=n, eval_every=2)) for n in (1, 2, 3, 4)] == [1, 1, 2, 2]

    code = train.main(["--out", str(tmp_path / "run"), "--ruleset", str(RULESET_PATH), "--games", "100", "--controller-share", "0",
                       "--iterations", "1", "--eval-every", "5"])
    assert code == 2 and "evaluation" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_a_long_evaluation_is_refused_without_the_owners_flag(tmp_path, capsys):
    # One controller, one timing, two baselines and the controller's own game: 3 plays of 32 games of 4,500 steps.
    command = ["--ruleset", str(RULESET_PATH), "--controllers", "STILL", "--timing", "untimed", "--out", str(tmp_path / "rows.json")]
    assert evaluate.main(command) == 2
    assert "432,000 agent transitions" in capsys.readouterr().err and not (tmp_path / "rows.json").exists()
    # 3 plays of 32 games of 520 steps are 49,920.
    assert evaluate.main([*command, "--episode-ticks", "2080"]) == 0
    assert len(json.loads((tmp_path / "rows.json").read_text())) == 3


def test_the_command_line_trains_and_resumes(tmp_path, capsys):
    out = str(tmp_path / "run")
    small = ["--ruleset", str(RULESET_PATH), "--games", "2", "--rollout", "4", "--width", "8", "--device", "cpu", "--seed", "0"]
    assert train.main(["--out", out, "--iterations", "1", *small]) == 0
    assert train.main(["--resume", out, "--iterations", "2"]) == 0
    lines = [json.loads(text) for text in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    assert [line["iteration"] for line in lines] == [1, 2]
    assert lines[-1]["agent_transitions"] == 2 * 4 * 4

    # A resumed run keeps its saved configuration, so an option that would change it is an error and not ignored.
    for option in (["--games", "4"], ["--learning-rate", "0.001"], ["--eval-every", "1"], ["--no-random-phases"], ["--out", out]):
        with pytest.raises(SystemExit):
            train.main(["--resume", out, "--iterations", "3", *option])
        assert option[0] in capsys.readouterr().err
    assert train.main(["--resume", out, "--iterations", "3", "--device", "cpu", "--ruleset", str(RULESET_PATH)]) == 0


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")


def gpu_config(out, **changes) -> Config:
    """The sizes at which the RTX 3060 was measured to repeat its runs bit for bit on 2026-12-28."""
    cfg = Config(ruleset=str(RULESET_PATH), out=str(out), device="cuda", games=64, rollout=32, iterations=2, episode_ticks=600)
    for name, value in changes.items():
        setattr(cfg, name, value)
    return cfg


@needs_cuda
def test_on_this_gpu_the_same_seed_gives_identical_parameters(tmp_path):
    def trained(name):
        trainer = train.Trainer(gpu_config(tmp_path / name))
        train.run(trainer, tmp_path / name, **QUIET)
        return parameters(trainer)

    assert same(trained("a"), trained("b"))


@needs_cuda
def test_on_this_gpu_a_resumed_run_continues_exactly_as_the_unbroken_one(tmp_path):
    unbroken = train.Trainer(gpu_config(tmp_path / "a"))
    train.run(unbroken, tmp_path / "a", **QUIET)
    train.run(train.Trainer(gpu_config(tmp_path / "b", iterations=1)), tmp_path / "b", **QUIET)
    resumed = train.Trainer.resume(tmp_path / "b" / "checkpoint.pt")
    resumed.cfg.iterations = 2
    train.run(resumed, tmp_path / "b", **QUIET)
    assert same(parameters(unbroken), parameters(resumed))


@pytest.mark.parametrize("layout", list(widen.LAYOUTS))
def test_a_widened_actor_plays_as_before_and_can_choose_the_new_verbs(layout):
    sections, verbs = widen.LAYOUTS[layout]
    generator = torch.Generator().manual_seed(3)
    inputs, choices = sum(rows * width for rows, width in sections.values()), verbs + DIRECTIONS + DISTANCES + UNITS
    actor = policy.Actor(8)
    old = {name: value.clone() for name, value in actor.state_dict().items()}
    old |= {"encoder.weight": torch.randn(8, inputs, generator=generator), "heads.weight": torch.randn(choices, 8, generator=generator),
            "heads.bias": torch.randn(choices, generator=generator)}
    actor.load_state_dict(widen.widen(old, layout, -3.0))

    obs = torch.rand(1, 1, lanesim.OBS_SIZE, generator=generator)
    logits, _ = actor(obs, torch.zeros(1, 8), torch.zeros(1, 1))
    seen = obs[..., widen.places_of(sections)]
    hidden = actor.gru(torch.relu(seen @ old["encoder.weight"].T + old["encoder.bias"]), torch.zeros(1, 1, 8))[0]
    expected = hidden @ old["heads.weight"].T + old["heads.bias"]
    kept = [*range(verbs), *range(VERBS, logits.shape[-1])]
    assert torch.allclose(logits[..., kept], expected, atol=1e-5)
    assert (logits[..., verbs:VERBS] == -3.0).all()
