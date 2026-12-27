"""The trainer in lanesim.rl, on the CPU with tiny sizes."""

import json
import math

import pytest

torch = pytest.importorskip("torch")

import lanesim  # noqa: E402
from conftest import RULESET_PATH, with_value  # noqa: E402
from lanesim.rl import checkpoint, policy, ppo, train  # noqa: E402
from lanesim.rl.ppo import Config  # noqa: E402

torch.set_num_threads(1)

VERBS, DIRECTIONS, DISTANCES, UNITS = lanesim.HEAD_SIZES
CONTINUE, MOVE, ATTACK = int(lanesim.Verb.CONTINUE), int(lanesim.Verb.MOVE), int(lanesim.Verb.ATTACK)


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


def test_sampling_never_picks_a_masked_choice():
    generator = torch.Generator().manual_seed(0)
    rows = 4000
    logits = torch.randn(rows, VERBS + DIRECTIONS + DISTANCES + UNITS, generator=generator)
    mask = (torch.rand(rows, lanesim.MASK_SIZE, generator=generator) < 0.3).to(torch.uint8)
    mask[:, CONTINUE] = 1
    no_unit = mask[:, VERBS:].sum(dim=1) == 0
    mask[no_unit, ATTACK] = 0
    assert no_unit.any() and (~no_unit).any()

    for greedy in (False, True):
        actions = policy.sample(policy.head_log_probs(logits, mask), generator, greedy=greedy)
        assert (mask.gather(1, actions[:, 0:1]) == 1).all()
        has_unit = ~no_unit
        assert (mask[has_unit, VERBS:].gather(1, actions[has_unit, 3:4]) == 1).all()
        assert (actions[:, 0] != ATTACK)[no_unit].all()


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
    logits = torch.zeros(5, VERBS + DIRECTIONS + DISTANCES + UNITS)
    mask = torch.ones(5, lanesim.MASK_SIZE, dtype=torch.uint8)
    log_probs = policy.head_log_probs(logits, mask)
    actions = torch.tensor([[verb, 3, 2, 7] for verb in range(VERBS)])

    expected = [-math.log(VERBS)] * VERBS
    expected[MOVE] -= math.log(DIRECTIONS) + math.log(DISTANCES)
    expected[ATTACK] -= math.log(UNITS)
    assert policy.action_log_prob(log_probs, actions).tolist() == pytest.approx(expected, rel=1e-5)

    action_entropy, _ = policy.entropy(log_probs)
    whole = math.log(VERBS) + (math.log(DIRECTIONS) + math.log(DISTANCES)) / VERBS + math.log(UNITS) / VERBS
    assert action_entropy.tolist() == pytest.approx([whole] * 5, rel=1e-5)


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
    advantage, returns = ppo.gae(reward, value, ended, cut_value, torch.tensor([2.0]), gamma=0.5, lam=0.5)
    assert advantage.squeeze(1).tolist() == pytest.approx([1.75, 3.0, 2.5])
    assert returns.squeeze(1).tolist() == pytest.approx([2.25, 4.0, 4.0])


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
    assert set(last["episodes"]["self_play"]["seat1"]) == {"gold", "creep_score", "deaths", "masked_orders", "stale_orders"}
    assert last["episodes"]["self_play"]["seat0"]["masked_orders"] == 0
    for line in lines:
        for key in ("policy_loss", "value_loss", "approx_kl", "clip_fraction", "entropy", "explained_variance"):
            assert math.isfinite(line[key]), key
        assert all(math.isfinite(x) for x in line["entropy_per_head"].values())
        assert set(line["wall_s"]) == {"environment", "inference", "update", "total"}
    assert all(torch.isfinite(p).all() for p in parameters(trainer))

    written = [json.loads(text) for text in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert written == lines


def test_the_same_seed_gives_identical_parameters(tmp_path):
    def trained(seed):
        trainer = train.Trainer(tiny(tmp_path / f"seed{seed}", seed=seed))
        train.run(trainer, tmp_path / f"seed{seed}", log=lambda text: None)
        return parameters(trainer)

    first = trained(5)
    assert same(first, trained(5))
    assert not same(first, trained(6))


def test_a_resumed_run_continues_exactly_as_the_unbroken_one(tmp_path):
    quiet = {"log": lambda text: None}
    unbroken = train.Trainer(tiny(tmp_path / "a", iterations=3, checkpoint_every=1))
    train.run(unbroken, tmp_path / "a", **quiet)

    train.run(train.Trainer(tiny(tmp_path / "b", iterations=1, checkpoint_every=1)), tmp_path / "b", **quiet)
    resumed = train.Trainer.resume(tmp_path / "b" / "checkpoint.pt")
    assert resumed.iteration == 1
    resumed.cfg.iterations = 3
    lines = train.run(resumed, tmp_path / "b", **quiet)

    assert [line["iteration"] for line in lines] == [2, 3]
    assert same(parameters(unbroken), parameters(resumed))
    assert resumed.counters == unbroken.counters
    assert resumed.normalizer.state() == unbroken.normalizer.state()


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
    with pytest.raises(train.BudgetNotApproved):
        train.check_budget(over, confirmed=False)

    code = train.main(["--out", str(tmp_path / "run"), "--ruleset", str(RULESET_PATH), "--games", "64", "--rollout", "64", "--iterations", "100"])
    assert code != 0
    assert "--confirm-long-run" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_the_command_line_trains_and_resumes(tmp_path):
    out = str(tmp_path / "run")
    small = ["--ruleset", str(RULESET_PATH), "--games", "2", "--rollout", "4", "--width", "8", "--device", "cpu", "--seed", "0"]
    assert train.main(["--out", out, "--iterations", "1", *small]) == 0
    assert train.main(["--resume", out, "--iterations", "2"]) == 0
    lines = [json.loads(text) for text in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    assert [line["iteration"] for line in lines] == [1, 2]
    assert lines[-1]["agent_transitions"] == 2 * 4 * 4
