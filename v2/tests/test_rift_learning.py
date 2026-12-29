"""The parts that the learning studies of the full map share (studies/rift_learning)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
V2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V2 / "studies" / "rift_learning"))

import belief  # noqa: E402
import foresight  # noqa: E402
import learner  # noqa: E402
import ledger  # noqa: E402
import objective  # noqa: E402
import scenes  # noqa: E402
import sequence  # noqa: E402

from lanesim import rift  # noqa: E402
from lanesim.rift.rewards import CHAMPION  # noqa: E402


def by_hand(reward, value, begins, discount, trace):
    """The advantage of every decision of one episode from its definition, decision by decision."""
    out, carried, looks = np.zeros(len(reward)), 0.0, len(reward)
    for n in reversed(range(len(begins))):
        t, end = begins[n], begins[n + 1] if n + 1 < len(begins) else looks
        paid = sum(discount ** (u - t) * reward[u] for u in range(t, end))
        following = value[end] if end < looks else 0.0
        factor = discount ** (end - t)
        carried = paid + factor * following - value[t] + factor * trace * carried
        out[t] = carried
    return out


def test_the_advantage_counts_the_length_of_each_decision():
    rng = np.random.default_rng(3)
    reward, value = rng.normal(size=(40, 30)), rng.normal(size=(40, 30))
    asked = rng.random((40, 30)) < 0.4
    asked[0] = True
    got = learner.lasting_gae(reward, value, asked, 0.97, 0.9)
    for g in range(30):
        np.testing.assert_allclose(got[:, g], by_hand(reward[:, g], value[:, g], np.flatnonzero(asked[:, g]), 0.97, 0.9), atol=1e-12)


def test_every_start_comes_once_before_any_comes_again():
    order = learner.rounds(10, 4, np.random.default_rng(0))
    numbers = np.concatenate([next(order) for _ in range(15)])
    assert all(sorted(numbers[k : k + 10]) == list(range(10)) for k in range(0, 60, 10))
    assert numbers[:10].tolist() != numbers[10:20].tolist()


def test_large_inputs_do_not_drown_small_ones():
    x = torch.zeros(400, 3)
    x[:, 0] = torch.linspace(0.3, 0.95, 400)
    x[::2, 1] = 25.0
    scaled = learner.Scaled(3)
    scaled.measure(x)
    out = scaled(x)
    assert torch.allclose(out[:, :2].std(0), torch.ones(2), atol=1e-3) and (out[:, 2] == 0).all()
    assert scaled(torch.full((1, 3), 1000.0)).max() == 5.0
    # A camp that is gone for good and one that comes in ten minutes look the same.
    obs = np.zeros((1, learner.OBS), dtype=np.float32)
    minutes = learner.SECTION["camps"] + 5 * 3 + 4
    obs[0, minutes] = 25.0
    assert learner.inputs_of(obs, np.zeros(1))[0, minutes] == learner.FAR and obs[0, minutes] == 25.0


def test_a_round_keeps_every_decision_and_all_that_is_paid():
    """The jungler alone for 30 s, and the script for 60 s more. With no discount and a critic that says 0, a decision's return is all that follows it."""
    setup = rift.load_setup(V2 / "data", sequence.ALONE)
    states = [sequence.build(setup, sequence.Start("", (0,) * 14, setup.camps[camp], 5, 1.0, 60)) for camp in (4, 0, 2)]
    work = sequence.WORK
    torch.manual_seed(0)
    actor, critic = learner.CampActor(work), learner.Critic(learner.OBS + learner.EXTRAS)
    torch.nn.init.zeros_(critic.net[-1].weight)
    torch.nn.init.zeros_(critic.net[-1].bias)

    def pay(champions, teams, champions_after, teams_after):
        return sequence.worth(champions_after) - sequence.worth(champions)

    settings = learner.Settings(trace=1.0, threads=2)
    d, paid = learner.practise(setup, work, states, np.zeros((3, 10), dtype=bool), 30.0, 60.0, [(rift.Style.FIRST, rift.Style.FIRST)], pay, actor, critic, learner.ReturnNormalizer(), settings)
    assert work.discount == 1.0 and (d.value == 0).all()
    # The first decisions of the three games stand first, and each answers for its whole episode of 90 s.
    assert paid.shape == (18, 3) and float(d.advantage[:3].sum()) == pytest.approx(paid.sum(), abs=0.1) and paid.sum() > 100
    with torch.no_grad():
        again = torch.distributions.Categorical(logits=actor(d.x)).log_prob(d.job)
    torch.testing.assert_close(again, d.logp)
    assert (d.x[:, -1] > 0).all()


def test_the_critic_is_told_what_earlier_plays_of_a_start_paid():
    memory, plain = learner.Memory(4, 3), learner.ReturnNormalizer()
    plain.load({"mean": 1.0, "var": 4.0, "count": 1.0})
    assert (memory.earlier(np.array([2]), plain) == 0).all()
    memory.keep(np.array([2, 0]), np.array([[1.0, 0.0], [2.0, 0.0], [4.0, 8.0]]), 0.5)
    # From each look on: 1 + 2 / 2 + 4 / 4, then 2 + 4 / 2, then 4. The critic reads them less the mean and by the spread.
    np.testing.assert_allclose(memory.paid[2], [3.0, 4.0, 4.0])
    np.testing.assert_allclose(memory.earlier(np.array([2, 1]), plain), [[1.0, 1.5, 1.5], [0.0, 0.0, 0.0]])
    memory.keep(np.array([2]), np.array([[0.0], [0.0], [0.0]]), 0.5)
    np.testing.assert_allclose(memory.paid[2], [1.5, 2.0, 2.0])
    for _ in range(9):
        memory.keep(np.array([2]), np.array([[0.0], [0.0], [1.0]]), 0.5)
    # The latest play counts a quarter, so an old policy is forgotten.
    assert 0.9 < memory.paid[2, 2] < 1.1


def test_a_run_goes_on_from_what_it_saved(tmp_path):
    setup = rift.load_setup(V2 / "data", sequence.ALONE)
    states = [sequence.build(setup, sequence.Start("", (0,) * 14, setup.camps[camp], 5, 1.0, 60)) for camp in (4, 0, 2, 3)]
    settings = learner.Settings(games=4, threads=2)

    class Rounds:
        """A clock that is over after so many rounds."""

        def __init__(self, count):
            self.left, self.notes = count, {}

        def minutes(self):
            return 0.0

        def over(self):
            self.left -= 1
            return self.left < 0

    def pay(champions, teams, champions_after, teams_after):
        return (sequence.worth(champions_after) - sequence.worth(champions)) / 100.0

    def go(actor, count, saved=None):
        return learner.train(setup, sequence.WORK, states, [30.0] * 4, [(rift.Style.FIRST, rift.Style.FIRST)], pay, Rounds(count), settings, actor, saved=saved)[0]

    first = go(learner.CampActor(sequence.WORK), 2)
    torch.save(first, tmp_path / "run.pt")
    saved = torch.load(tmp_path / "run.pt", weights_only=False)
    again = go(learner.CampActor(sequence.WORK), 0, saved)
    for part in ("actor", "critic"):
        assert all(torch.equal(first[part][k], again[part][k]) for k in first[part])
    assert again["normalizer"] == first["normalizer"] and (again["memory"]["plays"] == 3).all()
    # The runs before the critic had a memory saved the two networks alone. Their critic is scaled again.
    old = {"actor": first["actor"], "critic": {k.removeprefix("net."): v for k, v in first["critic"].items() if k.startswith("net.")}}
    older = go(learner.CampActor(sequence.WORK), 0, old)
    assert all(torch.equal(first["actor"][k], older["actor"][k]) for k in first["actor"]) and older["normalizer"]["count"] > 0


def test_the_scale_of_a_critic_is_found_again():
    raw = torch.linspace(-1.0, 1.0, 200)
    returns = 3.0 * raw + 5.0 + 0.1 * torch.sin(40.0 * raw)
    found = learner.normalizer_of(learner.Decisions(raw, raw, raw, raw, raw, returns - raw))
    assert found.std == pytest.approx(3.0, abs=0.05) and found.mean == pytest.approx(5.0, abs=0.05)


def test_a_job_lasts_until_it_is_done():
    setup = rift.load_setup(V2 / "data", sequence.ALONE)
    start = sequence.Start("", (0,) * 14, setup.camps[4], 5, 1.0, 60)
    raptors, red = 3, 4
    order = [learner.clear(red), learner.clear(raptors)]
    asked_at = []

    def choose(obs, left, look):
        rows = learner.camp_rows(obs)[0]
        return np.array([order[0] if rows[red, 2] > 0 else order[1]])

    played = learner.play(setup, sequence.WORK, [sequence.build(setup, start)], [60.0], choose)
    asked_at = np.flatnonzero(played.asked[:, 0])
    jobs = played.jobs[:, 0]
    # The first decision holds until the red camp is gone, and the second until the raptors are.
    assert jobs[0] == order[0] and jobs[asked_at[1]] == order[1]
    assert (jobs[: asked_at[1]] == order[0]).all() and asked_at[1] >= 2
    assert sequence.worth(played.champions[-1])[0] - sequence.worth(played.champions[0])[0] > 150


def test_the_search_finds_what_trying_every_order_finds():
    setup = rift.load_setup(V2 / "data", sequence.ALONE)
    camps = [sequence.NEVER] * 14
    camps[3], camps[4], camps[5], camps[2] = 0, 15, 0, 0
    start = sequence.Start("", tuple(camps), setup.camps[2], 4, 0.9, 60)
    state = sequence.build(setup, start)
    quick, every = sequence.best_order(setup, state, start), sequence.best_order(setup, state, start, prune=False)
    assert quick[0] == pytest.approx(every[0], abs=0.5)
    assert quick[2] <= every[2]


def test_the_ledger_refuses_what_does_not_fit(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "LEDGER", tmp_path / "ledger.json")
    with pytest.raises(RuntimeError), ledger.training("too long", 31.0):
        pass
    with pytest.raises(ValueError), ledger.training("fails", 20.0) as clock:
        clock.notes["decisions"] = 5
        raise ValueError
    rows = json.loads((tmp_path / "ledger.json").read_text())
    assert rows[0]["run"] == "fails" and rows[0]["decisions"] == 5 and rows[0]["minutes"] < 1.0
    # A run that was killed counts with its whole limit.
    (tmp_path / "ledger.json").write_text(json.dumps([{"run": "killed", "limit": 30, "minutes": None}] * 4))
    with pytest.raises(RuntimeError), ledger.training("nothing is left", 1.0):
        pass


def hidden_twins(setup):
    """A scene of MC2 and what the team sees, and the same moment with every hidden enemy somewhere else, hurt, and four of them on their way."""
    problem = objective.PROBLEM
    base = scenes.base_states(setup, 4_000_000, 1, (9.0, 10.0))[0]
    scene = objective.Scene(base=0, stands="behind the tower", health=0.95, purse=0, wave=0, dragon=60, foes=0, place="at home", jungler="at home", raptors=0)
    game = rift.RiftGame(setup, 1)
    game.restore(base)
    scenes_there = scenes.build_all(setup, problem, [scene], [base])
    view = belief.views(setup, problem, scenes_there.states)
    hidden = np.flatnonzero(~view.seen[0])
    most = game.champions()[5:, CHAMPION["max_hp"]]
    other = rift.RiftGame(setup, 1)
    other.restore(base)
    x, y = setup.fountains[1]
    more = [c for foe in hidden for c in (rift.RiftCommand(rift.RiftTag.PLACE_CHAMPION, 1, int(foe), x=x, y=y), rift.RiftCommand(rift.RiftTag.SET_HP, 1, int(foe), amount=int(most[foe] * 30)))]
    objective.arrange(other, setup, scene, more)
    return problem, base, scene, view, hidden, other


def test_drawn_states_do_not_read_what_is_hidden(tmp_path, monkeypatch):
    monkeypatch.setattr(belief, "KEPT", tmp_path / "as on a fresh checkout")
    setup = rift.load_setup(V2 / "data")
    problem, base, scene, view, hidden, other = hidden_twins(setup)
    assert len(hidden) >= 2
    seen_there = belief.views(setup, problem, [other.snapshot()])
    assert (seen_there.seen == view.seen).all() and np.allclose(seen_there.place, view.place) and np.allclose(seen_there.age, view.age)
    lib = belief.library(setup, 16)
    goes = belief.WhoGoes(np.zeros((40, 4), dtype=int), np.zeros((40, 2), dtype=bool), np.zeros(40, dtype=int), np.zeros(40, dtype=int), np.tile([0, 1, 2, 4], 10), np.tile([0, 1], 20))
    # The base game itself in another hidden state: the hidden enemies stand elsewhere before the scene is set up.
    moved = rift.RiftGame(setup, 1)
    moved.restore(base)
    before = belief.views(setup, problem, [base])
    away = [foe for foe in hidden if not before.seen[0, foe]]
    x, y = setup.fountains[1]
    moved.step([rift.RiftCommand(rift.RiftTag.PLACE_CHAMPION, 1, int(foe), x=x, y=y) for foe in away])
    still = rift.RiftGame(setup, 1)
    still.restore(base)
    still.step([])
    # And its dice fall differently from now on. Only the builds are the same, because a team knows its own.
    at = belief.dice_at(setup)
    moved.restore(belief.with_new_dice(moved.snapshot(), at, np.random.default_rng(5)))
    assert moved.snapshot()[at : at + 8] != still.snapshot()[at : at + 8]
    drawn = [belief.particles(setup, problem, [truth], view, [game.snapshot()], 6, lib, goes, seed=1) for truth, game in ((scene, still), (objective.Scene(**(vars(scene) | {"foes": 4, "place": "at it"})), moved))]
    assert len(away) >= 1 and not np.allclose(still.champions()[5:, CHAMPION["x"]], moved.champions()[5:, CHAMPION["x"]])
    for a, b in zip(drawn[0].built.states, drawn[1].built.states, strict=True):
        one, two = rift.RiftGame(setup, 1), rift.RiftGame(setup, 1)
        one.restore(a)
        two.restore(b)
        columns = [CHAMPION[k] for k in ("x", "y", "hp")]
        np.testing.assert_allclose(one.champions()[:, columns], two.champions()[:, columns])
        assert a[at : at + 8] == b[at : at + 8] and a[at : at + 8] not in (still.snapshot()[at : at + 8], moved.snapshot()[at : at + 8])
    assert (drawn[0].built.sent == drawn[1].built.sent).all() and drawn[0].enemy == drawn[1].enemy
    # They differ among each other, and they look to the team as the true game does.
    assert drawn[0].fits.mean() > 0.6 and len({s.foes for s in drawn[0].scenes}) > 1


def test_a_better_plan_is_found_only_as_far_as_the_luck_allows():
    """Made-up values: candidate 1 is 100 better in half of the scenes and 100 worse in the others."""
    rng = np.random.default_rng(0)
    true = np.zeros((2, 400))
    true[1] = np.where(np.arange(400) % 2 == 0, 100.0, -100.0)

    def games(count):
        return true[:, :, None] + rng.normal(size=(2, 400, count)) * 100.0

    prior = foresight.prior_of(games(3), 0)
    assert abs(prior.mean[1]) < 25 and prior.scene[1] == pytest.approx(1e4, rel=0.3) and prior.luck[1] == pytest.approx(2e4, rel=0.2)
    few, many = (foresight.gains(true, foresight.choose_by(prior, games(count), 0), 0).mean() for count in (1, 64))
    assert 20 < few < 45 and many > 49
    # A planner that is shown nothing but luck keeps the fixed plan.
    assert foresight.gains(true, foresight.choose_by(foresight.Prior(np.array([0.0, -20.0]), np.array([1.0, 1.0]), prior.luck), games(2), 0), 0).mean() == 0.0


def test_the_worth_of_more_draws_is_found_where_it_is_known():
    """Made-up plans whose worth differs between scenes by 300, with 800 of luck in each game. The estimate sees 16 games of each scene."""
    rng = np.random.default_rng(1)
    usual = np.array([0.0, -100.0, -100.0, -200.0])
    apart = np.array([0.0, 300.0, 300.0, 300.0])

    def worth(count):
        return usual[:, None] + apart[:, None] * rng.normal(size=(4, count))

    here = worth(1500)
    points = here[:, :, None] + np.array([0.0, 800.0, 800.0, 800.0])[:, None, None] * rng.normal(size=(4, 1500, 16))
    found = foresight.with_more_draws(foresight.prior_of(points, 0), points, 0, (4, 16, np.inf))
    assert found["no end"] == pytest.approx(worth(200_000).max(0).mean(), abs=20)
    # With 16 games, the estimate agrees with choosing by 16 games and looking at what is true.
    assert found["16"] == pytest.approx(foresight.gains(here, foresight.choose_by(foresight.prior_of(points, 0), points, 0), 0).mean(), abs=20)
    assert 0.0 <= found["4"] < found["16"] < found["no end"]
