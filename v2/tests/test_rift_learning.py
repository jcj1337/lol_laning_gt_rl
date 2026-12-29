"""The parts that the learning studies of the full map share (studies/rift_learning)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
V2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V2 / "studies" / "rift_learning"))

import learner  # noqa: E402
import ledger  # noqa: E402
import sequence  # noqa: E402

from lanesim import rift  # noqa: E402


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
    actor, critic = learner.CampActor(work), learner.layers(learner.OBS + learner.EXTRAS, 1, 0.0)
    torch.nn.init.zeros_(critic[-1].bias)

    def pay(champions, teams, champions_after, teams_after):
        return sequence.worth(champions_after) - sequence.worth(champions)

    settings = learner.Settings(trace=1.0, threads=2)
    d, paid = learner.practise(setup, work, states, np.zeros((3, 10), dtype=bool), 30.0, 60.0, [(rift.Style.FIRST, rift.Style.FIRST)], pay, actor, critic, learner.ReturnNormalizer(), settings)
    assert work.discount == 1.0 and (d.value == 0).all()
    # The first decisions of the three games stand first, and each answers for its whole episode of 90 s.
    assert float(d.advantage[:3].sum()) == pytest.approx(paid, abs=0.1) and paid > 100
    with torch.no_grad():
        again = torch.distributions.Categorical(logits=actor(d.x)).log_prob(d.job)
    torch.testing.assert_close(again, d.logp)
    assert (d.x[:, -1] > 0).all()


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
