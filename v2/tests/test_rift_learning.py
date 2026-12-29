"""The parts that the learning studies of the full map share (studies/rift_learning)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
V2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V2 / "studies" / "rift_learning"))

import learner  # noqa: E402
import ledger  # noqa: E402
import sequence  # noqa: E402

from lanesim import rift  # noqa: E402


def by_hand(reward, value, asked, ended, after, discount, trace, game):
    """The advantage of every decision of one game from its definition, decision by decision."""
    looks = len(reward)
    begins = [t for t in range(looks) if asked[t, game]]
    deltas, links = [], []
    for n, t in enumerate(begins):
        paid, factor, end = 0.0, 1.0, begins[n + 1] if n + 1 < len(begins) else looks
        over = False
        for u in range(t, end):
            paid, factor = paid + factor * reward[u, game], factor * discount
            if ended[u, game]:
                over = True
                break
        following = 0.0 if over else value[begins[n + 1], game] if n + 1 < len(begins) else after[game]
        deltas.append(paid + factor * following - value[t, game])
        links.append(0.0 if over else factor * trace)
    out, carried = np.zeros(looks), 0.0
    for t, delta, link in reversed(list(zip(begins, deltas, links, strict=True))):
        carried = delta + link * carried
        out[t] = carried
    return out


def test_the_advantage_counts_the_length_of_each_decision():
    rng = np.random.default_rng(3)
    looks, games = 40, 30
    reward, value = rng.normal(size=(looks, games)), rng.normal(size=(looks, games))
    ended = rng.random((looks, games)) < 0.1
    asked = rng.random((looks, games)) < 0.4
    # An episode always begins with a decision.
    asked[1:] |= ended[:-1]
    after = rng.normal(size=games)
    got = learner.lasting_gae(reward, value, asked, ended, after, 0.97, 0.9)
    for g in range(games):
        np.testing.assert_allclose(got[:, g], by_hand(reward, value, asked, ended, after, 0.97, 0.9, g), atol=1e-12)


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
