"""The reward layer: what sums must add up to, and the two identities that docs/v2/rewards.md rests on."""

from pathlib import Path

import numpy as np
import pytest

from lanesim import rift
from lanesim.rift import rewards
from lanesim.rift.rewards import CHAMPION, TEAM, RewardSpec

DATA = Path(__file__).resolve().parents[1] / "data"

SPECS = [
    rewards.GOLD,
    rewards.GOLD_XP,
    RewardSpec("mixed", champion={"gold": 0.006, "xp": 0.002, "deaths": -1.0}, team={"dragons": 1.0}, structures={"outer": 2.25, "nexus": 5.0}, health=2.0, win=5.0, team_spirit=0.3),
]


@pytest.fixture(scope="module")
def trajectory():
    """Eleven minutes of a scripted game, looked at every two seconds."""
    game = rift.RiftGame(rift.load_setup(DATA), 2)
    champions, teams = [game.champions()], [game.teams()]
    for _ in range(330):
        game.play(60)
        champions.append(game.champions())
        teams.append(game.teams())
    return np.array(champions), np.array(teams)


def with_an_end(trajectory):
    champions, teams = (part.copy() for part in trajectory)
    teams[-1, :, TEAM["over"]] = 1.0
    teams[-1, 0, TEAM["won"]] = 1.0
    return champions, teams


def step_rewards(spec, trajectory, discount=1.0):
    champions, teams = trajectory
    return rewards.reward(spec, (champions[:-1], teams[:-1]), (champions[1:], teams[1:]), np.full(len(champions) - 1, discount))


@pytest.mark.parametrize("spec", SPECS, ids=lambda spec: spec.name)
@pytest.mark.parametrize("team_spirit", [0.0, 0.3, 1.0])
def test_rewards_are_zero_sum_for_every_team_spirit(trajectory, spec, team_spirit):
    import dataclasses

    values = step_rewards(dataclasses.replace(spec, team_spirit=team_spirit), trajectory)
    assert np.abs(values.sum(axis=-1)).max() < 1e-9


def test_differences_add_up_to_the_whole_change_at_any_step_length(trajectory):
    champions, teams = trajectory
    spec = SPECS[2]
    fine = step_rewards(spec, trajectory).sum(axis=0)
    coarse = step_rewards(spec, (champions[::33], teams[::33])).sum(axis=0)
    ends = rewards.blend(rewards.score(spec, champions[-1], teams[-1]) - rewards.score(spec, champions[0], teams[0]), spec.team_spirit, True)
    assert np.allclose(fine, ends, atol=1e-8) and np.allclose(coarse, ends, atol=1e-8)
    assert np.abs(ends).max() > 1.0


@pytest.mark.parametrize("decay", [1.0, 0.6])
@pytest.mark.parametrize("ended", [False, True])
def test_a_discounted_potential_telescopes(trajectory, ended, decay):
    import dataclasses

    spec = dataclasses.replace(SPECS[2], potential=True, win=0.0, decay_per_10_min=decay)
    champions, teams = with_an_end(trajectory) if ended else trajectory
    g = float(rewards.discount_for(2.0, 60.0))
    shaped = step_rewards(spec, (champions, teams), g)
    total = rewards.returns(shaped, np.full(len(shaped), g))[0]
    first = rewards.blend(rewards.score(spec, champions[0], teams[0]), spec.team_spirit, True)
    last = rewards.blend(rewards.score(spec, champions[-1], teams[-1]), spec.team_spirit, True)
    last_factor = decay ** (teams[-1, 0, TEAM["seconds"]] / 600.0)
    expected = -first + (0.0 if ended else g ** len(shaped) * last_factor * last)
    assert np.allclose(total, expected, atol=1e-8)


def test_a_difference_is_a_potential_and_a_dividend_on_the_lead(trajectory):
    import dataclasses

    spec = rewards.GOLD_XP
    g = float(rewards.discount_for(2.0, 60.0))
    difference = step_rewards(spec, trajectory)
    potential = step_rewards(dataclasses.replace(spec, potential=True), trajectory, g)
    champions, teams = trajectory
    lead = rewards.blend(rewards.score(spec, champions[1:], teams[1:]), 0.0, True)
    assert np.allclose(difference, potential + (1 - g) * lead, atol=1e-9)


def test_at_a_true_end_a_difference_keeps_the_whole_lead_that_a_potential_gives_back(trajectory):
    import dataclasses

    spec = rewards.GOLD_XP
    g = float(rewards.discount_for(2.0, 60.0))
    champions, teams = with_an_end(trajectory)
    gap = step_rewards(spec, (champions, teams)) - step_rewards(dataclasses.replace(spec, potential=True), (champions, teams), g)
    lead = rewards.blend(rewards.score(spec, champions[1:], teams[1:]), 0.0, True)
    assert np.allclose(gap[:-1], (1 - g) * lead[:-1], atol=1e-9) and np.allclose(gap[-1], lead[-1], atol=1e-9)


def test_a_lead_that_stays_as_it_is_pays_nothing_by_its_difference(trajectory):
    champions, teams = (np.repeat(part[-1:], 5, axis=0) for part in trajectory)
    assert np.abs(rewards.score(rewards.GOLD_XP, champions, teams)).max() > 1.0
    assert not step_rewards(rewards.GOLD_XP, (champions, teams)).any()


def test_the_winner_is_paid_once(trajectory):
    champions, teams = with_an_end(trajectory)
    values = step_rewards(rewards.WIN, (champions, teams))
    assert np.array_equal(values[-1], [1.0] * 5 + [-1.0] * 5) and not values[:-1].any()


def test_team_spirit_keeps_the_team_total_and_shrinks_what_divides_it():
    values = np.arange(10.0)[None]
    for tau in (0.0, 0.5, 1.0):
        out = rewards.blend(values, tau, False)[0]
        assert out[:5].sum() == pytest.approx(10.0) and out[5:].sum() == pytest.approx(35.0)
        assert out[4] - out[0] == pytest.approx(4.0 * (1.0 - tau))


def test_returns_and_half_lives():
    assert rewards.discount_for(60.0, 60.0) == pytest.approx(0.5)
    assert rewards.horizon_of(60.0) == pytest.approx(86.56, abs=0.01)
    out = rewards.returns(np.array([[1.0], [0.0], [2.0]]), np.array([0.5, 0.5, 0.5]), last=4.0)
    assert out[:, 0].tolist() == [1.0 + 0.5 * (0.0 + 0.5 * 4.0), 0.5 * 4.0, 4.0]


def test_the_columns_are_where_the_engine_puts_them(trajectory):
    champions, teams = trajectory
    sources = sum(champions[..., CHAMPION[f"gold_{s}"]] for s in ("minions", "monsters", "kills", "assists", "structures", "income"))
    assert np.allclose(sources, champions[..., CHAMPION["gold"]])
    assert (teams[..., TEAM["nexus_standing"]] == 1.0).all()
