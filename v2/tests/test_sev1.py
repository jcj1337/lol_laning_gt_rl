"""The branching of SEV1 (studies/sev1): what it must never do, and whether its statistics are right."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
V2 = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(V2 / "studies" / "rift_learning"), str(V2 / "studies" / "sev1")]

import belief  # noqa: E402
import compute  # noqa: E402
import moments as m  # noqa: E402
import playout  # noqa: E402
import reading  # noqa: E402
import scenarios  # noqa: E402

from lanesim import rift  # noqa: E402
from lanesim.rift import RiftGame, Style  # noqa: E402

BY_NAME = pytest.mark.parametrize("name", tuple(scenarios.SCENARIOS))


@pytest.fixture(scope="module")
def setup():
    return rift.load_setup(V2 / "data")


@pytest.fixture(scope="module")
def states(setup):
    """For each scenario two moments of scripted games in which everybody lives, which fit it, and in which their jungler was not seen lately."""
    out = {}
    for name, scenario in scenarios.SCENARIOS.items():
        found, game = [], RiftGame(setup, 77)
        game.play(round(scenario.minutes[0] * 60 * playout.TICKS), styles=(Style.REACTIVE, Style.QUIET))
        while len(found) < 2:
            if (game.champions()[:, m.CHAMPION["alive"]] > 0).all() and scenario.fits(playout.Now(game, 0)) and m.jungler_unseen(setup, [game.snapshot()])[0]:
                found.append(game.snapshot())
            game.play(60, styles=(Style.REACTIVE, Style.QUIET))
        out[name] = found
    return out


def short(setup, scenario, bank, numbers=(0, 1), **more):
    return playout.play_book(setup, scenario, [playout.draw_scene(scenario, n, len(bank)) for n in numbers], bank, marks=(0, 30, 60), **more)


@BY_NAME
def test_a_book_is_the_same_when_played_again(setup, states, name):
    scenario = scenarios.SCENARIOS[name]
    a, b = (short(setup, scenario, states[name], futures=(0, 1)) for _ in range(2))
    for part in ("champions", "teams", "near", "way", "sight", "extra", "observed"):
        assert np.array_equal(getattr(a, part), getattr(b, part)), part
    assert np.isfinite(a.champions).all()


@BY_NAME
def test_all_plans_of_a_scene_begin_alike_and_share_their_futures(setup, states, name):
    scenario, at = scenarios.SCENARIOS[name], belief.dice_at(setup)
    book = short(setup, scenario, states[name])
    assert (book.champions[:, :, :, 0] == book.champions[:, :1, :1, 0]).all()
    scene = playout.draw_scene(scenario, 0, 2)
    state = playout.scene_state(setup, scenario, scene, states[name])
    seeds = {(stream, n): playout.future(state, at, scenario, scene, stream, n)[at : at + 8] for stream in (playout.CHOOSE, playout.JUDGE) for n in range(4)}
    assert len({*seeds.values(), state[at : at + 8]}) == 9  # none twice, none of the other stream, never the one of the scripted game


@BY_NAME
def test_a_hidden_circumstance_never_changes_what_our_orders_say_or_how_the_others_are_drawn(name):
    scenario = scenarios.SCENARIOS[name]
    before = playout.draw_scene(scenario, 5, 100)
    for c in scenario.circumstances:
        after = playout.draw_scene(scenario, 5, 100, {c.name: c.levels[-1]})
        assert after.moment == before.moment and {k: v for k, v in after.facts.items() if k != c.name} == {k: v for k, v in before.facts.items() if k != c.name}
        assert c.neutral in c.levels and c.known in ("player", "state", "orders")


@BY_NAME
def test_our_plan_asks_only_for_circumstances_that_the_player_knows(setup, name):
    """The orders of our own seats are built from a scene that raises when something hidden is asked for."""
    scenario = scenarios.SCENARIOS[name]
    hidden = {c.name for c in scenario.circumstances if c.known != "player"}

    class Open(dict):
        def __getitem__(self, key):
            assert key not in hidden, f"a plan reads {key}"
            return super().__getitem__(key)

    scene = playout.draw_scene(scenario, 3, 10)
    for plan in scenario.plans.values():
        assert plan(setup, playout.Scene(3, 0, Open(scene.facts)))


@BY_NAME
def test_our_rules_do_not_react_to_enemies_that_nobody_sees(setup, states, name):
    """While a plan runs, enemies out of sight are moved to their fountain. What our seats are told must stay the same.
    The picture at the decision itself is given: the lanes face each other then."""
    scenario = scenarios.SCENARIOS[name]
    scene = playout.draw_scene(scenario, 1, 2)
    state = playout.scene_state(setup, scenario, scene, states[name])
    moved = 0
    for plan in scenario.plans:
        game = RiftGame(setup, 1)
        game.restore(state)
        true, blind = (playout.Leader(playout.orders_of(setup, scenario, scene, plan)) for _ in range(2))
        for second in range(75):
            now, other = playout.Now(game, second), playout.Now(game, second)
            unseen = [seat for seat in range(5, 10) if not now.seen(seat)]
            moved += len(unseen)
            for seat in unseen if second else ():
                other.places[seat] = setup.fountains[1]
            jobs = true.jobs(now)
            assert blind.jobs(other)[:5] == jobs[:5], (plan, second)
            game.play(playout.TICKS, jobs, styles=playout.BOTH_REACT, gather=False)
    assert moved > 50


def test_an_enemy_mid_who_answers_stays_as_long_as_ours_does(setup, states):
    scenario = scenarios.SCENARIOS["skirmish"]
    for plan, goes in (("stay", False), ("go now", True)):
        scene = playout.draw_scene(scenario, 0, 2, playout.neutral(scenario) | {"they_answer_in": 3})
        game = RiftGame(setup, 1)
        game.restore(playout.scene_state(setup, scenario, scene, states["skirmish"]))
        leader, told = playout.Leader(playout.orders_of(setup, scenario, scene, plan)), []
        for second in range(20):
            jobs = leader.jobs(playout.Now(game, second))
            told.append(jobs[m.THEIR_MID] not in (playout.farm(m.MID), playout.HOME, None))
            game.play(playout.TICKS, jobs, styles=playout.BOTH_REACT, gather=False)
        assert any(told) == goes and not any(told[:3])


def test_a_team_at_the_dragon_does_not_wait_for_who_stays_away(setup, states):
    scenario = scenarios.SCENARIOS["priority"]
    facts = playout.neutral(scenario) | {"dragon_in": 40, "allies": "stay", "enemies": "go late", "their_mid": "stays"}
    book = playout.play_book(setup, scenario, [playout.draw_scene(scenario, n, 2, facts) for n in range(4)], states["priority"], plans=["farm and react"], marks=(0, 60, 90))
    assert book.teams[:, 0, 0, 2, 1, playout.T["dragons"]].mean() > 0.7


@BY_NAME
def test_every_claim_is_about_plans_and_circumstances_that_exist(name):
    scenario = scenarios.SCENARIOS[name]
    codes = [c.code for c in scenarios.CLAIMS[name]]
    assert len(set(codes)) == len(codes) >= 8
    for claim in scenarios.CLAIMS[name]:
        assert {claim.plan, claim.over} <= set(scenario.plans) and claim.measure in reading.SMALL
        for where in (claim.where, claim.against or {}):
            for circumstance, levels in where.items():
                assert set(levels) <= set(scenario.circumstance(circumstance).levels)


def test_a_scene_sets_what_it_says(setup, states):
    scenario = scenarios.SCENARIOS["recall"]
    facts = playout.neutral(scenario) | {"purse": 1500, "health": 0.4, "mana": 0.2, "their_mid": "just home"}
    game = RiftGame(setup, 1)
    game.restore(playout.scene_state(setup, scenario, playout.draw_scene(scenario, 0, 2, facts), states["recall"]))
    now = playout.Now(game, 0)
    assert now.health(m.OUR_MID) == pytest.approx(0.4, abs=0.02) and now.mana(m.OUR_MID) == pytest.approx(0.2, abs=0.02)
    # The shop visit before leaves less than the cheapest component, and the purse comes on top.
    assert 1500 <= now.rows[m.OUR_MID, m.CHAMPION["gold_to_spend"]] < 1500 + 400
    assert now.apart(m.THEIR_MID, setup.fountains[1]) < 500


def test_being_stronger_is_a_level_and_gold_that_was_spent(setup, states):
    game = RiftGame(setup, 1)
    game.restore(states["priority"][0])
    before = game.champions()
    m.outfit(game, range(10), **m.edges(((2,), (7,), -1)))
    change = game.champions() - before
    assert change[7, m.CHAMPION["level"]] == 1 and change[2, m.CHAMPION["level"]] == 0
    assert change[7, m.CHAMPION["gold_spent"]] > 700


def test_a_hurt_champion_with_orders_goes_home_as_the_script_does(setup, states):
    game = RiftGame(setup, 1)
    game.restore(states["priority"][0])
    leader = playout.Leader({2: [playout.Step(playout.farm(m.MID))], 1: [playout.Step(playout.farm(m.MID))]})
    game.step(m.health(game, {2: 0.2, 1: 0.8}))
    jobs = leader.jobs(playout.Now(game, 0))
    assert jobs[2] == playout.HOME and jobs[1] == playout.farm(m.MID)
    game.step(m.health(game, {2: 0.5}))
    assert leader.jobs(playout.Now(game, 1))[2] == playout.HOME  # it does not turn round halfway
    game.step(m.health(game, {2: 0.95}))
    assert leader.jobs(playout.Now(game, 2))[2] == playout.farm(m.MID)


def test_an_empty_camp_is_only_known_to_who_stands_there(setup, states):
    game, camp = RiftGame(setup, 1), m.CAMP["red_side_blue"]
    game.restore(states["invade"][0])
    m.set_camps(game, {camp: 1500})
    x, y = setup.camps[camp]
    game.step(m.put(setup, np.random.default_rng(0), {1: (0.0, -3000.0)}))
    assert not m.found_empty(camp)(playout.Now(game, 0), 1)
    game.step(m.put(setup, np.random.default_rng(0), {1: (x, y)}))
    assert m.found_empty(camp)(playout.Now(game, 0), 1)


@pytest.mark.parametrize("shown", [True, False])
def test_showing_the_enemy_jungler_is_what_the_team_observes(setup, states, shown):
    scenario = scenarios.SCENARIOS["invade"]
    for place, close in (("wolves", True), ("krugs", False)):
        scene = playout.draw_scene(scenario, 1, 2, playout.neutral(scenario) | {"their_jungler": place, "shown": shown})
        state = playout.scene_state(setup, scenario, scene, states["invade"])
        recent_close, recent_far = playout.observe(setup, scenario, [scene], [state])[0, [6, 11]]
        if shown:
            assert (recent_close, recent_far) == (close, not close)
        else:
            assert not (recent_close if place == "wolves" else recent_far)


def test_the_estimate_counts_games_and_not_scenes():
    rng = np.random.default_rng(0)
    game = np.repeat(np.arange(200), 5)
    shared = rng.normal(size=200)[game]
    alone, together = reading.estimate(rng.normal(size=1000), game), reading.estimate(shared, game)
    assert alone.error == pytest.approx(1 / np.sqrt(1000), rel=0.15)
    assert together.error == pytest.approx(1 / np.sqrt(200), rel=0.15) and together.games == 200
    assert reading.spread_by_game(shared, game) == pytest.approx(5, rel=0.1)


def test_the_difference_of_two_kinds_of_scenes_has_the_right_interval():
    rng, inside = np.random.default_rng(1), 0
    for _ in range(400):
        group = rng.integers(2, size=300).astype(bool)
        of = reading.estimate(rng.normal(size=300) + 0.5 * group, np.arange(300), group, ~group)
        low, high = of.reach(1.96)
        inside += low < 0.5 < high
    assert 0.92 < inside / 400 < 0.98


@pytest.mark.parametrize(("value", "error", "sign", "says"), [(200, 50, 1, "supported"), (-200, 50, 1, "contradicted"), (-200, 50, -1, "supported"), (10, 20, 1, "negligible"), (20, 5, 1, "supported, but small"), (60, 80, 1, "inconclusive")])
def test_a_verdict_separates_nothing_from_not_known(value, error, sign, says):
    assert reading.verdict(reading.Estimate(value, error, 100, 100), sign, 100.0) == says


def test_choosing_finds_a_boundary_and_gains_nothing_from_noise():
    rng = np.random.default_rng(2)
    known, game = rng.normal(size=(1500, 6)), np.arange(1500) % 250
    noise = rng.normal(size=(1500, 3)) * 1000.0
    noise[:, 0] = 0.0
    real = noise.copy()
    real[:, 1] += 400.0 * known[:, 0]
    both = noise.copy()
    both[:, 1] += 800.0 * known[:, 0] * known[:, 1]  # which plan is better depends on two things together
    pairs = np.stack([known[:, a] * known[:, b] for a in range(6) for b in range(a)], axis=1)
    found, nothing, together = (reading.worth_of_choosing(leads, reading.choose(leads, (known, pairs), game), game) for leads in (real, noise, both))
    assert found.value > 100 and found.reach()[0] > 0
    assert together.value > 100 and together.reach()[0] > 0
    assert nothing.reach()[0] < 0 < nothing.reach()[1] or abs(nothing.value) < 40


def test_the_ledger_refuses_what_is_left_over(tmp_path, monkeypatch):
    monkeypatch.setattr(compute, "LEDGER", tmp_path / "compute.json")
    with compute.simulation("a", 100.0) as clock:
        clock.notes["scenes"] = 3
    with pytest.raises(ValueError), compute.simulation("b", 100.0):
        raise ValueError
    rows = json.loads((tmp_path / "compute.json").read_text(encoding="utf-8"))
    assert [row["run"] for row in rows] == ["a", "b"] and rows[0]["scenes"] == 3 and compute.spent() < 0.1
    (tmp_path / "compute.json").write_text(json.dumps([{"run": "c", "limit": 200.0, "minutes": None}]), encoding="utf-8")
    assert compute.spent() == 200.0  # a run that was killed counts in full
    with pytest.raises(RuntimeError), compute.simulation("d", 41.0):
        pass
