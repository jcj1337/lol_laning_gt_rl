"""The small books of SEV1 (studies/sev1/targeted.py): their scenes are what they say, and their statistics find what is there."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
V2 = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(V2 / "studies" / "rift_learning"), str(V2 / "studies" / "sev1")]

import moments as m  # noqa: E402
import playout  # noqa: E402
import targeted  # noqa: E402
import whole  # noqa: E402

from lanesim import rift  # noqa: E402
from lanesim.rift import RiftGame, Style  # noqa: E402


@pytest.fixture(scope="module")
def setup():
    return rift.load_setup(V2 / "data")


@pytest.fixture(scope="module")
def moment(setup):
    """A moment of a scripted game in which everybody lives and their jungler was not seen lately."""
    game = RiftGame(setup, 77)
    game.play(round(6.5 * 60 * playout.TICKS), styles=(Style.REACTIVE, Style.QUIET))
    while not ((game.champions()[:, m.CHAMPION["alive"]] > 0).all() and m.jungler_unseen(setup, [game.snapshot()])[0]):
        game.play(60, styles=(Style.REACTIVE, Style.QUIET))
    return game.snapshot()


@pytest.mark.parametrize("name", [name for name in targeted.TARGETS if not name.startswith("deep")])
def test_a_target_asks_about_scenes_and_plans_that_it_has(name):
    target = targeted.TARGETS[name]
    drawn = [playout.draw_scene(target.scenario, targeted.FIRST_SCENE + n, 10, target.fixed) for n in range(300)]
    assert set(target.plans) <= set(target.scenario.names)
    for claim in target.claims:
        assert {claim.plan, claim.over} <= set(target.plans)
        for where in (claim.where, claim.against or {}):
            assert sum(all(s[k] in levels for k, levels in where.items()) for s in drawn) > 20


def test_two_steps_are_two_levels_and_twice_the_gold(setup, moment):
    levels, spent = {}, {}
    for step in (-2, 2):
        scene = playout.Scene(1, 0, playout.neutral(targeted.LADDER) | {"team_strength": step, "mid_strength": 0, "our_jungler": "near", "their_jungler": "near"} | {c.name: c.levels[0] for c in targeted.LADDER.circumstances if c.neutral is None})
        game = RiftGame(setup, 1)
        game.restore(playout.scene_state(setup, targeted.LADDER, scene, [moment]))
        rows = game.champions()
        levels[step], spent[step] = rows[:, m.CHAMPION["level"]], rows[:, m.CHAMPION["gold_spent"]]
    assert (levels[2] - levels[-2]).tolist() == [2, 2, 0, 2, 2, -2, -2, 0, -2, -2]
    ours, theirs = [0, 1, 3, 4], [5, 6, 8, 9]
    assert (spent[2] - spent[-2])[ours].min() > 1500 and (spent[2] - spent[-2])[theirs].max() < -1500


@pytest.mark.parametrize(("place", "blue"), [("wolves", True), ("raptors", False), ("krugs", False)])
def test_where_the_scripted_jungler_stands_decides_which_side_it_clears(setup, moment, place, blue):
    target = targeted.TARGETS["tracking"]
    scene = playout.draw_scene(target.scenario, 3, 1, dict(target.fixed) | {"their_jungler": place, "shown": False, "health": 0.9, "bot_wave": 0, "wave": 0})
    state = playout.future(playout.scene_state(setup, target.scenario, scene, [moment]), targeted_dice(setup), target.scenario, scene, playout.JUDGE, 0)
    game = RiftGame(setup, 1)
    game.restore(state)
    game.play(15 * playout.TICKS, styles=playout.BOTH_REACT)
    x, y = game.champions()[m.THEIR_JUNGLE, [m.CHAMPION["x"], m.CHAMPION["y"]]]
    to_blue, to_red = (np.hypot(x - setup.camps[m.CAMP[c]][0], y - setup.camps[m.CAMP[c]][1]) for c in ("red_side_blue", "red_side_red"))
    assert (to_blue < to_red) == blue


def targeted_dice(setup):
    from belief import dice_at

    return dice_at(setup)


def test_the_spread_is_split_into_scene_and_dice():
    rng, game = np.random.default_rng(3), np.arange(400) // 2
    dice = rng.normal(size=(400, 32)) * 1000.0
    both = targeted.parts_of(dice + 300.0 * rng.normal(size=(400, 1)), game)
    assert both["spread by the scene"] == pytest.approx(300, rel=0.2) and both["spread by the dice"] == pytest.approx(1000, rel=0.05)
    only_dice = targeted.parts_of(dice, game)
    assert only_dice["spread by the scene"] < 80 and only_dice["and at most"] < 150


def test_playing_plans_out_gains_what_the_scenes_differ_by_and_nothing_from_dice():
    rng, game = np.random.default_rng(4), np.arange(600) // 2
    dice = rng.normal(size=(600, 2, 32)) * 700.0
    real = dice.copy()
    real[:, 1] += 500.0 * rng.normal(size=(600, 1))
    (found, _), (nothing, _) = targeted.playing_out(real, game), targeted.playing_out(dice, game)
    assert 120 < found.value < 200  # whoever knew the averages would gain 500 / sqrt(2 pi) = 199
    assert abs(nothing.value) < 25


def test_the_price_of_a_dragon_is_gold_gained_for_dragons_lost():
    rng, n = np.random.default_rng(5), 900
    champions, teams = np.zeros((n, 2, 1, 7, 10, len(playout.OF_CHAMPION))), np.zeros((n, 2, 1, 7, 2, len(playout.OF_TEAM)))
    champions[:, 1, 0, -1, 0, playout.C["gold"]] = 300.0 + rng.normal(size=n) * 500.0
    champions[:, 1, 0, -1, 0, playout.C["xp"]] = 150.0
    teams[:, 1, 0, -1, 1, playout.T["dragons"]] = rng.random(n) < 0.5
    empty = np.zeros((n, 0))
    book = playout.Book("x", ("farm and react", "concede"), [], champions, teams, empty, empty, empty, empty, empty)
    says = targeted.price_of_a_dragon(book, 2, np.arange(n) // 3, np.ones(n, dtype=bool))
    assert says["price"][0] == pytest.approx(600, abs=says["price"][1]) and 40 < says["price"][1] < 120
    assert says["price with XP at par"][0] == pytest.approx(says["price"][0] + 150 / says["dragons given up"][0], abs=5)


def test_risk_is_read_within_a_scene_and_not_between_scenes():
    rng = np.random.default_rng(6)
    of_the_scene = rng.normal(size=(400, 1, 1)) * 2_000
    values = of_the_scene + np.array([100.0, 300.0])[:, None] * rng.normal(size=(400, 2, 32))
    calm, wild = targeted.risk(values, np.arange(400))
    assert calm["spread within a scene"] == pytest.approx(100, abs=5) and wild["spread within a scene"] == pytest.approx(300, abs=15)
    assert wild["at 10%"][0] < -200 and wild["at 90%"][0] > 200 and calm["at 10%"][0] == 0


def follow(setup, scenario, scene, moment, plan, seconds):
    """The game at each second of one branch."""
    game = RiftGame(setup, 1)
    game.restore(playout.future(playout.scene_state(setup, scenario, scene, [moment]), targeted_dice(setup), scenario, scene, playout.JUDGE, 0))
    leader = playout.Leader(playout.orders_of(setup, scenario, scene, plan))
    for second in range(seconds):
        now = playout.Now(game, second)
        yield now
        game.play(playout.TICKS, leader.jobs(now), styles=playout.BOTH_REACT, gather=False)


def test_a_held_target_stays_where_it_was_caught_and_only_once(setup, moment):
    target = targeted.TARGETS["roam with a hold"]
    held = 0
    for number in range(6):
        scene = playout.draw_scene(target.scenario, number, 1, target.fixed)
        near = []
        for now in follow(setup, target.scenario, scene, moment, "roam now and hold", 50):
            near += [now.second for foe in (m.THEIR_CARRY, m.THEIR_SUPPORT) if now.seen(foe) and now.apart(m.OUR_MID, now.places[foe]) <= targeted.REACH]
            places = getattr(now, "places")
            if near and now.second == near[0]:
                foe = min((m.THEIR_CARRY, m.THEIR_SUPPORT), key=lambda f: now.apart(m.OUR_MID, places[f]))
                spot = places[foe]
            if near and near[0] < now.second <= near[0] + targeted.HOLD and now.alive[foe]:
                held += now.apart(foe, spot) < 420.0
    assert held >= 2


def test_a_sure_kill_mostly_kills(setup, moment):
    target = targeted.TARGETS["roam with a sure kill"]
    fell = {"roam now": 0, "roam, a sure kill": 0}
    for number in range(8):
        scene = playout.draw_scene(target.scenario, number, 1, target.fixed)
        for plan in fell:
            last = list(follow(setup, target.scenario, scene, moment, plan, 60))[-1]
            fell[plan] += int(last.game.champions()[[m.THEIR_CARRY, m.THEIR_SUPPORT], m.CHAMPION["deaths"]].sum())
    assert fell["roam, a sure kill"] >= fell["roam now"] + 3, fell


def test_an_honest_enemy_turns_round_when_ours_does(setup, moment):
    """Summed over scenes, because in some of them the enemy is dead or at home either way."""
    scenario = targeted.TARGETS["honest answer"].scenario
    lane = m.lane_of(setup, m.MID).points
    away = {"honest": 0, "stubborn": 0}
    for number in range(4):
        scene = playout.draw_scene(scenario, number, 1, {"they_answer_in": 3})
        for kind, rules in (("honest", scenario), ("stubborn", targeted.SCENARIOS["skirmish"])):
            for now in follow(setup, rules, scene, moment, "come close", 56):
                off = [np.hypot(*(lane - np.array(now.places[seat])).T).min() > targeted.skirmish.OFF_THE_LANE for seat in (m.OUR_MID, m.THEIR_MID)]
                away[kind] += now.second > 30 and off == [False, True]
    assert away["honest"] < 0.75 * away["stubborn"], away


def test_the_worth_of_a_lead_is_not_the_worth_of_being_the_stronger_team():
    """Winners that depend on the scene's drawn strength alone must not give the gold of a plan any worth."""
    rng = np.random.default_rng(5)
    scenes = 20_000
    strength = rng.integers(-1, 2, scenes)
    leads = 0.9 * strength[:, None, None] + rng.normal(size=(scenes, 2, 3))
    by_strength = (rng.random((scenes, 2)) < 0.5 + 0.2 * strength[:, None]).astype(float)
    by_gold = (rng.random((scenes, 2)) < 0.5 + 0.05 * leads[:, :, 0]).astype(float)
    game = np.arange(scenes) // 10
    for won, gold in ((by_strength, 0.0), (by_gold, 5.0)):
        slopes = whole.slopes(leads[:, 0] - leads[:, 1], won[:, 0] - won[:, 1], game)
        for (slope, half), true in zip(slopes, (gold, 0.0, 0.0), strict=True):
            assert abs(slope - true) < 1.5 * half and half < 1.0
