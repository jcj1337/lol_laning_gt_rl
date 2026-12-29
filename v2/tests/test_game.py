"""The engine through its Python interface: stepping, views, commands, snapshots, failures, the thread guard."""

import sys
import threading

import numpy as np
import pytest

import lanesim
from lanesim import Action, Failure, MinionKind, ProjectileSource, RefKind, damage_minion, place_minion, remove_minion

from conftest import with_value


def test_the_module_constants_match_the_engine():
    assert lanesim.MECHANICS_VERSION == 6
    assert lanesim.REPLAY_FORMAT_VERSION == 2
    assert lanesim.TICKS_PER_SECOND == 30
    assert lanesim.SUBTICKS_PER_TICK == 1000
    assert (lanesim.MINIONS_PER_TEAM, lanesim.TOWERS_PER_TEAM, lanesim.PROJECTILES_PER_TEAM) == (48, 2, 64)
    assert (lanesim.OUTER_TOWER, lanesim.INNER_TOWER) == (0, 1)
    assert (lanesim.HP_SCALE, lanesim.SHARE_SCALE) == (100, 10_000)
    assert [f.name for f in Failure] == ["NONE", "MINION_CAPACITY", "TICK_LIMIT", "SERIAL_EXHAUSTED", "PROJECTILE_CAPACITY"]
    assert lanesim.STATE_SIZE == 4 + 4 + 32 + 4 + 8 + 24 + 108 * 2 + 28 * 2 * 2 + 48 * 48 * 2 + 28 * 64 * 2 + 24 * 2


def test_a_cast_is_an_area_until_it_lands_on_the_champion_inside(quiet_game, rules):
    game = quiet_game
    game.step([lanesim.place_champion(0, 0.0, 0.0), lanesim.place_champion(1, 600.0, 0.0)])
    game.step([lanesim.cast_orb(0, 600.0, 0.0)])
    (area,) = game.areas()
    caster, victim = game.champions()
    assert (area["x"], area["y"], area["team"], area["damage"]) == (600.0, 0.0, 0, caster["orb_damage"])
    assert 0 <= caster["mana"] - (caster["max_mana"] - caster["orb_mana"]) < 10, "a tick of regeneration at most"
    assert victim["hp"] == victim["max_hp"]
    game.step(ticks=rules.values["orb.delay_ms"] * lanesim.TICKS_PER_SECOND // 1000)
    assert len(game.areas()) == 0
    assert game.champions()[1]["hp"] < victim["max_hp"]
    with pytest.raises(ValueError, match="refused"):
        game.step([lanesim.cast_orb(0, 600.0, 0.0)])


def test_a_champion_buys_in_its_fountain_and_the_records_show_it(quiet_game):
    ring = lanesim.ITEM_KEYS.index("dorans_ring")
    quiet_game.step([lanesim.buy_item(0, ring)])
    ours, theirs = quiet_game.champions()
    assert ours["items"][ring] == 1 and not theirs["items"].any()
    assert (ours["spendable_gold"], theirs["spendable_gold"]) == (10_000, 50_000)
    assert (ours["ability_power"], ours["gold"]) == (1_800, 0)
    with pytest.raises(ValueError, match="refused"):
        quiet_game.step([lanesim.buy_item(0, ring)])


def test_the_ruleset_exposes_every_constant(rules):
    values = rules.values
    assert len(values) == 305
    assert values["lane.minion_spawn_x"] == 7632
    assert values["caster.attack_period_ms"] == 1499
    assert values["tower.attack_range"] == 750
    assert values["item.ludens_echo.cost"] == 275_000
    assert values["item.ruby_crystal.mana"] == 0, "a field the file leaves out"


def test_a_new_game_is_at_tick_zero_and_steps_one_tick_at_a_time(game):
    assert game.tick == 0
    assert game.step() == 1
    assert game.step(ticks=29) == 29
    assert game.tick == 30
    assert game.failure == Failure.NONE


def test_many_ticks_in_one_call_equal_the_same_ticks_one_by_one(rules):
    a, b = lanesim.Game(rules), lanesim.Game(rules)
    a.step(ticks=5000)
    for _ in range(5000):
        b.step()
    assert a.digest() == b.digest()
    assert len(a.digest()) == 32


def test_reset_returns_to_the_first_digest(game):
    first = game.digest()
    game.step(ticks=2000)
    assert game.digest() != first
    game.reset()
    assert game.tick == 0 and game.digest() == first


def test_minions_are_a_structured_array_with_the_whole_view(quiet_game):
    game = quiet_game
    game.step([place_minion(0, MinionKind.MELEE, -100.0, 0.0), place_minion(1, MinionKind.CASTER, 100.0, 12.5)])
    minions = game.minions()
    assert minions.dtype.itemsize == 48
    assert minions.dtype.names == (
        "x", "y", "serial", "hp", "max_hp", "attack_damage", "target_serial", "attack_ready_at", "windup_ends_at",
        "retarget_at", "team", "kind", "action", "engaged", "upgrades", "target_kind", "target_slot", "doomed",
    )  # fmt: skip
    melee, caster = minions
    assert (melee["team"], melee["kind"], melee["serial"]) == (0, MinionKind.MELEE, 1)
    assert (caster["x"], caster["y"]) == (100.0, 12.5)
    assert (melee["hp"], melee["max_hp"], melee["attack_damage"]) == (43_000, 43_000, 1100)
    assert (caster["hp"], caster["max_hp"], caster["attack_damage"]) == (27_500, 27_500, 1950)
    # Each has begun an attack on the other: a windup of 0.393 s and one of 0.47 s, in sub-ticks.
    assert (melee["target_kind"], melee["target_serial"], melee["action"]) == (RefKind.MINION, 1, Action.WINDING_UP)
    assert (melee["windup_ends_at"], melee["attack_ready_at"]) == (11_790, 24_000)
    assert (caster["windup_ends_at"], caster["attack_ready_at"]) == (14_100, 44_970)
    assert melee["engaged"] == 1 and melee["doomed"] == 0 and melee["upgrades"] == 0

    # The melee hit lands in the step from tick 12: 11 + 2% of 275.
    game.step(ticks=12)
    assert game.minions()[1]["hp"] == 27_500 - 1100 - 550


def test_towers_are_a_structured_array_of_four(game):
    towers = game.towers()
    assert towers.dtype.itemsize == 36
    assert len(towers) == 4
    assert list(zip(towers["team"], towers["slot"])) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert list(zip(towers["x"], towers["y"])) == [(-1864.0, 321.0), (-3649.0, 348.0), (1864.0, -321.0), (3649.0, -348.0)]
    assert np.all(towers["hp"] == 900_000) and np.all(towers["max_hp"] == 900_000) and np.all(towers["alive"] == 1)
    assert list(towers["exposed"]) == [1, 0, 1, 0]
    assert np.all(towers["target_kind"] == RefKind.NONE)


def test_a_tower_shoots_a_minion_in_its_range_and_projectiles_show_the_shot(quiet_game):
    game = quiet_game
    game.step([place_minion(0, MinionKind.SIEGE, 1864.0 - 430.0, -321.0)])
    tower = game.towers()[2]
    assert (tower["target_kind"], tower["target_serial"], tower["action"]) == (RefKind.MINION, 1, Action.WINDING_UP)
    assert len(game.projectiles()) == 0
    # The tower's shot leaves in the step from tick 6 and the siege minion's in the step from tick 9.
    game.step(ticks=9)
    projectiles = game.projectiles()
    assert projectiles.dtype.itemsize == 16
    assert projectiles.dtype.names == ("x", "y", "target_serial", "team", "source", "target_kind", "target_slot")
    assert sorted(zip(projectiles["team"], projectiles["source"])) == [(0, ProjectileSource.SIEGE), (1, ProjectileSource.TOWER)]
    from_tower = projectiles[projectiles["team"] == 1][0]
    assert (from_tower["target_kind"], from_tower["target_serial"]) == (RefKind.MINION, 1)
    to_tower = projectiles[projectiles["team"] == 0][0]
    assert (to_tower["target_kind"], to_tower["target_slot"]) == (RefKind.TOWER, lanesim.OUTER_TOWER)
    # The shot takes 14% of 750 HP, and the minion's hit 36 * 100 / 160 * 84%.
    game.step(ticks=11)
    assert game.minions()[0]["hp"] == 75_000 - 10_500
    assert game.towers()[2]["hp"] == 900_000 - 1890


def test_remove_and_damage_commands(quiet_game):
    game = quiet_game
    game.step([place_minion(0, MinionKind.CASTER, -900.0, 0.0), place_minion(1, MinionKind.CASTER, 900.0, 0.0)])
    hit = damage_minion(0, 1, 12_345)
    assert (hit.tag, hit.team, hit.serial, hit.amount) == (lanesim.CommandTag.DAMAGE_MINION, 0, 1, 12_345)
    game.step([hit, remove_minion(1, 1)])
    minions = game.minions()
    assert len(minions) == 1
    assert (minions[0]["team"], minions[0]["hp"]) == (0, 27_500 - 12_345)


def test_a_command_on_a_minion_that_is_not_alive_is_refused_and_changes_nothing(quiet_game):
    game = quiet_game
    game.step([place_minion(0, MinionKind.CASTER, -900.0, 0.0)])
    game.step([remove_minion(0, 1)])
    before = game.digest()
    for command in (remove_minion(0, 1), damage_minion(0, 1, 100), damage_minion(1, 1, 100), damage_minion(0, 2, 0)):
        with pytest.raises(ValueError):
            game.step([place_minion(1, MinionKind.MELEE, 0.0, 0.0), command])
    assert game.tick == 2 and game.digest() == before


def test_a_restored_snapshot_continues_to_the_same_digest(rules):
    original = lanesim.Game(rules)
    original.step([place_minion(0, MinionKind.SIEGE, -500.0, 40.0)], ticks=2500)
    saved = original.snapshot()
    assert len(saved) == lanesim.STATE_SIZE
    original.step(ticks=1500)

    restored = lanesim.Game(rules)
    restored.restore(saved)
    assert restored.tick == 2500
    restored.step(ticks=1500)
    assert restored.digest() == original.digest()


def test_restore_refuses_damaged_bytes_and_leaves_the_game_alone(game):
    game.step(ticks=1000)
    before = game.digest()
    good = game.snapshot()
    with pytest.raises(ValueError, match="size"):
        game.restore(good[:-1])
    flipped_version = bytes([good[0] ^ 1]) + good[1:]
    with pytest.raises(ValueError, match="mechanics version"):
        game.restore(flipped_version)
    with pytest.raises(ValueError):
        game.restore(b"\xff" * len(good))
    assert game.digest() == before


def test_a_snapshot_from_another_ruleset_is_refused(ruleset_text, game):
    faster = lanesim.Game(lanesim.Ruleset.parse(with_value(ruleset_text, "minion.move_speed", 400)))
    with pytest.raises(ValueError, match="ruleset"):
        game.restore(faster.snapshot())


def test_the_first_melee_minions_have_exchanged_one_hit_at_tick_1558(game):
    game.step(ticks=1558)
    minions = game.minions()
    first = minions[minions["serial"] == 1]
    assert sorted(first["team"]) == [0, 1]
    # One upgrade at 0:30: 465 HP. One hit of 11 + 2% of 465.
    assert np.all(first["max_hp"] == 46_500)
    assert np.all(first["hp"] == 46_500 - 2030)
    assert np.all(first["y"] == 0)
    assert first["x"][0] == -first["x"][1]
    assert set(minions["kind"]) == {MinionKind.MELEE, MinionKind.CASTER}


def test_a_refused_command_raises_and_changes_nothing(game):
    before = game.digest()
    with pytest.raises(ValueError):
        game.step([place_minion(0, MinionKind.MELEE, 0.0, 601.0)])
    with pytest.raises(ValueError):
        game.step([place_minion(3, MinionKind.MELEE, 0.0, 0.0)])
    with pytest.raises(ValueError):
        game.step([place_minion(0, MinionKind.MELEE, float("nan"), 0.0)])
    assert game.tick == 0 and game.digest() == before


def test_a_full_team_fails_the_game_and_the_failure_is_reported(game):
    one = [place_minion(1, MinionKind.CASTER, 100.0, 0.0)]
    for _ in range(lanesim.MINIONS_PER_TEAM):
        assert game.step(one) == 1
    assert game.step(one) == 0
    assert game.failure == Failure.MINION_CAPACITY
    assert len(game.minions()) == lanesim.MINIONS_PER_TEAM
    assert game.step(ticks=10) == 0


def test_running_out_of_missile_slots_fails_the_game_and_the_failure_is_reported(ruleset_text):
    """Caster missiles at one unit per second never land, so they fill every slot."""
    text = with_value(with_value(ruleset_text, "caster.missile_speed", 1), "minion.separation_speed", 0)
    game = lanesim.Game(lanesim.Ruleset.parse(text))
    casters = [place_minion(0, MinionKind.CASTER, -300.0, 0.0) for _ in range(40)]
    # Forty launches in the step from tick 15, and room for 24 of the next forty in the step from tick 60.
    assert game.step([place_minion(1, MinionKind.SIEGE, 300.0, 0.0), *casters], ticks=300) == 60
    assert game.failure == Failure.PROJECTILE_CAPACITY
    assert np.count_nonzero(game.projectiles()["team"] == 0) == lanesim.PROJECTILES_PER_TEAM
    assert len(game.minions()) == 41
    assert game.step(ticks=10) == 0


def test_a_second_thread_cannot_enter_a_game_that_is_stepping(game):
    """The interpreter lock is released during a step, so the game guards itself."""
    refused = []
    stepping = threading.Event()
    ticks = 400_000

    def long_step():
        stepping.set()
        game.step(ticks=ticks)

    worker = threading.Thread(target=long_step)
    worker.start()
    stepping.wait()
    while worker.is_alive() and not refused:
        try:
            game.digest()
        except RuntimeError as error:
            refused.append(str(error))
    worker.join()
    assert refused and "in use" in refused[0]
    assert game.tick == ticks or game.failure != Failure.NONE
    game.digest()


def test_lanesim_does_not_import_v1():
    assert "lanegame" not in sys.modules
    assert "experiments" not in sys.modules


def test_commands_with_zero_ticks_are_refused_not_dropped(game):
    with pytest.raises(ValueError, match="at least one tick"):
        game.step([place_minion(0, MinionKind.MELEE, 0.0, 0.0)], ticks=0)
    assert game.step(ticks=0) == 0
    assert game.tick == 0 and len(game.minions()) == 0


def test_a_champion_walks_attacks_and_is_paid_for_the_kill(rules):
    game = lanesim.Game(rules)
    game.step([lanesim.place_champion(0, 0.0, 0.0), place_minion(1, MinionKind.CASTER, 400.0, 0.0)])
    champions = game.champions()
    assert champions.shape == (2,)
    assert (champions["level"] == 1).all() and (champions["alive"] == 1).all()
    assert champions["hp"][0] == 58_300 and champions["x"][1] == 9800.0
    game.step([damage_minion(1, 1, 27_000), lanesim.attack_minion(0, 1)])
    assert game.champions()["order"][0] == lanesim.Order.ATTACK
    game.step(ticks=60)
    me = game.champions()[0]
    assert (me["creep_score"], me["gold"], me["xp"]) == (1, 1400, 3100)
    assert me["order"] == lanesim.Order.NONE


def test_the_engine_refuses_an_order_for_a_target_that_does_not_exist(rules):
    game = lanesim.Game(rules)
    with pytest.raises(ValueError):
        game.step([lanesim.attack_minion(0, 99)])
    with pytest.raises(ValueError):
        game.step([lanesim.move(0, 0.0, 10_000.0)])
    with pytest.raises(ValueError):
        game.step([lanesim.stop(0), lanesim.recall(0)])
    assert game.tick == 0


def test_scripted_controllers_play_a_game_the_same_way_twice(rules):
    digests = []
    for _ in range(2):
        game = lanesim.Game(rules)
        game.step([lanesim.place_champion(0, -1800.0, 0.0), lanesim.place_champion(1, 1800.0, 0.0)])
        assert game.step(ticks=30 * 60 * 3, bots=(lanesim.BotKind.LAST_HITTER, lanesim.BotKind.PUSHER)) == 30 * 60 * 3
        assert game.champions()["creep_score"].sum() > 5
        digests.append(game.digest())
    assert digests[0] == digests[1]


def test_a_recorded_game_with_a_controller_replays_without_one(ruleset_text):
    recorder = lanesim.Recorder(ruleset_text)
    recorder.step([lanesim.place_champion(0, -1800.0, 0.0)])
    recorder.step(ticks=30 * 90, bots=(lanesim.BotKind.PUSHER, None))
    player = lanesim.Player(recorder.save())
    assert player.command_count > 5
    assert player.run_to_end() == "finished"
    assert player.digest() == recorder.digest()
