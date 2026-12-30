"""SEV1.2: when the mid laner goes home after crashing a wave (docs/v2/sev1.md section 4).

Our wave has just reached the enemy's mid tower. The mid can go home at once, take another wave first, stay until
somebody makes it leave, or use the time in the river and the bottom lane and go home then.

What we expected before any value was computed:
- With gold for something and a full wave at their tower, going home at once is good, because little is missed.
- Against an enemy who has little HP or has just gone home, staying gains.
- Just short of a component another wave pays, because the second way home is saved.
- With a dragon soon, going home at once gains, because the champion is back in time.
- We guessed that own HP would matter more than gold: scripts in a lane with low HP retreat from every enemy.
"""

from collections.abc import Mapping

import moments as m
import numpy as np
from moments import BOT, CAMP, DRAGON, MID
from playout import HOME, Act, Circumstance, Now, Orders, Scenario, Scene, Step, farm, guard, hunt, push
from reading import Claim

from lanesim import rift
from lanesim.rift import PIT, RiftCommand, RiftGame, RiftTag

DRAGON_IN = 75
AFTER = 60.0
SET_OUT = 14.0
BOT_RIVER = (2300.0, -3900.0)
"""In the river beside the bottom lane."""

CIRCUMSTANCES = (
    Circumstance("purse", (300, 900, 1500), neutral=900),
    Circumstance("health", (0.4, 0.7, 0.95), neutral=0.7),
    Circumstance("mana", (0.2, 0.8), neutral=0.8),
    Circumstance("their_health", (0.35, 0.9), neutral=0.9),
    Circumstance("their_mid", ("in lane", "just home"), neutral="in lane"),
    Circumstance("their_jungler", ("near", "far"), known="state", neutral="far"),
    Circumstance("dragon", (False, True), neutral=False),
    Circumstance("their_bot_health", (0.45, 0.9), neutral=0.9),
    Circumstance("wave", (4, 8), neutral=8),
)


def no_wave_at_us(now: Now) -> bool:
    """A wave that just crashed leaves no enemy minions behind it, so moments with theirs on our half are left out."""
    lane = m.lane_of(now.setup, MID)
    return lane.fronts(now.minions)[1] > (lane.our_tower + lane.their_tower) / 2.0


def arrange(setup: rift.RiftSetup, game: RiftGame, scene: Scene, rng: np.random.Generator) -> None:
    m.outfit(game, range(10))
    lane = m.lane_of(setup, MID)
    home = setup.fountains[1]
    places = m.in_lanes(setup, OUR_MID=lane.place(0.51), THEIR_MID=lane.place(0.61) if scene["their_mid"] == "in lane" else home, THEIR_JUNGLE=setup.camps[CAMP["red_side_raptors" if scene["their_jungler"] == "near" else "red_side_krugs"]])
    # The wave stands at their tower, melee minions first.
    wave = [RiftCommand(RiftTag.PLACE_MINION, 0, amount=MID * 8 + (0 if n < scene["wave"] // 2 else 1), x=x, y=y) for n in range(scene["wave"]) for x, y in [setup.nearest_open(*lane.place(lane.their_tower - 0.045 - 0.004 * n))]]
    health = dict.fromkeys(range(10), 0.9) | {m.OUR_MID: scene["health"], m.THEIR_MID: scene["their_health"] if scene["their_mid"] == "in lane" else 1.0, m.THEIR_CARRY: scene["their_bot_health"], m.THEIR_SUPPORT: scene["their_bot_health"]}
    game.step([*m.put(setup, rng, places), *m.health(game, health), *m.purse(m.OUR_MID, scene["purse"]), *wave])
    m.with_mana(game, dict.fromkeys(range(10), 0.8) | {m.OUR_MID: scene["mana"]})
    m.set_camps(game, {DRAGON: DRAGON_IN if scene["dragon"] else 1500, PIT: 1500})


def others(setup: rift.RiftSetup, scene: Scene, plan: str) -> Orders:
    """Both laners in the bottom lane farm, and with a dragon three of each team go for it. Their mid does what its script says."""
    if not scene["dragon"]:
        return {}
    go = Step(m.contest(DRAGON), SET_OUT + AFTER, m.taken(DRAGON))
    out: Orders = {seat: [Step(farm(BOT), DRAGON_IN - SET_OUT), go] for seat in (m.OUR_CARRY, m.OUR_SUPPORT, m.THEIR_CARRY, m.THEIR_SUPPORT)}
    return out | {seat: [Step(None, DRAGON_IN - SET_OUT), go] for seat in (m.OUR_JUNGLE, m.THEIR_JUNGLE)} | {m.THEIR_MID: [Step(farm(MID), DRAGON_IN - SET_OUT), go]}


def back_in_lane(scene: Scene) -> Act:
    """The lane, and the dragon with the team when there is one."""
    contest, taken = m.contest(DRAGON), m.taken(DRAGON)

    def act(now: Now, seat: int) -> tuple:
        due = scene["dragon"] and DRAGON_IN - SET_OUT <= now.second <= DRAGON_IN + AFTER and not taken(now, seat)
        return contest(now, seat) if due else farm(MID)
    return act


def _home(scene: Scene) -> list[Step]:
    return [Step(HOME, 45.0, m.at_home), Step(back_in_lane(scene), 90.0)]


def under_pressure(now: Now, seat: int) -> bool:
    foes = [f for f in now.near(1 - seat // 5, now.places[seat], 1600.0) if now.seen(f)]
    return now.health(seat) < 0.4 or len(foes) >= 2


def recall_now(setup: rift.RiftSetup, scene: Scene) -> Orders:
    return {m.OUR_MID: _home(scene)}


def another_wave(setup: rift.RiftSetup, scene: Scene) -> Orders:
    return {m.OUR_MID: [Step(push(MID), 30.0, lambda now, seat: now.health(seat) < 0.3), *_home(scene)]}


def until_pressed(setup: rift.RiftSetup, scene: Scene) -> Orders:
    return {m.OUR_MID: [Step(push(MID), 8.0), Step(push(MID), 100.0, under_pressure), *_home(scene)]}


def visit_bottom(setup: rift.RiftSetup, scene: Scene) -> Orders:
    """To the river beside the bottom lane, at their carry when it stands in the open, and home."""
    def act(now: Now, seat: int) -> tuple:
        in_reach = [f for f in now.near(1, BOT_RIVER, 2500.0) if now.seen(f)]
        return hunt(3) if in_reach and now.apart(seat, BOT_RIVER) < 2500.0 else guard(BOT_RIVER)
    return {m.OUR_MID: [Step(act, 38.0, m.any_of(m.dead(m.THEIR_CARRY), lambda now, seat: now.health(seat) < 0.3)), *_home(scene)]}


PLANS: Mapping = {"home now": recall_now, "another wave": another_wave, "until pressed": until_pressed, "visit the bottom": visit_bottom}

SCENARIO = Scenario("recall", 2, m.OUR_MID, (5.0, 10.0), CIRCUMSTANCES, arrange, others, PLANS, site=lambda setup, scene: m.lane_of(setup, MID).place(0.55), key=lambda scene: 30, fits=no_wave_at_us, reference="home now")

CLAIMS = (
    Claim("R1", "After a crash with gold to spend, going home at once beats another wave", "home now", "another wave", {"purse": (900, 1500)}),
    Claim("R2", "Staying gains when the enemy mid is hurt", "another wave", "home now", {"their_mid": ("in lane",), "their_health": (0.35,)}, {"their_mid": ("in lane",), "their_health": (0.9,)}),
    Claim("R3", "Staying gains when the enemy mid has just gone home", "another wave", "home now", {"their_mid": ("just home",)}, {"their_mid": ("in lane",)}),
    Claim("R4", "Going home gains more with 1,500 gold than with 300", "home now", "another wave", {"purse": (1500,)}, {"purse": (300,)}),
    Claim("R5", "Going home gains more with little HP than with nearly full HP", "home now", "another wave", {"health": (0.4,)}, {"health": (0.95,)}),
    Claim("R6", "Going home at once gains when a dragon comes in 75 s", "home now", "another wave", {"dragon": (True,)}, {"dragon": (False,)}),
    Claim("R7", "Staying too long costs: until pressed is worse than going home at once", "until pressed", "home now", sign=-1),
    Claim("R8", "The visit to the bottom lane gains when their carry and support are hurt", "visit the bottom", "home now", {"their_bot_health": (0.45,)}, {"their_bot_health": (0.9,)}),
    Claim("R9", "Staying gains XP when the enemy mid is hurt", "another wave", "home now", {"their_mid": ("in lane",), "their_health": (0.35,)}, {"their_mid": ("in lane",), "their_health": (0.9,)}, measure="xp", found=True),
    Claim("R10", "Going home at once gains XP when a dragon comes in 75 s", "home now", "another wave", {"dragon": (True,)}, {"dragon": (False,)}, measure="xp", found=True),
    Claim("R11", "The visit to the bottom lane loses gold against going home at once", "visit the bottom", "home now", sign=-1, found=True),
    Claim("R12", "Going home at once beats another wave in XP", "home now", "another wave", measure="xp", found=True),
)
