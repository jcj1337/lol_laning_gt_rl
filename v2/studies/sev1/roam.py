"""SEV1.3: whether the mid laner goes to the bottom lane, and when (docs/v2/sev1.md section 5).

The mid can shove its wave and go, leave the wave and go now, stay and farm, or step into the river out of sight and
come back. Their carry and support stand somewhere between the towers, hurt or not, and may be about to leave.

What we expected before any value was computed:
- With time, shoving first is better, because the wave is not lost.
- When the targets leave soon, going now is better.
- A mid laner who is losing the lane gives up less by going.
- A losing team might gain from the higher risk of a roam in chances to win, not in gold. We had no guess about the size.
- Enemies near our tower are better targets than enemies near theirs.
"""

from collections.abc import Mapping

import moments as m
import numpy as np
from moments import BOT, CAMP, DRAGON, MID
from playout import HOME, Circumstance, Job, Now, Orders, Scenario, Scene, Step, farm, guard, hunt, push
from reading import Claim

from lanesim import rift
from lanesim.rift import PIT, RiftGame

WHERE = {"at our tower": 0.415, "in the middle": 0.49, "at their tower": 0.565}
FOG = (1450.0, -2050.0)
"""In the river below the middle. An enemy in the mid lane does not see it."""
WINDOW = 75.0
"""Seconds that the bottom lane keeps to the scene's orders."""

CIRCUMSTANCES = (
    Circumstance("targets", tuple(WHERE), neutral="in the middle"),
    Circumstance("their_bot_health", (0.4, 0.9), neutral=0.9),
    Circumstance("our_bot_health", (0.45, 0.9), neutral=0.9),
    Circumstance("they_leave_in", (15, 75), known="orders", neutral=75),
    Circumstance("their_mid", ("farms", "pushes", "follows"), known="orders", neutral="farms"),
    Circumstance("wave", (-6, 0, 6), neutral=0),
    Circumstance("their_jungler", ("near", "far"), known="state", neutral="far"),
    Circumstance("mid_strength", (-1, 0, 1), neutral=0),
    Circumstance("team_strength", (-1, 0, 1), neutral=0),
    Circumstance("they_are_warned", (False, True), known="state", neutral=False, chances=(0.65, 0.35)),
)


def arrange(setup: rift.RiftSetup, game: RiftGame, scene: Scene, rng: np.random.Generator) -> None:
    m.outfit(game, range(10), **m.edges(((2,), (7,), scene["mid_strength"]), ((0, 1, 3, 4), (5, 6, 8, 9), scene["team_strength"])))
    bot, at = m.lane_of(setup, BOT), WHERE[scene["targets"]]
    places = m.in_lanes(setup, OUR_CARRY=bot.place(at - 0.07), OUR_SUPPORT=bot.place(at - 0.065), THEIR_CARRY=bot.place(at + 0.015), THEIR_SUPPORT=bot.place(at + 0.01),
                        THEIR_JUNGLE=setup.camps[CAMP["red_side_gromp" if scene["their_jungler"] == "near" else "red_side_krugs"]], OUR_JUNGLE=setup.camps[CAMP["gromp"]])
    health = dict.fromkeys(range(10), 0.9) | dict.fromkeys((m.OUR_CARRY, m.OUR_SUPPORT), scene["our_bot_health"]) | dict.fromkeys((m.THEIR_CARRY, m.THEIR_SUPPORT), scene["their_bot_health"])
    bot_wave = {"at our tower": -6, "in the middle": 0, "at their tower": 6}[scene["targets"]]
    game.step([*m.put(setup, rng, places, 60.0), *m.health(game, health), *m.extra_wave(setup, MID, scene["wave"]), *m.extra_wave(setup, BOT, bot_wave)])
    m.with_mana(game, dict.fromkeys(range(10), 0.8))
    m.set_camps(game, {DRAGON: 1500, PIT: 1500})


def roam(seconds: float, lookout: m.Lookout) -> Step:
    """Walks to the bottom lane and goes for the weaker of the two, until our team no longer sees either."""
    def act(now: Now, seat: int) -> Job:
        aim = lookout.weaker(now)
        return guard(m.lane_of(now.setup, BOT).place(0.49)) if aim is None else hunt(aim % 5)

    return Step(act, seconds, lambda now, seat: lookout.weaker(now) is None)


def others(setup: rift.RiftSetup, scene: Scene, plan: str) -> Orders:
    mid, bot, lookout = m.lane_of(setup, MID), m.lane_of(setup, BOT), m.Lookout()

    def with_us(now: Now, seat: int) -> Job:
        """Our two farm until the mid laner is close, and then go for the same target."""
        aim = lookout.weaker(now)
        near = now.alive[m.OUR_MID] and aim is not None and now.apart(m.OUR_MID, lookout.last[aim][1]) < 2200.0
        return hunt(aim % 5) if near else farm(BOT)

    def warned(now: Now, seat: int) -> Job:
        """Their two go back to their tower while our mid laner is on its way, when a ward of theirs shows it."""
        coming = now.alive[m.OUR_MID] and now.apart(m.OUR_MID, mid.place(0.48)) > 1300.0 and now.apart(m.OUR_MID, bot.place(0.49)) < 5500.0
        return guard(bot.place(0.615)) if scene["they_are_warned"] and coming else farm(BOT)

    def follows(now: Now, seat: int) -> Job:
        gone = now.alive[m.OUR_MID] and now.second >= 5 and now.apart(m.OUR_MID, mid.place(0.48)) > 2000.0 and now.apart(m.OUR_MID, bot.place(0.49)) < 5500.0
        return roam_of_theirs(now) if gone else farm(MID)

    def roam_of_theirs(now: Now) -> Job:
        return hunt(m.OUR_MID) if now.seen(m.OUR_MID) and now.apart(m.THEIR_MID, now.places[m.OUR_MID]) < 2500.0 else guard(bot.place(0.52))

    leave = float(scene["they_leave_in"])
    out: Orders = {s: [Step(with_us, WINDOW)] for s in (m.OUR_CARRY, m.OUR_SUPPORT)}
    out |= {s: [Step(warned, leave), Step(HOME, 40.0, m.at_home)] if leave < WINDOW else [Step(warned, WINDOW)] for s in (m.THEIR_CARRY, m.THEIR_SUPPORT)}
    return out | {m.THEIR_MID: [Step({"farms": farm(MID), "pushes": push(MID), "follows": follows}[scene["their_mid"]], WINDOW)]}


def shove_then_roam(setup: rift.RiftSetup, scene: Scene) -> Orders:
    lookout = m.Lookout()
    return {m.OUR_MID: [Step(lookout.during(push(MID)), 20.0, m.crashed(MID)), roam(50.0, lookout), Step(farm(MID), 30.0)]}


def roam_now(setup: rift.RiftSetup, scene: Scene) -> Orders:
    return {m.OUR_MID: [roam(50.0, m.Lookout()), Step(farm(MID), 50.0)]}


def stay(setup: rift.RiftSetup, scene: Scene) -> Orders:
    return {m.OUR_MID: [Step(farm(MID), 100.0)]}


def threaten(setup: rift.RiftSetup, scene: Scene) -> Orders:
    return {m.OUR_MID: [Step(guard(FOG), 18.0), Step(farm(MID), 82.0)]}


PLANS: Mapping = {"shove, then roam": shove_then_roam, "roam now": roam_now, "stay": stay, "threaten": threaten}

SCENARIO = Scenario("roam", 3, m.OUR_MID, (5.0, 10.0), CIRCUMSTANCES, arrange, others, PLANS, site=lambda setup, scene: m.lane_of(setup, BOT).place(WHERE[scene["targets"]]), key=lambda scene: 20, reference="stay")

CLAIMS = (
    Claim("M1", "When the targets have time, shoving first beats going now", "shove, then roam", "roam now", {"they_leave_in": (75,)}),
    Claim("M2", "Going now gains on shoving first when the targets leave in 15 s", "roam now", "shove, then roam", {"they_leave_in": (15,)}, {"they_leave_in": (75,)}),
    Claim("M3", "Roaming gains more on hurt targets", "roam now", "stay", {"their_bot_health": (0.4,)}, {"their_bot_health": (0.9,)}),
    Claim("M4", "Roaming gains more on targets at our tower than at theirs", "roam now", "stay", {"targets": ("at our tower",)}, {"targets": ("at their tower",)}),
    Claim("M5", "A mid laner who loses the lane gains more by going than one who wins it", "roam now", "stay", {"mid_strength": (-1,)}, {"mid_strength": (1,)}),
    Claim("M6", "A roam pays less when the enemy mid follows", "roam now", "stay", {"their_mid": ("follows",)}, {"their_mid": ("farms",)}, sign=-1),
    Claim("M7", "A roam pays less when the targets are warned", "roam now", "stay", {"they_are_warned": (True,)}, {"they_are_warned": (False,)}, sign=-1),
    Claim("M8", "With hurt targets in the open, a roam beats staying", "roam now", "stay", {"their_bot_health": (0.4,), "targets": ("at our tower", "in the middle"), "they_leave_in": (75,)}),
    Claim("M9", "A roam at once loses gold against staying", "roam now", "stay", sign=-1, found=True),
    Claim("M10", "A roam after a shove loses gold against staying", "shove, then roam", "stay", sign=-1, found=True),
    Claim("M11", "A roam at once kills more enemies than staying", "roam now", "stay", measure="their deaths", second=120, found=True),
    Claim("M12", "Shoving first loses less XP than going at once", "shove, then roam", "roam now", measure="xp", found=True),
)
