"""SEV1.4: an early fight for the scuttler in the river, and who has more champions there first (docs/v2/sev1.md section 6).

The first scuttler comes at 2:55. Both junglers go for the lower one. The mid laner can go at once, finish the wave
and go, stay and push, or come close without committing. The enemy mid answers after 0 to 10 s, does not answer, or
goes first. That sets how long our two are alone with their jungler.

What we expected before any value was computed:
- Going now gains more, the longer the enemy mid takes to answer. After about 5 s most of it is reached.
- It gains even without a kill, by the scuttler and by what the enemy jungler does not get.
- Without a scuttler there is less to win, so the wave comes first.
- A stronger enemy mid makes going worse.
"""

from collections.abc import Mapping

import moments as m
import numpy as np
from moments import MID
from playout import Act, Circumstance, Now, Orders, Scenario, Scene, Step, farm, guard, push
from reading import Claim

from lanesim import rift
from lanesim.rift import RiftGame

SCUTTLER, UPPER = 13, 12
CLOSE = (1700.0, -1150.0)
"""On the way from the middle to the lower scuttler, about 1,700 before it."""
WINDOW = 50.0
STRONGER = (1, 400)
"""At three minutes a level and 400 gold are a clear lead already."""
STAYS, FIRST = 99, -5
"""FIRST: the enemy mid is halfway to the scuttler when we decide, which puts it there about 4 s before a mid laner that goes now."""
OFF_THE_LANE = 700.0
"""Whoever is so far from the line of the middle lane has left it. Pushing up and down the lane does not count."""

CIRCUMSTANCES = (
    Circumstance("they_answer_in", (FIRST, 0, 3, 5, 10, STAYS), known="orders", neutral=5),
    Circumstance("scuttler", (True, False), neutral=True, chances=(0.75, 0.25)),
    Circumstance("wave", (-5, 0, 5), neutral=0),
    Circumstance("mid_strength", (-1, 0, 1), neutral=0),
    Circumstance("jungle_strength", (-1, 0, 1), neutral=0),
    Circumstance("our_jungler_health", (0.5, 0.9), neutral=0.9),
    Circumstance("their_jungler_health", (0.5, 0.9), known="state", neutral=0.9),
    Circumstance("their_jungler", ("fights on", "leaves when outnumbered"), known="orders", neutral="leaves when outnumbered"),
)


def arrange(setup: rift.RiftSetup, game: RiftGame, scene: Scene, rng: np.random.Generator) -> None:
    m.outfit(game, range(10), **m.edges(((2,), (7,), scene["mid_strength"]), ((1,), (6,), scene["jungle_strength"]), stronger=STRONGER))
    x, y = setup.camps[SCUTTLER]
    places = m.in_lanes(setup, OUR_JUNGLE=(x - 1100.0, y - 500.0), THEIR_JUNGLE=(x + 500.0, y + 1100.0))
    if scene["they_answer_in"] == FIRST:
        lane = places[m.THEIR_MID]
        places[m.THEIR_MID] = (lane[0] + 0.45 * (x - lane[0]), lane[1] + 0.45 * (y - lane[1]))
    health = dict.fromkeys(range(10), 0.9) | {m.OUR_JUNGLE: scene["our_jungler_health"], m.THEIR_JUNGLE: scene["their_jungler_health"]}
    game.step([*m.put(setup, rng, places, 60.0), *m.health(game, health), *m.extra_wave(setup, MID, scene["wave"])])
    m.with_mana(game, dict.fromkeys(range(10), 0.8))
    m.set_camps(game, {SCUTTLER: 0 if scene["scuttler"] else 1500, UPPER: 1500})


def after_us(seconds: float, act: Act) -> Act:
    """What an enemy does once our mid laner has been on its way for so many seconds. Until then it farms."""
    left: list[int] = []

    def rule(now: Now, seat: int) -> tuple:
        off = np.hypot(*(m.lane_of(now.setup, MID).points - np.array(now.places[m.OUR_MID])).T).min()
        if not left and now.alive[m.OUR_MID] and off > OFF_THE_LANE:
            left.append(now.second)
        # It took 2 s to walk so far, and those count.
        return act(now, seat) if left and now.second >= left[0] - 2 + seconds else farm(MID)
    return rule


def others(setup: rift.RiftSetup, scene: Scene, plan: str) -> Orders:
    fight, answer = m.contest(SCUTTLER), scene["they_answer_in"]
    stands = m.contest(SCUTTLER, 0.0 if scene["their_jungler"] == "fights on" else 0.8)
    mid = {STAYS: farm(MID), FIRST: fight}.get(answer) or after_us(float(answer), fight)
    return {m.OUR_JUNGLE: [Step(fight, WINDOW)], m.THEIR_JUNGLE: [Step(stands, WINDOW)], m.THEIR_MID: [Step(mid, WINDOW)]}


def over(now: Now, seat: int) -> bool:
    """The scuttler is gone and no enemy is left near it."""
    pit = now.setup.camps[SCUTTLER]
    return now.apart(seat, pit) < 1200.0 and now.camps[SCUTTLER, 0] == 0 and not any(now.seen(f) for f in now.near(1, pit, 1900.0))


def rotate_now(setup: rift.RiftSetup, scene: Scene) -> Orders:
    return {m.OUR_MID: [Step(m.contest(SCUTTLER), 40.0, over), Step(farm(MID), 40.0)]}


def wave_first(setup: rift.RiftSetup, scene: Scene) -> Orders:
    return {m.OUR_MID: [Step(push(MID), 12.0, m.crashed(MID)), Step(m.contest(SCUTTLER), 38.0, over), Step(farm(MID), 30.0)]}


def stay(setup: rift.RiftSetup, scene: Scene) -> Orders:
    return {m.OUR_MID: [Step(push(MID), 80.0)]}


def come_close(setup: rift.RiftSetup, scene: Scene) -> Orders:
    return {m.OUR_MID: [Step(guard(CLOSE), 15.0), Step(farm(MID), 65.0)]}


PLANS: Mapping = {"go now": rotate_now, "wave first": wave_first, "stay": stay, "come close": come_close}

SCENARIO = Scenario("skirmish", 4, m.OUR_MID, (2.7, 3.2), CIRCUMSTANCES, arrange, others, PLANS, site=lambda setup, scene: setup.camps[SCUTTLER], key=lambda scene: 12, reference="stay")

CLAIMS = (
    Claim("S1", "Going now gains more when the enemy mid takes 5 s or more than when it answers at once or goes first", "go now", "stay", {"they_answer_in": (5, 10, STAYS)}, {"they_answer_in": (FIRST, 0)}),
    Claim("S2", "Going now beats staying when the enemy mid stays or comes 5 s or more later", "go now", "stay", {"they_answer_in": (5, 10, STAYS), "scuttler": (True,)}),
    Claim("S3", "Going now gives our team more of the river's monsters than staying", "go now", "stay", {"scuttler": (True,)}, measure="gold from monsters", second=60),
    Claim("S4", "Going now gains more with a scuttler than without one", "go now", "stay", {"scuttler": (True,)}, {"scuttler": (False,)}),
    Claim("S5", "Going now gains less against a stronger enemy mid", "go now", "stay", {"mid_strength": (-1,)}, {"mid_strength": (1,)}, sign=-1),
    Claim("S6", "With their wave at our tower, finishing the wave first gains on going now", "wave first", "go now", {"wave": (-5,)}, {"wave": (5,)}),
    Claim("S7", "Staying earns the mid laner itself more minions than going now", "stay", "go now", measure="own minions", second=120),
    Claim("S8", "Going now gains more when the enemy jungler is hurt", "go now", "stay", {"their_jungler_health": (0.5,)}, {"their_jungler_health": (0.9,)}),
    Claim("S9", "Coming close gains XP on staying", "come close", "stay", measure="xp", found=True),
    Claim("S10", "Coming close gains more when the enemy mid takes 3 or 5 s than when it goes first", "come close", "stay", {"they_answer_in": (3, 5)}, {"they_answer_in": (FIRST,)}, found=True),
    Claim("S11", "Going now loses against staying when the enemy mid is already on its way", "go now", "stay", {"they_answer_in": (FIRST,)}, sign=-1, found=True),
    Claim("S12", "Going now gains more when the enemy mid takes 3 or 5 s than when it takes 10 s or never comes", "go now", "stay", {"they_answer_in": (3, 5)}, {"they_answer_in": (10, STAYS)}, found=True),
    Claim("S13", "Going now gains more XP with our wave at their tower than with theirs at ours", "go now", "stay", {"wave": (5,)}, {"wave": (-5,)}, measure="xp", found=True),
)
