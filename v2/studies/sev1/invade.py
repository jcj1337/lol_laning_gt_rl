"""SEV1.5: whether our jungler takes the enemy's blue side, and what it should know about theirs (docs/v2/sev1.md section 7).

Our jungler stands at its red camp. It can go to the enemy's blue camp and gromp now, finish the red camp first, stay in its
own jungle, look into the enemy's jungle, place a ward and come back, or go for the bottom lane with its team.

What we expected before any value was computed:
- With the enemy jungler far away, finishing the red camp first is better, because nothing is lost by it.
- When the enemy jungler is on its way to its blue camp, going now is better than going later, or both are bad.
- With mid and bottom priority an invasion is safer.
- Seeing the enemy jungler on the far side makes an invasion pay. Seeing it close makes it a mistake.
- We guessed that the scripts would reward an invasion more than people do: they answer it only with the nearest two.
"""

from collections.abc import Mapping

import moments as m
import numpy as np
from moments import BOT, CAMP, DRAGON, MID
from playout import TICKS, Circumstance, Job, Now, Orders, Scenario, Scene, Step, clear, guard, hunt
from reading import Claim

from lanesim import rift
from lanesim.rift import PIT, RiftGame, Style

BLUE, GROMP, RED = CAMP["red_side_blue"], CAMP["red_side_gromp"], CAMP["red"]
ENTRANCE = (3300.0, -1300.0)
"""Where the river meets the enemy's blue side, 900 before the camp."""
THEIR_RED_SIDE = (CAMP["red_side_red"], CAMP["red_side_krugs"], CAMP["red_side_raptors"])
NEVER = 1500
WINDOW = 90.0
PLACES = {"wolves": 6.0, "raptors": 17.0, "krugs": 24.0}
"""Seconds from these camps of theirs to their blue camp."""

CIRCUMSTANCES = (
    Circumstance("their_jungler", ("as it was", *PLACES), known="state", neutral="raptors", chances=(0.4, 0.2, 0.2, 0.2)),
    Circumstance("shown", (False, True), neutral=False),
    Circumstance("their_path", ("their red side", "their blue side"), known="orders", neutral="their red side"),
    Circumstance("their_blue", (True, False), known="state", neutral=True, chances=(0.75, 0.25)),
    Circumstance("our_red", ("whole", "half", "gone"), neutral="whole"),
    Circumstance("wave", (-6, 0, 6), neutral=0),
    Circumstance("bot_wave", (-6, 0, 6), neutral=0),
    Circumstance("jungle_strength", (-1, 0, 1), neutral=0),
    Circumstance("health", (0.5, 0.9), neutral=0.9),
    Circumstance("their_bot_health", (0.4, 0.9), neutral=0.9),
)


def arrange(setup: rift.RiftSetup, game: RiftGame, scene: Scene, rng: np.random.Generator) -> None:
    rows = game.champions()
    was = tuple(float(v) for v in rows[m.THEIR_JUNGLE, [m.CHAMPION["x"], m.CHAMPION["y"]]])
    m.outfit(game, range(10), **m.edges(((1,), (6,), scene["jungle_strength"])))
    there = was if scene["their_jungler"] == "as it was" else setup.camps[CAMP["red_side_" + scene["their_jungler"]]]
    game.step([*m.put(setup, rng, m.in_lanes(setup, THEIR_JUNGLE=there)), *m.extra_wave(setup, MID, scene["wave"]), *m.extra_wave(setup, BOT, scene["bot_wave"])])
    m.set_camps(game, {RED: NEVER if scene["our_red"] == "gone" else 0, CAMP["krugs"]: 0, CAMP["raptors"]: 0, BLUE: 0 if scene["their_blue"] else NEVER, GROMP: 0 if scene["their_blue"] else NEVER, **dict.fromkeys(THEIR_RED_SIDE, 0), DRAGON: NEVER, PIT: NEVER})
    if scene["our_red"] == "half":
        jobs: list[Job | None] = [None] * 10
        jobs[m.OUR_JUNGLE] = clear(RED)
        game.play(6 * TICKS, jobs, styles=(Style.REACTIVE, Style.REACTIVE))
    health = dict.fromkeys(range(10), 0.9) | {m.OUR_JUNGLE: scene["health"], m.THEIR_CARRY: scene["their_bot_health"], m.THEIR_SUPPORT: scene["their_bot_health"]}
    game.step(m.health(game, health))
    m.with_mana(game, dict.fromkeys(range(10), 0.8))
    if scene["shown"]:
        m.show(game, m.THEIR_JUNGLE)


def others(setup: rift.RiftSetup, scene: Scene, plan: str) -> Orders:
    camps = (BLUE, GROMP) if scene["their_path"] == "their blue side" else THEIR_RED_SIDE
    return {m.THEIR_JUNGLE: [Step(clear(camp), 40.0, m.found_empty(camp)) for camp in camps]}


def invasion() -> list[Step]:
    """Their blue camp and gromp. The hand retreats from a stronger enemy, and the plan ends when it is hurt."""
    hurt = lambda now, seat: now.health(seat) < 0.35  # noqa: E731
    return [Step(clear(BLUE), 50.0, m.any_of(m.found_empty(BLUE), hurt)), Step(clear(GROMP), 25.0, m.any_of(m.found_empty(GROMP), hurt))]


def own_red() -> Step:
    return Step(clear(RED), 35.0, m.gone(RED))


def invade_now(setup: rift.RiftSetup, scene: Scene) -> Orders:
    return {m.OUR_JUNGLE: invasion()}


def red_first(setup: rift.RiftSetup, scene: Scene) -> Orders:
    return {m.OUR_JUNGLE: [own_red(), *invasion()]}


def own_jungle(setup: rift.RiftSetup, scene: Scene) -> Orders:
    return {m.OUR_JUNGLE: [own_red(), *(Step(clear(CAMP[name]), 35.0, m.gone(CAMP[name])) for name in ("krugs", "raptors"))]}


def look(setup: rift.RiftSetup, scene: Scene) -> Orders:
    there = setup.nearest_open(*ENTRANCE)
    return {m.OUR_JUNGLE: [Step(guard(there), 25.0, lambda now, seat: now.apart(seat, there) < 250.0, ward=there), *own_jungle(setup, scene)[m.OUR_JUNGLE]]}


def bottom(setup: rift.RiftSetup, scene: Scene) -> Orders:
    """With the carry and the support at the weaker of their two. Towers are never dived, because the scripted hand never does."""
    lookout = m.Lookout()

    def go(now: Now, seat: int) -> Job:
        victim = lookout.weaker(now)
        return guard(m.lane_of(setup, BOT).place(0.49)) if victim is None else hunt(victim % 5)

    def with_us(now: Now, seat: int) -> Job | None:
        victim = lookout.weaker(now)
        near = victim is not None and now.alive[m.OUR_JUNGLE] and now.apart(m.OUR_JUNGLE, lookout.last[victim][1]) < 2200.0
        return hunt(victim % 5) if near else None

    return {m.OUR_JUNGLE: [Step(go, 40.0, lambda now, seat: lookout.weaker(now) is None)], **{s: [Step(with_us, 40.0)] for s in (m.OUR_CARRY, m.OUR_SUPPORT)}}


PLANS: Mapping = {"invade now": invade_now, "red first, then invade": red_first, "own jungle": own_jungle, "look and leave": look, "bottom lane": bottom}

SCENARIO = Scenario("invade", 5, m.OUR_JUNGLE, (4.0, 9.0), CIRCUMSTANCES, arrange, others, PLANS, site=lambda setup, scene: setup.camps[BLUE], key=lambda scene: 25, reference="own jungle")

_THERE = {"their_blue": (True,)}
_RED_LEFT = {"our_red": ("whole", "half")}
CLAIMS = (
    Claim("I1", "With the enemy jungler far away, finishing the red camp first beats invading at once", "red first, then invade", "invade now", _THERE | _RED_LEFT | {"their_jungler": ("krugs",)}),
    Claim("I2", "Invading now gains on invading later when the enemy goes to its blue camp", "invade now", "red first, then invade", _THERE | _RED_LEFT | {"their_path": ("their blue side",)}, _THERE | _RED_LEFT | {"their_path": ("their red side",)}),
    Claim("I3", "An invasion gains more with the enemy jungler far away than close by", "invade now", "own jungle", {"their_jungler": ("krugs",)}, {"their_jungler": ("wolves",)}),
    Claim("I4", "An invasion gains more with our minions ahead in mid and bottom than behind", "invade now", "own jungle", {"wave": (6,), "bot_wave": (0, 6)}, {"wave": (-6,), "bot_wave": (0, -6)}),
    Claim("I5", "An invasion gains more when our jungler is the stronger one", "invade now", "own jungle", {"jungle_strength": (1,)}, {"jungle_strength": (-1,)}),
    Claim("I6", "An invasion of a full camp takes monsters from the enemy", "invade now", "own jungle", _THERE, measure="their monsters", second=120, sign=-1),
    Claim("I7", "An invasion of a full camp with the enemy jungler far away beats the own jungle", "invade now", "own jungle", _THERE | {"their_jungler": ("krugs",)}),
    Claim("I8", "An invasion makes our jungler die more often when the enemy jungler is close", "invade now", "own jungle", {"their_jungler": ("wolves",)}, {"their_jungler": ("krugs",)}, measure="own deaths", second=120),
    Claim("I9", "An invasion gains more XP when the enemy jungler goes to its red side", "invade now", "own jungle", _THERE | {"their_path": ("their red side",)}, _THERE | {"their_path": ("their blue side",)}, measure="xp", found=True),
    Claim("I10", "An invasion gains more gold when the enemy jungler goes to its red side", "invade now", "own jungle", _THERE | {"their_path": ("their red side",)}, _THERE | {"their_path": ("their blue side",)}, found=True),
    Claim("I11", "An invasion beats the own jungle in gold when the enemy jungler goes to its red side", "invade now", "own jungle", _THERE | {"their_path": ("their red side",)}, found=True),
    Claim("I12", "An invasion loses gold against the own jungle when the enemy jungler goes to its blue side", "invade now", "own jungle", _THERE | {"their_path": ("their blue side",)}, sign=-1, found=True),
    Claim("I13", "Going to the bottom lane loses gold against the own jungle", "bottom lane", "own jungle", sign=-1, found=True),
)
