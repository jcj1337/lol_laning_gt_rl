"""SEV1.1: what the mid laner does before a dragon (docs/v2/sev1.md section 3).

The dragon comes in 40 to 100 s. Our jungler and bottom lane go for it or not, which the mid knows. Theirs may
contest it. The mid can shove at once, ward the river and hold it from 20 s before the spawn, shove close to the spawn, farm and react, or go
home to buy. Or the whole team gives the dragon up and takes what is elsewhere.

What we expected before any value was computed:
- In a neutral scene the later shove is better than the earlier one, because the early one gives the wave back in time.
- Early priority gains when the enemies come early and when the river has to be held.
- A much stronger team loses little by farming on. A much weaker one gains by giving the dragon up.
- Priority is worth most between equal teams.
- We guessed that the scripts would weaken all of this: they farm poorly, so a wave is worth less than in real play.
"""

from collections.abc import Mapping

import moments as m
import numpy as np
from moments import BOT, CAMP, DRAGON, MID, TOP
from playout import HOME, Act, Circumstance, Now, Orders, Scenario, Scene, Step, Until, clear, farm, guard, push
from reading import Claim

from lanesim import rift
from lanesim.rift import PIT, RiftGame

AFTER = 70.0
"""Seconds after the spawn that the plans last."""
SET_OUT = 14.0
"""Seconds before the spawn at which our jungler and bottom lane leave. The way takes 11 to 15 s."""
RIVER = (1450.0, -2050.0)
"""In the river between the middle and the pit, where a mid laner waits."""
THEIR_WAY = (3300.0, -1950.0)
"""Where enemies come to the dragon from their side."""
OUR_CAMPS = ("raptors", "wolves", "blue", "gromp")

CIRCUMSTANCES = (
    Circumstance("dragon_in", (40, 70, 100), neutral=70),
    Circumstance("wave", (-6, 0, 6), neutral=0),
    Circumstance("purse", (0, 700, 1400), neutral=700),
    Circumstance("health", (0.5, 0.95), neutral=0.95),
    Circumstance("mid_strength", (-1, 0, 1), neutral=0),
    Circumstance("team_strength", (-1, 0, 1), neutral=0),
    Circumstance("our_jungler", ("near", "far"), neutral="near"),
    Circumstance("their_jungler", ("near", "far"), known="state", neutral="near"),
    Circumstance("wards", (False, True), neutral=False),
    Circumstance("bot_wave", (-6, 0, 6), neutral=0),
    Circumstance("allies", ("go", "stay"), neutral="go", chances=(0.75, 0.25)),
    Circumstance("enemies", ("stay", "go late", "go early"), known="orders", neutral="go late"),
    Circumstance("their_mid", ("stays", "goes", "clears first"), known="orders", neutral="goes"),
)


def arrange(setup: rift.RiftSetup, game: RiftGame, scene: Scene, rng: np.random.Generator) -> None:
    m.outfit(game, range(10), **m.edges(((2,), (7,), scene["mid_strength"]), ((0, 1, 3, 4), (5, 6, 8, 9), scene["team_strength"])))
    places = m.in_lanes(setup, OUR_JUNGLE=setup.camps[CAMP["red" if scene["our_jungler"] == "near" else "gromp"]], THEIR_JUNGLE=setup.camps[CAMP["red_side_gromp" if scene["their_jungler"] == "near" else "red_side_krugs"]])
    game.step([*m.put(setup, rng, places), *m.health(game, dict.fromkeys(range(10), 0.9) | {m.OUR_MID: scene["health"]}), *m.purse(m.OUR_MID, scene["purse"]), *m.extra_wave(setup, MID, scene["wave"]), *m.extra_wave(setup, BOT, scene["bot_wave"])])
    m.with_mana(game, dict.fromkeys(range(10), 0.8))
    if scene["wards"]:
        m.lay(game, 0, [RIVER, THEIR_WAY])
    m.set_camps(game, {DRAGON: scene["dragon_in"], PIT: 1500})


def their_orders(scene: Scene) -> Orders:
    """Three go, or nobody. A mid laner whose team stays does not go alone."""
    spawn = float(scene["dragon_in"])
    end = Step(m.contest(DRAGON), AFTER, m.taken(DRAGON))
    if scene["enemies"] == "stay":
        return {m.THEIR_JUNGLE: [Step(clear(CAMP["red_side_red"]), spawn + AFTER)], **{s: [Step(farm(BOT), spawn + AFTER)] for s in (m.THEIR_CARRY, m.THEIR_SUPPORT)}, m.THEIR_MID: [Step(farm(MID), spawn + AFTER)]}
    ahead = 30.0 if scene["enemies"] == "go early" else SET_OUT
    out: Orders = {m.THEIR_JUNGLE: [Step(None, spawn - ahead), end], **{s: [Step(farm(BOT), spawn - ahead), end] for s in (m.THEIR_CARRY, m.THEIR_SUPPORT)}}
    out[m.THEIR_MID] = {"stays": [Step(farm(MID), spawn + AFTER)], "goes": [Step(farm(MID), spawn - SET_OUT), end], "clears first": [Step(farm(MID), spawn - SET_OUT), Step(push(MID), 25.0, m.held_off(MID, 1)), end]}[scene["their_mid"]]
    return out


def others(setup: rift.RiftSetup, scene: Scene, plan: str) -> Orders:
    spawn = float(scene["dragon_in"])
    if scene["allies"] == "go":
        go = Step(m.contest(DRAGON), SET_OUT + AFTER, m.taken(DRAGON))
        ours: Orders = {m.OUR_JUNGLE: [Step(None, spawn - SET_OUT), go], **{s: [Step(farm(BOT), spawn - SET_OUT), go] for s in (m.OUR_CARRY, m.OUR_SUPPORT)}}
    else:
        ours = {m.OUR_JUNGLE: own_camps(), **{s: [Step(farm(BOT), spawn + AFTER)] for s in (m.OUR_CARRY, m.OUR_SUPPORT)}}
    return ours | their_orders(scene)


def own_camps() -> list[Step]:
    return [Step(clear(CAMP[name]), 35.0, m.gone(CAMP[name])) for name in OUR_CAMPS]


def join(scene: Scene) -> Act:
    """With the team at the dragon. When the team stays away, a mid laner that went alone would die, so it farms."""
    contest = m.contest(DRAGON)

    def act(now: Now, seat: int) -> tuple:
        return contest(now, seat) if scene["allies"] == "go" else farm(MID)
    return act


def shove_now(setup: rift.RiftSetup, scene: Scene) -> Orders:
    spawn = scene["dragon_in"]
    river = setup.nearest_open(*RIVER)

    def until(second: float) -> Until:
        return lambda now, seat: now.second >= second
    return {m.OUR_MID: [Step(push(MID), min(spawn - 10.0, 45.0), m.crashed(MID)), Step(guard(river), 12.0, lambda now, seat: now.apart(seat, river) < 300.0, ward=river),
                        Step(farm(MID), 1e9, until(spawn - 20.0)), Step(guard(river), 1e9, until(spawn - 2.0)), Step(join(scene), AFTER, m.taken(DRAGON))]}


def shove_later(setup: rift.RiftSetup, scene: Scene) -> Orders:
    spawn = float(scene["dragon_in"])
    return {m.OUR_MID: [Step(farm(MID), max(spawn - 38.0, 0.0)), Step(push(MID), 26.0, m.crashed(MID)), Step(join(scene), 14.0 + AFTER, m.taken(DRAGON))]}


def farm_and_react(setup: rift.RiftSetup, scene: Scene) -> Orders:
    return {m.OUR_MID: [Step(farm(MID), float(scene["dragon_in"])), Step(join(scene), AFTER, m.taken(DRAGON))]}


def go_home(setup: rift.RiftSetup, scene: Scene) -> Orders:
    spawn = scene["dragon_in"]
    return {m.OUR_MID: [Step(HOME, 40.0, m.at_home), Step(farm(MID), 1e9, lambda now, seat: now.second >= spawn - 14), Step(join(scene), 14.0 + AFTER, m.taken(DRAGON))]}


def concede(setup: rift.RiftSetup, scene: Scene) -> Orders:
    whole = scene["dragon_in"] + AFTER
    return {m.OUR_MID: [Step(farm(MID), whole)], m.OUR_TOP: [Step(farm(TOP), whole)], m.OUR_JUNGLE: own_camps(), **{s: [Step(push(BOT), whole)] for s in (m.OUR_CARRY, m.OUR_SUPPORT)}}


PLANS: Mapping = {"shove now": shove_now, "shove later": shove_later, "farm and react": farm_and_react, "go home": go_home, "concede": concede}

SCENARIO = Scenario("priority", 1, m.OUR_MID, (6.5, 12.0), CIRCUMSTANCES, arrange, others, PLANS, site=lambda setup, scene: setup.camps[DRAGON], key=lambda scene: scene["dragon_in"] - 5, reference="farm and react")

_GO = {"allies": ("go",)}
_CONTESTED = {"enemies": ("go late", "go early")}
CLAIMS = (
    Claim("P1", "In neutral scenes the shove close to the spawn beats the shove at once", "shove later", "shove now", _GO | {"mid_strength": (0,), "team_strength": (0,)}),
    Claim("P2", "Priority helps to get the dragon: a later shove takes more dragons than farming and reacting", "shove later", "farm and react", _GO, measure="dragons"),
    Claim("P3", "The shove at once gains on the later one when the enemies come early", "shove now", "shove later", _GO | {"enemies": ("go early",)}, _GO | {"enemies": ("stay", "go late")}),
    Claim("P4", "A much stronger team needs priority less than an equal one", "shove later", "farm and react", _GO | {"team_strength": (1,)}, _GO | {"team_strength": (0,)}, sign=-1),
    Claim("P5", "A much weaker team gains more by conceding than an equal one", "concede", "shove later", _GO | {"team_strength": (-1,)}, _GO | {"team_strength": (0,)}),
    Claim("P6", "A much weaker team is better off conceding than contesting", "concede", "shove later", _GO | {"team_strength": (-1,)}),
    Claim("P7", "Going home with 1,400 gold gains on farming, compared with going home without gold", "go home", "farm and react", {"purse": (1400,)}, {"purse": (0,)}),
    Claim("P9", "Priority from the crash on takes more dragons than farming and reacting when the enemies contest", "shove now", "farm and react", _GO | _CONTESTED, measure="dragons", found=True),
    Claim("P10", "Going home early and being back at the pit takes more dragons than farming and reacting when the enemies contest", "go home", "farm and react", _GO | _CONTESTED, measure="dragons", found=True),
    Claim("P11", "Conceding gains gold on contesting", "concede", "farm and react", _GO | _CONTESTED, found=True),
    Claim("P12", "Conceding gains more gold for a weaker team than for a stronger one", "concede", "farm and react", _GO | _CONTESTED | {"team_strength": (-1,)}, _GO | _CONTESTED | {"team_strength": (1,)}, found=True),
    Claim("P13", "The shove at once costs XP against farming and reacting", "shove now", "farm and react", measure="xp", sign=-1, found=True),
    Claim("P8", "Priority is worth more when the enemies contest than when they stay away", "shove later", "farm and react", _GO | {"enemies": ("go late", "go early")}, _GO | {"enemies": ("stay",)}),
)
