"""The situations and alternatives of the first macro decisions (docs/v2/macro_curriculum.md).

Committed before any value was computed from them. A situation is a recipe: a quiet game to 8:20, then
sandbox commands. "Us" is the blue team. Every situation has two versions that differ in one
circumstance, and the usual advice was written down for both, with the version where we expect it to
fail. An expectation is a guess, and the runs may contradict it.

An alternative is a list of steps for some of our champions. A step ends after a time, or when a camp is
dead. A champion without a step does what its team's policy says.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from lanesim import rift
from lanesim.rift import BOT, CAMP_NAMES, DRAGON, MID, PIT, TOP, RiftCommand, RiftGame, RiftTag, Task
from lanesim.rift.rewards import CHAMPION

Job = tuple[Task, int, float, float]
Place = tuple[float, float]

TICKS_PER_SECOND = 30
START = 500 * TICKS_PER_SECOND
"""8:20. The first dragon has been there since 5:00 and the grubs since 8:00."""
OUR_TOP, OUR_JUNGLE, OUR_MID, OUR_CARRY, OUR_SUPPORT = range(5)
THEIR_TOP, THEIR_JUNGLE, THEIR_MID, THEIR_CARRY, THEIR_SUPPORT = range(5, 10)
RAPTORS, OUR_RED, OUR_KRUGS = CAMP_NAMES.index("blue_side_raptors"), CAMP_NAMES.index("blue_side_red"), CAMP_NAMES.index("blue_side_krugs")
THEIR_BLUE, THEIR_GROMP = CAMP_NAMES.index("red_side_blue"), CAMP_NAMES.index("red_side_gromp")


@dataclass(frozen=True)
class Step:
    job: Job
    seconds: float = 120.0
    until_dead: int | None = None
    """The step ends early when this camp has no monster left."""


def farm(lane: int) -> Job:
    return (Task.FARM, lane, 0.0, 0.0)


def push(lane: int) -> Job:
    return (Task.PUSH, lane, 0.0, 0.0)


def hunt(enemy: int) -> Job:
    return (Task.HUNT, enemy, 0.0, 0.0)


def guard(place: Place) -> Job:
    return (Task.GUARD, 0, *place)


HOME: Job = (Task.REST, 0, 0.0, 0.0)


def kill(camp: int, seconds: float = 120.0) -> Step:
    return Step((Task.CLEAR, camp, 0.0, 0.0), seconds, until_dead=camp)


Steps = dict[int, list[Step]]


def together(seats: tuple[int, ...], *steps: Step) -> Steps:
    return {seat: list(steps) for seat in seats}


@dataclass(frozen=True)
class Situation:
    name: str
    decision: str
    level: str
    """The level of the curriculum that the decision belongs to."""
    circumstance: str
    commands: Callable[["Board"], list[RiftCommand]]
    options: dict[str, Steps]
    advice: str
    """The option that usual advice names, applied without looking at the circumstance."""
    expected: str
    """The option that we expected to be best here before any run."""
    enemy: Steps = field(default_factory=dict)
    """What the situation makes some enemies do for a while, the same in every branch."""


class Board:
    """The game at 8:20 and what a recipe needs to know about it."""

    def __init__(self, game: RiftGame, rng: np.random.Generator) -> None:
        self.game = game
        self.setup = game.setup
        self.rng = rng

    def along(self, lane: int, share: float) -> Place:
        """The place at this share of the way from our end of a lane to theirs."""
        path = np.array(self.setup.lane_path(0, lane))
        lengths = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
        at = share * lengths[-1]
        return float(np.interp(at, lengths, path[:, 0])), float(np.interp(at, lengths, path[:, 1]))

    def put(self, seat: int, place: Place, health: float = 0.85) -> list[RiftCommand]:
        """Puts a champion down, up to 150 units beside the place, with this share of its HP."""
        x, y = self.setup.nearest_open(*(np.array(place) + self.rng.uniform(-150.0, 150.0, 2)))
        most = self.game.champions()[seat, CHAMPION["max_hp"]]
        return [RiftCommand(RiftTag.PLACE_CHAMPION, seat // 5, seat % 5, x=x, y=y), RiftCommand(RiftTag.SET_HP, seat // 5, seat % 5, amount=int(most * health * 100))]

    def in_lanes(self, left_out: tuple[int, ...] = (), hurt: tuple[int, ...] = ()) -> list[RiftCommand]:
        """The laners of both teams stand 500 to 700 units behind the middle of their lanes, the junglers beside their red camps.

        Everybody has 85% HP, and those who are hurt 45%. Our two lower camps are there, so that a jungler
        who gives something up has work.
        """
        spots = {OUR_TOP: self.along(TOP, 0.47), OUR_MID: self.along(MID, 0.46), OUR_CARRY: self.along(BOT, 0.47), OUR_SUPPORT: self.along(BOT, 0.475),
                 THEIR_TOP: self.along(TOP, 0.53), THEIR_MID: self.along(MID, 0.54), THEIR_CARRY: self.along(BOT, 0.53), THEIR_SUPPORT: self.along(BOT, 0.525),
                 OUR_JUNGLE: self.setup.camps[OUR_RED], THEIR_JUNGLE: self.setup.camps[CAMP_NAMES.index("red_side_red")]}
        put = [c for seat, spot in spots.items() if seat not in left_out for c in self.put(seat, spot, 0.45 if seat in hurt else 0.85)]
        return [*put, *self.camps_ready(OUR_RED, OUR_KRUGS)]

    def wave(self, team: int, lane: int, share: float, melee: int = 5, ranged: int = 5) -> list[RiftCommand]:
        """Extra minions of a team, in a row that begins at this share of the lane."""
        back = -0.004 if team == 0 else 0.004
        kinds = [0] * melee + [1] * ranged
        spots = [self.setup.nearest_open(*self.along(lane, share + back * n)) for n in range(len(kinds))]
        return [RiftCommand(RiftTag.PLACE_MINION, team, amount=lane * 8 + kind, x=x, y=y) for kind, (x, y) in zip(kinds, spots, strict=True)]

    def camps_ready(self, *camps: int) -> list[RiftCommand]:
        """Lets these camps be there now. A camp that lives stays as it is."""
        alive = self.game.camps()[:, 0] > 0
        return [RiftCommand(RiftTag.SPAWN_CAMP, 0, serial=c) for c in camps if not alive[c]]

    def dragon_in(self, seconds: float) -> list[RiftCommand]:
        """The dragon appears so many seconds from now, both teams know it, and the grubs are gone."""
        now = self.game.tick * 1000 // TICKS_PER_SECOND
        there = [RiftCommand(RiftTag.CLEAR_CAMP, 0, serial=c) for c in (DRAGON, PIT) if self.game.camps()[c, 0] > 0]
        return [*there, RiftCommand(RiftTag.SET_SPAWN_TIMES, 0, serial=DRAGON, amount=int(now + seconds * 1000))]

    def dragon_and_grubs(self) -> list[RiftCommand]:
        """Both are there. Quiet play has left them alone since they appeared."""
        if (self.game.camps()[[DRAGON, PIT], 0] == 0).any():
            raise RuntimeError("the dragon or the grubs are missing from a quiet game")
        return []

    def no_objective(self) -> list[RiftCommand]:
        """Nothing to fight over for four minutes, as after a dragon that somebody killed a minute ago."""
        return self.dragon_in(240.0)


# Between the dragon and our red camp, and its mirror image on their side.
OUR_SIDE_OF_THE_DRAGON = (1500.0, -3400.0)
THEIR_SIDE_OF_THE_DRAGON = (3500.0, -2100.0)
OUR_BOTTOM_TOWER = (3093.0, -6423.0)

BOTTOM_HALF = (OUR_JUNGLE, OUR_MID, OUR_CARRY, OUR_SUPPORT)


def wave_or_camp(at_our_tower: bool) -> Callable[[Board], list[RiftCommand]]:
    def commands(b: Board) -> list[RiftCommand]:
        jungler_far_away = b.put(OUR_JUNGLE, b.setup.camps[CAMP_NAMES.index("blue_side_gromp")])
        return [*b.in_lanes(left_out=(OUR_JUNGLE, OUR_MID)), *jungler_far_away, *b.put(OUR_MID, b.along(MID, 0.36)), *b.camps_ready(RAPTORS), *b.no_objective(),
                *(b.wave(1, MID, 0.40) if at_our_tower else [])]
    return commands


def before_the_dragon(seconds: float, hurt: bool) -> Callable[[Board], list[RiftCommand]]:
    def commands(b: Board) -> list[RiftCommand]:
        three = (OUR_MID, OUR_CARRY, OUR_SUPPORT) if hurt else ()
        return [*b.in_lanes(hurt=three), *(RiftCommand(RiftTag.GIVE_GOLD, 0, seat, amount=130_000) for seat in three), *b.dragon_in(seconds)]
    return commands


def enemy_on_the_way(b: Board) -> list[RiftCommand]:
    theirs = [c for seat in (THEIR_JUNGLE, THEIR_MID, THEIR_CARRY, THEIR_SUPPORT) for c in b.put(seat, THEIR_SIDE_OF_THE_DRAGON)]
    return [*b.in_lanes(left_out=(THEIR_JUNGLE, THEIR_MID, THEIR_CARRY, THEIR_SUPPORT)), *theirs, *b.dragon_in(1.0)]


def enemy_at_the_dragon(two_at_home: bool) -> Callable[[Board], list[RiftCommand]]:
    def commands(b: Board) -> list[RiftCommand]:
        theirs = [c for seat in (THEIR_JUNGLE, THEIR_MID, THEIR_CARRY, THEIR_SUPPORT) for c in b.put(seat, THEIR_SIDE_OF_THE_DRAGON)]
        ours = [c for seat in BOTTOM_HALF for c in b.put(seat, b.setup.fountains[0] if two_at_home and seat in (OUR_MID, OUR_CARRY) else OUR_SIDE_OF_THE_DRAGON)]
        return [*b.in_lanes(left_out=(THEIR_JUNGLE, THEIR_MID, THEIR_CARRY, THEIR_SUPPORT, *BOTTOM_HALF)), *theirs, *ours, *b.dragon_and_grubs()]
    return commands


def bottom_lane_from_mid(good: bool) -> Callable[[Board], list[RiftCommand]]:
    def commands(b: Board) -> list[RiftCommand]:
        out = b.in_lanes(left_out=(THEIR_CARRY, THEIR_SUPPORT, OUR_CARRY, OUR_SUPPORT)) + b.no_objective()
        if good:
            out += [c for seat in (THEIR_CARRY, THEIR_SUPPORT) for c in b.put(seat, b.along(BOT, 0.40), 0.60)]
            out += [c for seat in (OUR_CARRY, OUR_SUPPORT) for c in b.put(seat, b.along(BOT, 0.34))]
            out += b.wave(1, BOT, 0.38) + b.wave(0, MID, 0.60)
        else:
            out += [c for seat in (THEIR_CARRY, THEIR_SUPPORT) for c in b.put(seat, b.along(BOT, 0.64))]
            out += [c for seat in (OUR_CARRY, OUR_SUPPORT) for c in b.put(seat, b.along(BOT, 0.56))]
            out += b.wave(0, BOT, 0.60) + b.wave(1, MID, 0.40)
        return out
    return commands


def their_mid_roams(our_wave_is_ahead: bool) -> Callable[[Board], list[RiftCommand]]:
    def commands(b: Board) -> list[RiftCommand]:
        return [*b.in_lanes(left_out=(OUR_CARRY, OUR_SUPPORT)), *b.no_objective(), *[c for seat in (OUR_CARRY, OUR_SUPPORT) for c in b.put(seat, b.along(BOT, 0.52), 0.60)],
                *(b.wave(0, MID, 0.60) if our_wave_is_ahead else b.wave(1, MID, 0.40))]
    return commands


def two_jungles(their_jungler_is_near: bool) -> Callable[[Board], list[RiftCommand]]:
    def commands(b: Board) -> list[RiftCommand]:
        theirs = (4300.0, -100.0) if their_jungler_is_near else b.setup.camps[CAMP_NAMES.index("red_side_krugs")]
        return [*b.in_lanes(left_out=(OUR_JUNGLE, THEIR_JUNGLE)), *b.put(OUR_JUNGLE, (1700.0, -1900.0)), *b.put(THEIR_JUNGLE, theirs), *b.camps_ready(THEIR_BLUE, THEIR_GROMP), *b.no_objective()]
    return commands


WAVE_OR_CAMP = {"the wave": {OUR_MID: [Step(farm(MID), 60.0)]}, "the raptors": {OUR_MID: [kill(RAPTORS, 60.0)]}}


def dragon_plans(seconds: float) -> dict[str, Steps]:
    """Push first and go 20 seconds before it appears, go at once, or leave it."""
    wait = Step(guard(OUR_SIDE_OF_THE_DRAGON), max(seconds - 5.0, 1.0))
    first = {OUR_JUNGLE: [wait, kill(DRAGON, 80.0)]}
    lanes = {OUR_MID: MID, OUR_CARRY: BOT, OUR_SUPPORT: BOT}
    return {
        "push, then go": first | {seat: [Step(push(lane), max(seconds - 20.0, 35.0)), kill(DRAGON, 80.0)] for seat, lane in lanes.items()},
        "go at once": first | {seat: [wait, kill(DRAGON, 80.0)] for seat in lanes},
        "leave it": {OUR_JUNGLE: [kill(OUR_RED), kill(OUR_KRUGS)]} | {seat: [Step(farm(lane))] for seat, lane in lanes.items()},
    }


def recall_plans(seconds: float) -> dict[str, Steps]:
    lanes = {OUR_MID: MID, OUR_CARRY: BOT, OUR_SUPPORT: BOT}
    jungler = {OUR_JUNGLE: [Step(guard(OUR_SIDE_OF_THE_DRAGON), max(seconds - 5.0, 1.0)), kill(DRAGON, 80.0)]}
    return {
        "go home first": jungler | {seat: [Step(HOME, 26.0), kill(DRAGON, 90.0)] for seat in lanes},
        "stay and fight": jungler | {seat: [Step(farm(lane), max(seconds - 20.0, 1.0)), kill(DRAGON, 80.0)] for seat, lane in lanes.items()},
        "go home and leave it": {OUR_JUNGLE: [kill(OUR_RED), kill(OUR_KRUGS)]} | {seat: [Step(HOME, 26.0), Step(farm(lane))] for seat, lane in lanes.items()},
    }


CONTEST = {
    "fight for it": together(BOTTOM_HALF, kill(DRAGON, 80.0)),
    "take the grubs": together((OUR_TOP, OUR_JUNGLE, OUR_MID), kill(PIT, 100.0)) | {OUR_CARRY: [Step(farm(BOT))], OUR_SUPPORT: [Step(farm(BOT))]},
    "push the lanes": {OUR_JUNGLE: [Step(push(MID))], OUR_MID: [Step(push(MID))], OUR_TOP: [Step(push(TOP))], OUR_CARRY: [Step(push(BOT))], OUR_SUPPORT: [Step(push(BOT))]},
    "farm": {OUR_JUNGLE: [kill(OUR_RED), kill(OUR_KRUGS)], OUR_MID: [Step(farm(MID))], OUR_TOP: [Step(farm(TOP))], OUR_CARRY: [Step(farm(BOT))], OUR_SUPPORT: [Step(farm(BOT))]},
}
AT_THE_DRAGON = together((THEIR_JUNGLE, THEIR_MID, THEIR_CARRY, THEIR_SUPPORT), kill(DRAGON, 90.0))

ROAM = {"go to the bottom": {OUR_MID: [Step(hunt(3), 45.0)]}, "farm the middle": {OUR_MID: [Step(farm(MID), 60.0)]}, "push the middle": {OUR_MID: [Step(push(MID), 60.0)]}}
ANSWER = {
    "follow": {OUR_MID: [Step(hunt(2), 45.0)]},
    "push the middle": {OUR_MID: [Step(push(MID), 60.0)]},
    "push, and the bottom steps back": {OUR_MID: [Step(push(MID), 60.0)], OUR_CARRY: [Step(guard(OUR_BOTTOM_TOWER), 40.0)], OUR_SUPPORT: [Step(guard(OUR_BOTTOM_TOWER), 40.0)]},
}
JUNGLES = {"invade": {OUR_JUNGLE: [kill(THEIR_BLUE, 60.0), kill(THEIR_GROMP, 60.0)]}, "own camps": {OUR_JUNGLE: [kill(OUR_RED, 60.0), kill(OUR_KRUGS, 60.0)]}}

SITUATIONS = (
    Situation("wave_or_camp__at_our_tower", "A wave or a camp", "MC1", "ten extra enemy minions arrive at our middle tower", wave_or_camp(True), WAVE_OR_CAMP, "the wave", "the wave"),
    Situation("wave_or_camp__in_the_middle", "A wave or a camp", "MC1", "the waves meet in the middle", wave_or_camp(False), WAVE_OR_CAMP, "the wave", "the raptors"),
    Situation("recall__dragon_in_75_s", "Go home before the dragon", "MC1", "three of us have 45% HP and 1,300 gold, the dragon appears in 75 s", before_the_dragon(75.0, True), recall_plans(75.0), "go home first", "go home first"),
    Situation("recall__dragon_in_20_s", "Go home before the dragon", "MC1", "the same, and the dragon appears in 20 s", before_the_dragon(20.0, True), recall_plans(20.0), "go home first", "go home and leave it"),
    Situation("push_or_go__dragon_in_60_s", "Push before the dragon", "MC2", "the dragon appears in 60 s", before_the_dragon(60.0, False), dragon_plans(60.0), "push, then go", "push, then go"),
    Situation("push_or_go__dragon_is_there", "Push before the dragon", "MC2", "the dragon is there and four enemies walk to it", enemy_on_the_way, dragon_plans(1.0), "push, then go", "go at once", enemy=AT_THE_DRAGON),
    Situation("contest__four_of_us_near", "Fight for the dragon or trade it", "MC6", "four enemies begin the dragon and four of us stand beside it", enemy_at_the_dragon(False), CONTEST, "fight for it", "fight for it", enemy=AT_THE_DRAGON),
    Situation("contest__two_of_us_at_home", "Fight for the dragon or trade it", "MC6", "the same, and two of us are at home", enemy_at_the_dragon(True), CONTEST, "fight for it", "take the grubs", enemy=AT_THE_DRAGON),
    Situation("roam__bottom_overextended", "Leave the middle for the bottom", "MC3", "their bottom lane stands at our tower with 60% HP, and our wave is at their middle tower", bottom_lane_from_mid(True), ROAM, "go to the bottom", "go to the bottom"),
    Situation("roam__wave_at_our_tower", "Leave the middle for the bottom", "MC3", "their bottom lane stands at its own tower, and their wave is at our middle tower", bottom_lane_from_mid(False), ROAM, "go to the bottom", "farm the middle"),
    Situation("answer__our_wave_ahead", "Answer a roam", "MC3", "their mid walks to the bottom, and our wave is at their middle tower", their_mid_roams(True), ANSWER, "follow", "push, and the bottom steps back", enemy={THEIR_MID: [Step(hunt(3), 45.0)]}),
    Situation("answer__their_wave_ahead", "Answer a roam", "MC3", "their mid walks to the bottom, and their wave is at our middle tower", their_mid_roams(False), ANSWER, "follow", "follow", enemy={THEIR_MID: [Step(hunt(3), 45.0)]}),
    Situation("jungle__theirs_far_away", "Invade or clear at home", "MC4", "their jungler is on the other side of the map", two_jungles(False), JUNGLES, "own camps", "invade"),
    Situation("jungle__theirs_near", "Invade or clear at home", "MC4", "their jungler stands beside the camps", two_jungles(True), JUNGLES, "own camps", "own camps", enemy={THEIR_JUNGLE: [kill(THEIR_BLUE, 60.0), kill(THEIR_GROMP, 60.0)]}),
)

VARIANTS = 24


def quiet_jobs(game: RiftGame, team: int) -> list[Job]:
    """The scripts' plan without its objectives, fights and groups: everybody farms the own place."""
    jobs = game.plan(team)
    lanes = {0: TOP, 2: MID, 3: BOT, 4: BOT}
    for i, (task, which, _, _) in enumerate(jobs):
        if task == Task.REST:
            continue
        if i in lanes:
            jobs[i] = farm(lanes[i])
        elif task != Task.CLEAR or which >= 2 * 6:
            jobs[i] = farm(MID)
    return jobs


def play_quietly(game: RiftGame | rift.RiftRecorder, variant: int) -> None:
    """A quiet game to 8:20, or a little later when somebody is dead then. The variants differ in where everybody stood at 1:40."""
    setup = game.setup
    rng = np.random.default_rng([2026_12_29, variant])
    while game.tick < 100 * TICKS_PER_SECOND:
        game.play(TICKS_PER_SECOND, [*quiet_jobs(game, 0), *quiet_jobs(game, 1)])
    champions = game.champions()
    moves = []
    for seat in range(10):
        x, y = setup.nearest_open(*(champions[seat, [CHAMPION["x"], CHAMPION["y"]]] + rng.uniform(-150.0, 150.0, 2)))
        if champions[seat, CHAMPION["alive"]] > 0:
            moves.append(RiftCommand(RiftTag.PLACE_CHAMPION, seat // 5, seat % 5, x=x, y=y))
    game.step(moves)
    while game.tick < START or not (game.champions()[:, CHAMPION["alive"]] > 0).all():
        game.play(TICKS_PER_SECOND, [*quiet_jobs(game, 0), *quiet_jobs(game, 1)])


def base_state(setup: rift.RiftSetup, variant: int) -> bytes:
    game = RiftGame(setup, variant + 1)
    play_quietly(game, variant)
    return game.snapshot()


def arrange(game: RiftGame | rift.RiftRecorder, situation: Situation, variant: int) -> None:
    """Gives the commands of the recipe."""
    game.step(situation.commands(Board(game, np.random.default_rng([2026_12_30, variant]))))


def situation_state(setup: rift.RiftSetup, situation: Situation, base: bytes, variant: int) -> bytes:
    game = RiftGame(setup, 1)
    game.restore(base)
    arrange(game, situation, variant)
    return game.snapshot()
