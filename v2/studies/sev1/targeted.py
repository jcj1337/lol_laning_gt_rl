"""Small books that ask why the five large ones came out as they did (docs/v2/sev1.md section 8).

    "$LANESIM_PY" studies/sev1/targeted.py play tracking --limit 6
    "$LANESIM_PY" studies/sev1/targeted.py read tracking

Each target changes one thing in a scenario of SEV1 and says before it is played what we expect of it. Its scenes begin at
300,000, so none of the large books has them. Two targets of one scenario begin with the same scenes and dice: "roam with a hold"
and "roam with a sure kill" repeat the first 1,000 scenes of the best case, so what they say about going and staying is no second test of that.

- roam best case. In the exploratory book no kind of scene rewarded a roam. Here everything speaks for one: hurt targets at our
  tower that stay, an enemy mid who farms, no warning. If a roam loses here as well, the simulator has no good roams.
- tracking. In the large book the enemy jungler's way was drawn apart from its place, so its place said nothing about its way.
  Here its script chooses the way, by the nearest camp. We expect that its place then tells whether an invasion pays.
- ladder. The large book held teams one step stronger or weaker. Two steps are a lead of 9,600 gold and eight levels.
  We expect that conceding a dragon pays for the weaker team at every price a dragon could have.
- aggressive. The other seats and the play after the plans come from the most active script. We expect the same signs.
- roam with a hold. In the best case the targets walked home at 7 to 19% HP, as fast as their chasers. If that is why a roam fails,
  one that can hold its target for 2 s has to kill more. The simulator has no such ability, so the study's own code puts the target
  back on its spot for two seconds, once. Being put back also ends an attack in its windup and a recall, so the hold is a little
  stronger than a root. We expect more kills, and we do not know whether they pay for the lost wave.
- roam with a sure kill. The hold was played and moved little: 9 more kills in 100 roams, and the roam still lost 246 gold. `chase.py`
  said why. Our mid laner comes near enough to attack in 36% of these roams, and only then could the hold begin. So this one asks
  the other question: would a kill pay for the way? Once our mid laner is within 1,500 of the weaker target, which happens in nine of
  ten roams, the study's own code drops that target in front of our carry with 2% of its HP. No rule of a game does that. It is an
  upper mark for everything that could help a roam to its kill. By the first two books a roam costs 370 gold of minions and
  structures, and a kill more than they get is worth about 500. We expect about three kills in four roams, and a result within 100 gold
  of staying.
- honest answer. The enemy mid laner of the large scuttler book went on for 50 s after ours had turned round. Here it goes home
  to its lane as soon as ours is back. We expect that coming close and going back gains nothing any more, so that U1 and U2 fail.
  The answers here come 0 to 10 s after us. In the same scenes of the large book the trick gained 135 gold and 295 XP.
- deep. A few scenes in 32 futures each. They separate what the scene does to a plan's lead from what the dice do.
"""

import argparse
import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import compute
import invade
import moments as m
import numpy as np
import priority
import roam
import skirmish
from moments import MID
from playout import BOTH_REACT, KEPT, RESULTS, Act, Book, C, Circumstance, Job, Now, Orders, Scenario, Scene, Step, draw_scene, farm, hunt, load, play_book, save
from reading import SMALL, VIEWS, Claim, choose, estimate, facts, features, gained, lead, let_in, test, verdict, worth_of_choosing
from scenarios import SCENARIOS
from study import Z, bench_for, commit, games_of, pair

from lanesim import rift
from lanesim.rift import RiftCommand, RiftGame, RiftTag, Style

FIRST_SCENE = 300_000
DEEP = 32
NEARLY_DEAD = 0.25
ALL_ACTIVE = (Style.AGGRESSIVE, Style.AGGRESSIVE)


@dataclass(frozen=True)
class Target:
    scenario: Scenario
    plans: tuple[str, ...]
    """The first one is what the others are compared with."""
    scenes: int
    fixed: Mapping[str, Any] = field(default_factory=dict)
    claims: tuple[Claim, ...] = ()
    futures: int = 1
    styles: tuple[Style, Style] = BOTH_REACT


def with_levels(scenario: Scenario, name: str, levels: tuple | None) -> tuple[Circumstance, ...]:
    """The circumstances with other levels for one of them, or without it."""
    return tuple(replace(c, levels=levels, chances=None) if c.name == name else c for c in scenario.circumstances if c.name != name or levels is not None)


HOLD, REACH, CLOSE = 2, 650.0, 1500.0
"""Seconds for which the target is held, how near our mid laner has to be for that (an attack reaches 550), and what counts as close."""


def roam_and_hold(setup: rift.RiftSetup, scene: Scene) -> Orders:
    """`roam now` with a hold. Each second of the hold the sandbox places the target where it was when it was caught. It can still attack."""
    lookout, caught = m.Lookout(), []
    walk = roam.roam(50.0, lookout)

    def act(now: Now, seat: int) -> Job:
        aim = lookout.weaker(now)
        if not caught and aim is not None and now.seen(aim) and now.apart(seat, now.places[aim]) <= REACH:
            caught.append((now.second, aim, now.places[aim]))
        if caught and now.second <= caught[0][0] + HOLD and now.alive[caught[0][1]]:
            _, held, (x, y) = caught[0]
            now.game.step([RiftCommand(RiftTag.PLACE_CHAMPION, held // 5, held % 5, x=x, y=y)])
            return hunt(held % 5)
        return walk.act(now, seat)
    return {m.OUR_MID: [Step(act, 50.0, walk.until), Step(farm(MID), 50.0)]}


def roam_for_a_sure_kill(setup: rift.RiftSetup, scene: Scene) -> Orders:
    """`roam now`, and the weaker target stands in front of our carry with 2% of its HP once our mid laner is close. The kill itself is up to the champions."""
    lookout, caught = m.Lookout(), []
    walk = roam.roam(50.0, lookout)

    def act(now: Now, seat: int) -> Job:
        aim = lookout.weaker(now)
        if not caught and aim is not None and now.seen(aim) and now.apart(seat, now.places[aim]) <= CLOSE and now.alive[m.OUR_CARRY]:
            caught.append(aim)
            x, y = now.places[m.OUR_CARRY]
            now.game.step([RiftCommand(RiftTag.PLACE_CHAMPION, aim // 5, aim % 5, x=x + 200.0, y=y + 200.0), *m.health(now.game, {aim: 0.02})])
        return walk.act(now, seat)
    return {m.OUR_MID: [Step(act, 50.0, walk.until), Step(farm(MID), 50.0)]}


def only_while_we_are_gone(seconds: float, act: Act) -> Act:
    """As `skirmish.after_us`, but whoever answers goes back to its lane when our mid laner is back on ours. One who fell is not back."""
    left: list[int] = []

    def rule(now: Now, seat: int) -> tuple:
        off = np.hypot(*(m.lane_of(now.setup, MID).points - np.array(now.places[m.OUR_MID])).T).min() > skirmish.OFF_THE_LANE
        if now.alive[m.OUR_MID] and not off:
            left.clear()
        elif now.alive[m.OUR_MID] and not left:
            left.append(now.second)
        return act(now, seat) if left and now.second >= left[0] - 2 + seconds else farm(MID)
    return rule


def honest(setup: rift.RiftSetup, scene: Scene, plan: str) -> Orders:
    answer = scene["they_answer_in"]
    return skirmish.others(setup, scene, plan) | {m.THEIR_MID: [Step(only_while_we_are_gone(float(answer), m.contest(skirmish.SCUTTLER)), skirmish.WINDOW)]}


def nobody_is_told(setup: rift.RiftSetup, scene: Scene, plan: str) -> Orders:
    return {}


def two_steps(setup: rift.RiftSetup, game: RiftGame, scene: Scene, rng: np.random.Generator) -> None:
    """The first step here, the second one in the scenario's own arrangement."""
    side = 1 if scene["team_strength"] > 0 else -1
    m.outfit(game, range(10), **m.edges(((0, 1, 3, 4), (5, 6, 8, 9), side)))
    priority.arrange(setup, game, Scene(scene.number, scene.moment, dict(scene.facts) | {"team_strength": side}), rng)


SCRIPTED_WAY = replace(invade.SCENARIO, circumstances=with_levels(replace(invade.SCENARIO, circumstances=with_levels(invade.SCENARIO, "their_path", None)), "their_jungler", tuple(invade.PLACES)), others=nobody_is_told)
LADDER = replace(priority.SCENARIO, circumstances=with_levels(priority.SCENARIO, "team_strength", (-2, 2)), arrange=two_steps)

HOLDING = replace(roam.SCENARIO, plans=dict(roam.SCENARIO.plans) | {"roam now and hold": roam_and_hold})
KILLING = replace(roam.SCENARIO, plans=dict(roam.SCENARIO.plans) | {"roam, a sure kill": roam_for_a_sure_kill})
HONEST = replace(skirmish.SCENARIO, circumstances=with_levels(skirmish.SCENARIO, "they_answer_in", (0, 3, 5, 10)), others=honest)
BEST_CASE = {"targets": "at our tower", "their_bot_health": 0.4, "our_bot_health": 0.9, "they_leave_in": 75, "their_mid": "farms", "their_jungler": "far", "they_are_warned": False}

_FAR, _NEAR = {"their_jungler": ("raptors", "krugs")}, {"their_jungler": ("wolves",)}
_CONTESTED = {"enemies": ("go late", "go early")}

TARGETS: dict[str, Target] = {
    "roam best case": Target(SCENARIOS["roam"], ("stay", "roam now", "shove, then roam"), 1200, BEST_CASE, (
        Claim("B1", "In the best case a roam at once beats staying", "roam now", "stay"),
        Claim("B2", "In the best case a roam after a shove beats staying", "shove, then roam", "stay"),
        Claim("B3", "In the best case a roam at once kills more enemies than staying", "roam now", "stay", measure="their deaths", second=120),
        Claim("B4", "A stronger mid laner gains more by the roam than a weaker one", "roam now", "stay", {"mid_strength": (1,)}, {"mid_strength": (-1,)}),
    )),
    "tracking": Target(SCRIPTED_WAY, ("own jungle", "invade now", "red first, then invade"), 1600, {"their_blue": True, "our_red": "whole"}, (
        Claim("T1", "An invasion gains more XP with the enemy jungler at its raptors or krugs than at its wolves", "invade now", "own jungle", _FAR, _NEAR, measure="xp"),
        Claim("T2", "An invasion gains more gold with the enemy jungler at its raptors or krugs than at its wolves", "invade now", "own jungle", _FAR, _NEAR),
        Claim("T3", "With the enemy jungler at its raptors or krugs an invasion beats the own jungle", "invade now", "own jungle", _FAR),
        Claim("T4", "With the enemy jungler at its wolves an invasion loses to the own jungle", "invade now", "own jungle", _NEAR, sign=-1),
        Claim("T5", "With the enemy jungler at its raptors or krugs the red camp can be finished first", "red first, then invade", "invade now", _FAR),
    )),
    "ladder": Target(LADDER, ("farm and react", "shove now", "concede"), 1000, {"allies": "go"}, (
        Claim("L1", "A team two steps weaker gains gold by conceding a contested dragon", "concede", "farm and react", {"team_strength": (-2,)} | _CONTESTED),
        Claim("L2", "Conceding gains more for the weaker team than for the stronger one", "concede", "farm and react", {"team_strength": (-2,)} | _CONTESTED, {"team_strength": (2,)} | _CONTESTED),
        Claim("L3", "A team two steps weaker loses fewer dragons by conceding than one two steps stronger", "concede", "farm and react", {"team_strength": (-2,)} | _CONTESTED, {"team_strength": (2,)} | _CONTESTED, measure="dragons"),
    )),
    "roam with a hold": Target(HOLDING, ("stay", "roam now", "roam now and hold"), 1000, BEST_CASE, (
        Claim("H1", "A roam that holds its target for 2 s kills more than one that does not", "roam now and hold", "roam now", measure="their deaths", second=120),
        Claim("H2", "In the best case a roam that holds its target beats staying", "roam now and hold", "stay"),
        Claim("H3", "Holding the target gains gold on a roam that does not", "roam now and hold", "roam now"),
    )),
    "roam with a sure kill": Target(KILLING, ("stay", "roam now", "roam, a sure kill"), 1000, BEST_CASE, (
        Claim("K1", "In the best case a roam with a sure kill beats staying", "roam, a sure kill", "stay"),
        Claim("K2", "Such a roam kills more enemies than a plain one", "roam, a sure kill", "roam now", measure="their deaths", second=120),
    )),
    "honest answer": Target(HONEST, ("stay", "go now", "come close"), 1200, {}, (
        Claim("U1", "Against an enemy that turns round, coming close gains XP on staying", "come close", "stay", measure="xp"),
        Claim("U2", "Against an enemy that turns round, coming close gains gold on staying", "come close", "stay"),
        Claim("U3", "Against an enemy that turns round, going now gains gold on coming close", "go now", "come close"),
    )),
    "aggressive priority": Target(SCENARIOS["priority"], ("farm and react", "concede"), 800, {}, (Claim("A1", "Conceding gains gold on contesting", "concede", "farm and react", {"allies": ("go",)} | _CONTESTED),), styles=ALL_ACTIVE),
    "aggressive roam": Target(SCENARIOS["roam"], ("stay", "roam now"), 800, {}, (Claim("A2", "A roam at once loses gold against staying", "roam now", "stay", sign=-1),), styles=ALL_ACTIVE),
    "aggressive skirmish": Target(SCENARIOS["skirmish"], ("stay", "come close"), 800, {}, (Claim("A3", "Coming close gains XP on staying", "come close", "stay", measure="xp"),), styles=ALL_ACTIVE),
    "aggressive invade": Target(SCENARIOS["invade"], ("own jungle", "invade now"), 800, {}, (Claim("A4", "An invasion gains XP on the own jungle", "invade now", "own jungle", measure="xp"),), styles=ALL_ACTIVE),
}
TARGETS |= {f"deep {name}": Target(SCENARIOS[name], plans, 80, futures=DEEP) for name, plans in {
    "priority": ("farm and react", "shove now", "concede"), "recall": ("home now", "another wave", "visit the bottom"), "roam": ("stay", "roam now", "shove, then roam"),
    "skirmish": ("stay", "go now", "come close"), "invade": ("own jungle", "invade now", "red first, then invade")}.items()}


def file_of(name: str) -> str:
    return "target_" + name.replace(" ", "_")


def play(name: str, limit: float) -> None:
    target, file = TARGETS[name], KEPT / f"{file_of(name)}.npz"
    if file.exists():
        raise SystemExit(f"{file} is there already. A book is played once.")
    with compute.simulation(f"target {name}", limit) as clock:
        bench = bench_for(target.scenario, "confirm")
        drawn = [draw_scene(target.scenario, FIRST_SCENE + n, len(bench.bank), target.fixed) for n in range(target.scenes)]
        book = play_book(bench.setup, target.scenario, drawn, bench.bank, futures=range(target.futures), plans=target.plans, styles=target.styles, over=clock.over, chunk=16 if target.futures > 1 else 64)
        clock.notes |= {"scenes": len(book.scenes), "futures": len(book.scenes) * len(book.plans) * target.futures, "commit": commit()}
    save(book, file, bench.ruleset)
    print(f"{name}: {len(book.scenes)} scenes in {clock.minutes():.1f} minutes, {compute.spent():.1f} of {compute.ALL_MINUTES:.0f} spent", flush=True)


# ------------------------------------------------------------------------------------------------ what a book says


def price_of_a_dragon(book: Book, seat: int, game: np.ndarray, where: np.ndarray, plan: str = "concede", over: str = "farm and react") -> dict:
    """The worth of a dragon at which giving it up is as good as contesting it.

    It is what conceding gains divided by the dragons it loses, theirs counted as well as ours. Conceding gains gold and XP. So
    there are two prices, one in gold alone and one that takes a point of XP for a point of gold, and the reader's own rate
    lies between them or not far off. The intervals leave out one scripted game at a time."""
    gold, xp, dragons = (lead(book, seat, measure, 300, plan, over)[where] for measure in ("gold", "xp", "dragons"))
    names, group = np.unique(game[where], return_inverse=True)

    def price(gain: np.ndarray) -> list[int]:
        g, d = np.bincount(group, gain), -np.bincount(group, dragons)
        without = (g.sum() - g) / (d.sum() - d)
        error = float(np.sqrt((len(names) - 1) / len(names) * ((without - without.mean()) ** 2).sum()))
        return [round(float(g.sum() / d.sum())), round(Z * error)]

    return {"scenes": int(where.sum()), "gold": pair(estimate(gold, game[where])), "xp": pair(estimate(xp, game[where])), "dragons given up": pair(estimate(-dragons, game[where]), 2), "price": price(gold), "price with XP at par": price(gold + xp)}


def parts_of(leads: np.ndarray, game: np.ndarray) -> dict[str, Any]:
    """Splits the spread of a lead, given as (scenes, futures), into what the scene does and what the dice do.

    The variance of the scenes' averages holds a share of the dice, which is taken off. The interval leaves out one scripted game
    at a time. A value below zero says that no difference between scenes was found."""
    def between(x: np.ndarray) -> float:
        return float(x.mean(1).var(ddof=1) - x.var(1, ddof=1).mean() / x.shape[1])

    names = np.unique(game)
    without = np.array([between(leads[game != n]) for n in names])
    error = float(np.sqrt((len(names) - 1) / len(names) * ((without - without.mean()) ** 2).sum()))
    whole = between(leads)
    return {"mean": round(float(leads.mean()), 1), "spread by the dice": round(float(np.sqrt(leads.var(1, ddof=1).mean()))), "spread by the scene": round(float(np.sqrt(max(whole, 0.0)))),
            "and at most": round(float(np.sqrt(max(whole + Z * error, 0.0)))), "share of the scene": round(max(whole, 0.0) / float(leads.var(ddof=1)), 3)}


def playing_out(values: np.ndarray, game: np.ndarray) -> tuple[Any, float]:
    """What a player gains who tries every plan of a scene in half of the futures and takes the best, judged by the other half.

    `values` is (scenes, plans, futures). The averages are drawn towards the plan's average over all scenes, by as much as
    dice explain them. It knows the state and what enemies will do, and never the dice it is judged by."""
    leads = values - values[:, :1]
    half = leads.shape[2] // 2
    gains, moved = np.zeros(len(leads)), []
    for first, second in ((slice(half), slice(half, None)), (slice(half, None), slice(half))):
        tried = leads[:, :, first]
        seen, mean = tried.mean(2), tried.mean((0, 2))
        noise = tried.var(2, ddof=1).mean(0) / half
        real = np.maximum(seen.var(0, ddof=1) - noise, 0.0)
        guess = mean + (seen - mean) * real / np.maximum(real + noise, 1e-9)
        pick, fixed = guess.argmax(1), int(mean.argmax())
        judged = leads[:, :, second].mean(2)
        gains += (judged[np.arange(len(leads)), pick] - judged[:, fixed]) / 2.0
        moved.append(float((pick != fixed).mean()))
    return estimate(gains, game), float(np.mean(moved))


def risk(values: np.ndarray, game: np.ndarray) -> list[dict[str, Any]]:
    """For each plan of (scenes, plans, futures): how far its dice spread the result within a scene, and what it does to the bad and the good end.

    The ends are the 10% and 90% points of one scene's futures, less those of the first plan in the same scene. Taken over a whole
    book they would mostly sort the scenes by the drawn strength."""
    low, high = np.quantile(values, 0.1, axis=2), np.quantile(values, 0.9, axis=2)
    return [{"spread within a scene": round(float(np.sqrt(values[:, n].var(1, ddof=1).mean()))), "at 10%": pair(estimate(low[:, n] - low[:, 0], game), 0), "at 90%": pair(estimate(high[:, n] - high[:, 0], game), 0)} for n in range(values.shape[1])]


def escapes(book: Book, plan: int, game: np.ndarray) -> dict[str, list[float]]:
    """Whether the weaker of the two targets was nearly dead at some mark in the first minute, whether it died, and whether it got away."""
    rows = book.champions[:, plan, 0][:, [book.at(30), book.at(60)]][:, :, [m.THEIR_CARRY, m.THEIR_SUPPORT]]
    share = rows[..., C["hp"]] / rows[..., C["max_hp"]]
    died = rows[:, -1, :, C["deaths"]] > book.champions[:, plan, 0, book.at(0)][:, [m.THEIR_CARRY, m.THEIR_SUPPORT], C["deaths"]]
    nearly = ((share < NEARLY_DEAD) & (rows[..., C["alive"]] > 0)).any(1)
    return {"one died within 60 s": pair(estimate(died.any(1).astype(float), game), 3), "one was below 25% at 30 or 60 s and lived": pair(estimate((nearly & ~died).any(1).astype(float), game), 3)}


def read(name: str) -> dict:
    target = TARGETS[name]
    bench = bench_for(target.scenario, "confirm")
    book, seat, base = load(KEPT / f"{file_of(name)}.npz", bench.ruleset), target.scenario.seat, target.plans[0]
    game = games_of(book, bench)
    out: dict[str, Any] = {"target": name, "scenes": len(book.scenes), "games": len(np.unique(game)), "futures of each": target.futures, "reference": base}
    out["leads"] = {plan: {f"{measure} at {second} s": pair(estimate(lead(book, seat, measure, second, plan, base), game), 2) for measure, second in (("gold", 300), ("xp", 300), ("their deaths", 120), ("our deaths", 120), ("dragons", 300), ("their monsters", 120), ("gold from champions", 300), ("gold from minions", 300), ("gold from structures", 300))} for plan in target.plans[1:]}
    out["claims"] = []
    for claim in target.claims:
        of = test(book, seat, claim, game)
        out["claims"].append({"code": claim.code, "says": claim.says, "measure": f"{claim.measure} at {claim.second} s", "value": pair(of, 2), "scenes": of.scenes, "verdict": verdict(of, claim.sign, SMALL[claim.measure])})
    if target.futures > 1:
        for measure in ("gold", "xp"):
            values = gained(book, seat, measure, 300)
            gain, moved = playing_out(values, game)
            out[f"parts of {measure}"] = {plan: parts_of(values[:, n] - values[:, 0], game) for n, plan in enumerate(target.plans) if n}
            out[f"playing out for {measure}"] = {"gain": pair(gain), "leaves the fixed plan in": round(moved, 2)}
            out[f"risk of {measure}"] = dict(zip(target.plans, risk(values, game), strict=True))
    if name == "tracking":
        out["by place"] = {place: {plan: {measure: pair(estimate(lead(book, seat, measure, 300, plan, base), game, at)) for measure in ("gold", "xp")} for plan in target.plans[1:]} for place in invade.PLACES for at in [np.array([v == place for v in facts(book, "their_jungler")])]}
        unseen = np.array([not v for v in facts(book, "shown")])
        saved = np.where([v == "wolves" for v in facts(book, "their_jungler")], -lead(book, seat, "gold", 300, "invade now", base), 0.0)
        out["who asks where it is, and stays away from the wolves, gains on always invading"] = {"all scenes": pair(estimate(saved, game)), "where it was not shown": pair(estimate(saved, game, unseen))}
        for measure in ("gold", "xp"):
            leads = (of := gained(book, seat, measure, 300).mean(2)) - of[:, :1]
            rules = {view: choose(leads, features(book, replace(target.scenario, circumstances=tuple(c for c in target.scenario.circumstances if c.name not in target.fixed)), view), game) for view in VIEWS}
            at = np.arange(len(leads))
            out[f"choosing for {measure}"] = {view: {"gain": pair(worth_of_choosing(leads, rule, game)), "leaves the fixed plan in": round(float((rule.plan != rule.fixed).mean()), 2)} for view, rule in rules.items()}
            # Only where it was not shown. The player's rule hears "near" or "far" of a jungler that it saw, and not the camp.
            out[f"knowing its place where it was not shown, for {measure}"] = pair(estimate(leads[at, rules["state"].plan] - leads[at, rules["player"].plan], game, unseen))
    if name.startswith("roam"):
        out["the two targets"] = {plan: escapes(book, n, game) for n, plan in enumerate(target.plans)}
    if name == "ladder":
        out["price of a dragon"] = {str(step): price_of_a_dragon(book, seat, game, let_in(book, {"team_strength": (step,)} | _CONTESTED)) for step in (-2, 2)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("play", "read"))
    parser.add_argument("targets", nargs="+", choices=tuple(TARGETS))
    parser.add_argument("--limit", type=float, default=6.0, help="minutes for each")
    args = parser.parse_args()
    for name in args.targets:
        if args.what == "play":
            play(name, args.limit)
        else:
            out = read(name)
            (RESULTS / f"{file_of(name)}.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
            print(json.dumps(out))


if __name__ == "__main__":
    main()
