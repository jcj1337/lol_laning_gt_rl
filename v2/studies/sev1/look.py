"""Shows what the plans of a scenario do, second by second, to check that they do what their names say.

    "$LANESIM_PY" studies/sev1/look.py priority                    # one neutral scene, every plan
    "$LANESIM_PY" studies/sev1/look.py roam --set targets="at our tower" --plan "roam now" --number 3

It prints places, HP and camps, and no gold and no values: the claims were written before any value was seen.
"""

import argparse

import moments as m
import numpy as np
from playout import JUDGE, TICKS, Leader, Now, Scene, draw_scene, future, lay_wards, neutral, orders_of, scene_state
from scenarios import SCENARIOS

from lanesim.rift import RiftGame, Style

NAMES = ("top", "jungle", "mid", "carry", "support")


def spot(setup, x: float, y: float) -> str:  # noqa: ANN001
    """The nearest place that has a name."""
    named = {name.replace("blue_side_", "our ").replace("red_side_", "their "): place for name, place in zip(m.rift.CAMP_NAMES, setup.camps, strict=True)}
    named |= {"our base": setup.fountains[0], "their base": setup.fountains[1]}
    named |= {f"{lane} {share:.2f}": m.lane_of(setup, k).place(share) for k, lane in enumerate(("top", "mid", "bot")) for share in np.arange(0.1, 0.95, 0.05)}
    name = min(named, key=lambda n: np.hypot(named[n][0] - x, named[n][1] - y))
    return f"{name} +{np.hypot(named[name][0] - x, named[name][1] - y):.0f}"


def trace(setup, scenario, scene: Scene, state: bytes, plan: str, seats: tuple[int, ...], every: int, until: int) -> None:  # noqa: ANN001
    game = RiftGame(setup, 1)
    game.restore(future(state, m_dice(setup), scenario, scene, JUDGE, 0))
    leader = Leader(orders_of(setup, scenario, scene, plan))
    print(f"\n== {plan}")
    for second in range(until + 1):
        now = Now(game, second)
        if second % every == 0:
            front = "/".join(f"{v:.2f}" for v in m.lane_of(setup, m.MID).fronts(now.minions))
            who = "  ".join(f"{'O' if s < 5 else 'T'}{NAMES[s % 5]}:{spot(setup, *now.places[s]) if now.alive[s] else 'dead'} {now.health(s):.0%}" for s in seats)
            dragon = now.camps[m.DRAGON]
            print(f"{second:4d}s mid wave {front} dragon {'%d HP' % dragon[1] if dragon[0] else 'in %d s' % dragon[2]} steps left {[len(leader.left.get(s, [])) for s in seats]}  {who}")
        jobs = leader.jobs(now)
        lay_wards(game, leader.wards)
        game.play(TICKS, jobs, styles=(Style.REACTIVE, Style.REACTIVE), gather=False)


def m_dice(setup) -> int:  # noqa: ANN001
    from belief import dice_at

    return dice_at(setup)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenario", choices=tuple(SCENARIOS))
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--plan")
    parser.add_argument("--number", type=int, default=0)
    parser.add_argument("--every", type=int, default=10)
    parser.add_argument("--until", type=int, default=120)
    parser.add_argument("--seats", type=int, nargs="*", default=[1, 2, 3, 6, 7, 8])
    args = parser.parse_args()
    scenario = SCENARIOS[args.scenario]
    fixed = neutral(scenario)
    for item in args.set:
        name, value = item.split("=")
        fixed[name] = next(level for level in scenario.circumstance(name).levels if str(level) == value)
    bench = m.bench(scenario, 16)
    scene = draw_scene(scenario, args.number, len(bench.bank), fixed)
    print(dict(scene.facts))
    state = scene_state(bench.setup, scenario, scene, bench.bank)
    game = RiftGame(bench.setup, 1)
    game.restore(state)
    rows = game.champions()
    print("level", rows[:, m.CHAMPION["level"]].astype(int).tolist(), "to spend", rows[:, m.CHAMPION["gold_to_spend"]].astype(int).tolist(), "mana", np.round(rows[:, m.CHAMPION["mana"]] / rows[:, m.CHAMPION["max_mana"]], 2).tolist())
    for plan in [args.plan] if args.plan else scenario.names:
        trace(bench.setup, scenario, scene, state, plan, tuple(args.seats), args.every, args.until)


if __name__ == "__main__":
    main()
