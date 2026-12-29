"""Records the scenes that the viewer's library shows (docs/v2/full_map.md section 10).

Scripts play all ten positions in every one of them. The files go to v2/viewer/public/replays/rift,
which is not committed: this command makes them again, byte for byte.

    "$LANESIM_PY" studies/rift_map/make_replays.py        # from v2/
"""

import json
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lanesim import rift
from lanesim.rift import CAMP_NAMES, PIT, RiftCommand, RiftRecorder, RiftTag, Task

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "rift_macro")]
from routes import ALONE  # noqa: E402
from run import go_on  # noqa: E402
from situations import SITUATIONS, arrange, play_quietly  # noqa: E402

V2 = Path(__file__).resolve().parents[2]
LIBRARY = V2 / "viewer" / "public" / "replays" / "rift"
MINUTE = 60 * 30


def three_lanes(setup: rift.RiftSetup) -> tuple[RiftRecorder, dict]:
    game = RiftRecorder(setup, 5)
    game.play(9 * MINUTE)
    return game, {"start_tick": 75 * 30}


def first_clear(_: rift.RiftSetup) -> tuple[RiftRecorder, dict]:
    game = RiftRecorder(rift.load_setup(V2 / "data", ALONE), 1)
    jobs: list = [None] * 10
    jobs[6] = (Task.REST, 0, 0.0, 0.0)
    for camp in range(6):
        jobs[1] = (Task.CLEAR, camp, 0.0, 0.0)
        while game.camps()[camp, 0] == 0:
            game.play(8, jobs)
        while game.camps()[camp, 0] > 0:
            game.play(8, jobs)
    return game, {"start_tick": 50 * 30, "focus": {"team": 0, "champion": 1}}


def macro(name: str, option: str, seconds: int, focus: dict) -> Callable[[rift.RiftSetup], tuple[RiftRecorder, dict]]:
    def record(setup: rift.RiftSetup) -> tuple[RiftRecorder, dict]:
        situation = next(s for s in SITUATIONS if s.name == name)
        game = RiftRecorder(setup, 1)
        play_quietly(game, 0)
        start = game.tick
        arrange(game, situation, 0)
        go_on(game, situation, option, "script", seconds)
        return game, {"start_tick": start, "focus": focus}
    return record


def teamfight(setup: rift.RiftSetup) -> tuple[RiftRecorder, dict]:
    """Ten champions of level 13 with full bags at the Baron, one team on each side of the pit."""
    game = RiftRecorder(setup, 9)
    seats = [(team, i) for team in (0, 1) for i in range(5)]
    game.step([RiftCommand(RiftTag.SET_CHAMPION_LEVEL, team, i, amount=13) for team, i in seats] + [RiftCommand(RiftTag.GIVE_GOLD, team, i, amount=800_000) for team, i in seats])
    game.play(20 * MINUTE + 20 * 30, [(Task.REST, 0, 0.0, 0.0)] * 10)
    x, y = setup.camps[PIT]
    start = game.tick
    game.step([RiftCommand(RiftTag.PLACE_CHAMPION, team, i, x=x + (900 if team else -900) + 60 * i, y=y - 500 + 130 * i) for team, i in seats])
    game.play(60 * 30, [(Task.CLEAR, PIT, 0.0, 0.0)] * 10)
    return game, {"start_tick": start, "focus": {"x": round(x), "y": round(y)}}


def whole_game(setup: rift.RiftSetup) -> tuple[RiftRecorder, dict]:
    game = RiftRecorder(setup, 2)
    while game.winner is None and game.tick < 60 * MINUTE:
        game.play(MINUTE)
    return game, {}


SCENES = (
    ("three_lanes", "Three lanes", "Nine minutes of ordinary play. Watch the waves meet at 0:51 and 1:00, and the junglers at work.", three_lanes),
    ("first_clear", "A jungle clear", f"One jungler alone. The order {', '.join(n.removeprefix('blue_side_') for n in CAMP_NAMES[:6])} is the fastest of all 720.", first_clear),
    ("rotation", "Mid goes to the bottom", "Their bottom lane stands at our tower with 60% HP, and our mid leaves its lane for it.", macro("roam__bottom_overextended", "go to the bottom", 90, {"team": 0, "champion": 2})),
    ("dragon", "A dragon that both want", "Four against four at the dragon at 8:20.", macro("contest__four_of_us_near", "fight for it", 90, {"x": 2415, "y": -3037})),
    ("trade", "A dragon for the grubs", "The same moment, but we take the grubs on the other side.", macro("contest__two_of_us_at_home", "take the grubs", 120, {"team": 0, "champion": 1})),
    ("teamfight", "Ten champions at the Baron", "Everybody at level 13 with six items' worth of gold.", teamfight),
    ("whole_game", "A whole game", "Scripts from the first wave to the fall of a Nexus.", whole_game),
)


def main() -> None:
    setup = rift.load_setup(V2 / "data")
    LIBRARY.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        recorded = list(pool.map(lambda scene: scene[3](setup), SCENES))
    index = []
    for (name, title, description, _), (game, view) in zip(SCENES, recorded, strict=True):
        data = game.save()
        (LIBRARY / f"{name}.rift").write_bytes(data)
        index.append({"file": f"{name}.rift", "title": title, "description": description, **view})
        print(f"{name}: {game.tick / MINUTE:.1f} minutes, {len(data) / 1e3:.0f} kB, winner {game.winner}, verified {rift.verify_rift_replay(data)}")
    (LIBRARY / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
