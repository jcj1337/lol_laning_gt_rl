"""What a player does in the lane, from the true state of every tick (docs/v2/f0_selfplay.md sections 5 and 8).

    "$LANESIM_PY" v2/studies/f0_selfplay/behaviour.py --out FILE.json agent=runs/v2/f0_selfplay/seed0/actors/000400.pt p1b=... untrained=

Every player meets its own frozen copy, the timed last-hitter, the timed pusher and an
idle opponent, over the stopping book. With `--controllers-only` the last-hitter's and the
pusher's own play is read from their seat against the first player, as the control for
every statistic: neither ever attacks a champion.

Each statistic is a ratio of two sums over games, and its interval is a bootstrap over
games. A rate with less than 60 s of exposure, or with fewer than 10 games that
contribute, reads "not estimable" (f0_pilots.md section 6).
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import lanesim
from lanesim import start_book
from lanesim.rl import policy
from lanesim.rl.ppo import Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "f0_pilots"))
from common import REPOSITORY, RULES, RULESET_PATH, SUBTICKS, VALUES  # noqa: E402
from record import CHAMPION, MAX_HP, MINION, RECALL, REACH_ON_CHAMPION, TOWER_REACH, WINDING, Match, Player, play_match  # noqa: E402

BOOK = REPOSITORY / "runs" / "v2" / "f0_selfplay" / "books" / "c_held_out_stopping.book"
TICKS = lanesim.TICKS_PER_SECOND
NEAR = 1500.0  # the champions are in each other's company
ENEMY_TOWER_X, OWN_BASE_X = float(VALUES["lane.outer_tower_x"]), float(VALUES["lane.fountain_x"])
SHIFTS = (90, 150, 210, 300)  # ticks, for the null that breaks the timing between the two champions


def sums(match: Match, seat: int) -> dict[str, np.ndarray]:
    """Per game, the sums that the statistics are ratios of, for the player at `seat`."""
    d, foe = match.data, 1 - seat
    def mine(name): return d[name][:, :, seat]
    def theirs(name): return d[name][:, :, foe]
    minute = 60 * TICKS
    games, ticks = d["tick"].shape
    alive, foe_alive = mine("alive") == 1, theirs("alive") == 1
    both = alive & foe_alive
    distance, now = d["distance"], d["tick"].astype(np.int64) * SUBTICKS
    out = {"games": np.ones(games), "minutes": np.full(games, ticks / minute)}

    # An attack ends its windup in a launch when the timer is left alone, and is cancelled when the timer is given back.
    action, ready = mine("action"), mine("attack_ready_at")
    ended = (action[:, :-1] == WINDING) & (action[:, 1:] != WINDING) & alive[:, 1:]
    kept_timer = ready[:, 1:] == ready[:, :-1]
    on = mine("target_kind")[:, :-1]
    launch = np.zeros((games, ticks), dtype=bool)
    launch[:, 1:] = ended & kept_timer & (on == CHAMPION)
    cancelled = ended & ~kept_timer & (on == CHAMPION)
    began = np.zeros((games, ticks), dtype=bool)
    began[:, 1:] = (action[:, 1:] == WINDING) & ((action[:, :-1] != WINDING) | ~kept_timer) & (mine("target_kind")[:, 1:] == CHAMPION)
    landed = np.zeros((games, ticks), dtype=bool)
    landed[:, 1:] = theirs("champion_hit_at")[:, 1:] > theirs("champion_hit_at")[:, :-1]
    near = both & (distance <= NEAR)
    out["near_minutes"] = near.sum(1) / minute
    out["launches"], out["cancelled"], out["landed"] = launch.sum(1), cancelled.sum(1), landed.sum(1)
    out["minion_launches"] = (ended & kept_timer & (on == MINION)).sum(1)

    # H-13, read without branches: does it begin an attack on the champion more often while the enemy winds up on a minion?
    could = both & (distance <= REACH_ON_CHAMPION) & ((ready <= now) | began)
    enemy_busy = (theirs("action") == WINDING) & (theirs("target_kind") == MINION)
    out["could"], out["began"] = could.sum(1), (began & could).sum(1)
    out["could_busy"], out["began_busy"] = (could & enemy_busy).sum(1), (began & could & enemy_busy).sum(1)
    out["could_idle"], out["began_idle"] = (could & ~enemy_busy).sum(1), (began & could & ~enemy_busy).sum(1)
    for name in ("could", "began"):
        moments = could if name == "could" else began & could
        out[f"{name}_busy_shifted"] = np.mean([(moments[:, shift:] & enemy_busy[:, :-shift]).sum(1) for shift in SHIFTS], axis=0)
        out[f"{name}_idle_shifted"] = np.mean([(moments[:, shift:] & ~enemy_busy[:, :-shift]).sum(1) for shift in SHIFTS], axis=0)

    # H-14 and the minions' answer.
    called = mine("melee_called")
    out["called_at_launch"] = np.where(launch, called, 0).sum(1)
    out["called_when_possible"] = np.where(could, called, 0).sum(1)
    on_me = mine("minions_on_champion")
    out["minion_seconds_on_me"] = np.where(alive, on_me, 0).sum(1) / TICKS
    lost = np.clip(mine("hp")[:, :-1] - mine("hp")[:, 1:], 0, None) / 100 * alive[:, :-1]
    from_champion = mine("champion_hit_at")[:, 1:] > mine("champion_hit_at")[:, :-1]
    out["hp_lost"] = lost.sum(1)
    out["hp_lost_with_champion_hit"] = np.where(from_champion, lost, 0).sum(1)

    # Spacing.
    enemy_ready = theirs("attack_ready_at") <= now
    out["near_ticks"] = near.sum(1)
    out["in_reach"] = (near & (distance <= REACH_ON_CHAMPION)).sum(1)
    out["in_reach_enemy_ready"], out["enemy_ready"] = (near & enemy_ready & (distance <= REACH_ON_CHAMPION)).sum(1), (near & enemy_ready).sum(1)
    out["in_reach_enemy_spent"], out["enemy_spent"] = (near & ~enemy_ready & (distance <= REACH_ON_CHAMPION)).sum(1), (near & ~enemy_ready).sum(1)
    lane = alive & np.isfinite(mine("front")) & (mine("x") > -3000.0)
    out["lane_ticks"] = lane.sum(1)
    out["behind_front"] = np.where(lane, np.nan_to_num(mine("front")) - mine("x"), 0).sum(1)

    # Where the waves meet, from this side: above 0 is the enemy's half.
    meet = (mine("front") - theirs("front")) / 2
    fighting = np.isfinite(meet)
    out["fight_ticks"], out["fight_x"] = fighting.sum(1), np.where(fighting, np.nan_to_num(meet), 0).sum(1)
    tower_edge = ENEMY_TOWER_X - VALUES["tower.attack_range"]
    out["fight_at_enemy_tower"], out["fight_at_own_tower"] = (fighting & (np.nan_to_num(meet) > tower_edge)).sum(1), (fighting & (np.nan_to_num(meet) < -tower_edge)).sum(1)

    # Farming, and what is left to the enemy.
    last = {name: d[name][:, -1] - d[name][:, 0] for name in ("gold", "creep_score", "kills", "xp")}
    for name, value in last.items():
        out[name], out[f"enemy_{name}"] = value[:, seat] / (100 if name in ("gold", "xp") else 1), value[:, foe] / (100 if name in ("gold", "xp") else 1)
    out["lead"] = out["gold"] - out["enemy_gold"]
    held = alive & (mine("enemy_in_reach") > 0) & ((ready <= now) | (action == WINDING))
    killable = mine("killable_in_reach") > 0
    for name, moments in (("killable", held & killable), ("no_killable", held & ~killable)):
        out[f"ready_{name}"], out[f"patient_{name}"] = moments.sum(1), (moments & (action != WINDING)).sum(1)

    # Recalls and deaths.
    order = mine("order")
    share = mine("hp") / MAX_HP[mine("level")]
    begins = (order[:, 1:] == RECALL) & (order[:, :-1] != RECALL)
    done = (order[:, :-1] == RECALL) & (order[:, 1:] != RECALL) & (mine("x")[:, 1:] < -OWN_BASE_X + 1.0) & (mine("x")[:, :-1] > -OWN_BASE_X + 1.0)
    out["recalls_begun"], out["recalls"] = begins.sum(1), done.sum(1)
    out["hp_share_at_recall"] = np.where(done, share[:, :-1], 0).sum(1)
    dies = alive[:, :-1] & ~alive[:, 1:]
    out["deaths"] = dies.sum(1)
    credited = np.diff(theirs("kills"), axis=1) > 0
    out["executions"] = (dies & ~credited).sum(1)
    five = 5 * TICKS
    before = np.zeros_like(share[:, :-1])
    before[:, five:] = share[:, :-1][:, :-five]
    out["hp_share_5_s_before_execution"] = np.where(dies & ~credited, before, 0).sum(1)

    # Where a rule of the engine could be used (s3_closeout.md section 5).
    in_tower = alive & (np.minimum(mine("to_enemy_outer"), mine("to_enemy_inner")) <= TOWER_REACH)
    out["in_tower_s"] = in_tower.sum(1) / TICKS
    out["behind_tower_s"] = (alive & (mine("x") > ENEMY_TOWER_X) & np.isfinite(mine("to_enemy_outer"))).sum(1) / TICKS
    out["behind_spawn_s"] = (alive & (mine("x") > VALUES["lane.minion_spawn_x"])).sum(1) / TICKS
    out["tower_on_me_s"] = (alive & mine("tower_on_champion")).sum(1) / TICKS
    dodges, tower_hits = np.zeros(games), np.zeros(games)
    for game, tick in zip(*np.nonzero(landed)):
        shots = np.flatnonzero(launch[game, max(tick - 15, 0) : tick + 1])
        if len(shots) and in_tower[game, max(tick - 15, 0) + shots[0]]:
            tower_hits[game] += 1
            dodges[game] += not in_tower[game, tick]
    out["hits_from_tower_reach"], out["tower_dodges"] = tower_hits, dodges
    return out


# name: (numerator, denominator, scale, the exposure that must reach 60 s in ticks, or None)
STATISTICS = {
    "gold lead per 10 min": ("lead", "minutes", 10, None),
    "creep score per 10 min": ("creep_score", "minutes", 10, None),
    "enemy creep score per 10 min": ("enemy_creep_score", "minutes", 10, None),
    "enemy experience per 10 min": ("enemy_xp", "minutes", 10, None),
    "kills per 10 min": ("kills", "minutes", 10, None),
    "deaths per 10 min": ("deaths", "minutes", 10, None),
    "executions per 10 min (no recent champion hit)": ("executions", "minutes", 10, None),
    "HP share 5 s before an execution": ("hp_share_5_s_before_execution", "executions", 1, None),
    "recalls per 10 min": ("recalls", "minutes", 10, None),
    "recalls begun per 10 min": ("recalls_begun", "minutes", 10, None),
    "HP share at a recall": ("hp_share_at_recall", "recalls", 1, None),
    "waits with a killable minion in reach (share)": ("patient_killable", "ready_killable", 1, "ready_killable"),
    "waits with no killable minion in reach (share)": ("patient_no_killable", "ready_no_killable", 1, "ready_no_killable"),
    "minutes near the enemy champion per 10 min": ("near_minutes", "minutes", 10, None),
    "attacks on the champion per minute near it": ("launches", "near_minutes", 1, "near_ticks"),
    "attacks on the champion that land (share)": ("landed", "launches", 1, None),
    "cancelled attacks on the champion per 10 min": ("cancelled", "minutes", 10, None),
    "begins an attack when it could, enemy winding up on a minion (per s)": ("began_busy", "could_busy", TICKS, "could_busy"),
    "begins an attack when it could, enemy not winding up (per s)": ("began_idle", "could_idle", TICKS, "could_idle"),
    "the same with the enemy's timing shifted, winding up (per s)": ("began_busy_shifted", "could_busy_shifted", TICKS, "could_busy_shifted"),
    "the same with the enemy's timing shifted, not (per s)": ("began_idle_shifted", "could_idle_shifted", TICKS, "could_idle_shifted"),
    "melee minions called at an attack": ("called_at_launch", "launches", 1, None),
    "melee minions called on average when it could attack": ("called_when_possible", "could", 1, "could"),
    "minion-seconds of attention per 10 min": ("minion_seconds_on_me", "minutes", 10, None),
    "HP lost per 10 min": ("hp_lost", "minutes", 10, None),
    "HP lost in ticks with a champion's hit per 10 min": ("hp_lost_with_champion_hit", "minutes", 10, None),
    "in reach of the enemy, its attack ready (share)": ("in_reach_enemy_ready", "enemy_ready", 1, "enemy_ready"),
    "in reach of the enemy, its attack spent (share)": ("in_reach_enemy_spent", "enemy_spent", 1, "enemy_spent"),
    "distance behind the leading allied minion": ("behind_front", "lane_ticks", 1, "lane_ticks"),
    "where the waves meet (above 0: enemy half)": ("fight_x", "fight_ticks", 1, "fight_ticks"),
    "waves meet at the enemy tower (share)": ("fight_at_enemy_tower", "fight_ticks", 1, "fight_ticks"),
    "waves meet at the own tower (share)": ("fight_at_own_tower", "fight_ticks", 1, "fight_ticks"),
    "seconds in the enemy tower's reach per 10 min": ("in_tower_s", "minutes", 10, None),
    "seconds as the tower's target per 10 min": ("tower_on_me_s", "minutes", 10, None),
    "seconds behind the enemy outer tower per 10 min": ("behind_tower_s", "minutes", 10, None),
    "seconds behind the enemy spawn per 10 min": ("behind_spawn_s", "minutes", 10, None),
    "hits on the champion fired inside the tower's reach per 10 min": ("hits_from_tower_reach", "minutes", 10, None),
    "of those, landed from outside it (tower dodges) per 10 min": ("tower_dodges", "minutes", 10, None),
}


def statistics(parts: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, dict]:
    games = len(parts["games"])
    draws = rng.integers(0, games, size=(1000, games))
    out = {}
    for name, (top, bottom, scale, exposure) in STATISTICS.items():
        a, b = parts[top].astype(float), parts[bottom].astype(float)
        enough = b.sum() > 0 and (exposure is None or parts[exposure].sum() >= 60 * TICKS) and (bottom == "minutes" or (b > 0).sum() >= 10)
        if not enough:
            out[name] = {"value": None}
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            boot = scale * a[draws].sum(1) / b[draws].sum(1)
        low, high = np.nanpercentile(boot, (2.5, 97.5))
        out[name] = {"value": float(scale * a.sum() / b.sum()), "low": float(low), "high": float(high)}
    return out


def text_of(row: dict) -> str:
    if row["value"] is None:
        return "not estimable"
    digits = 0 if abs(row["value"]) >= 100 else (1 if abs(row["value"]) >= 10 else 2)
    return f"{row['value']:.{digits}f} [{row['low']:.{digits}f}, {row['high']:.{digits}f}]"


def matches_of(text: str, args, untrained: str) -> tuple[Player, list[Player]]:
    name, _, path = text.partition("=")
    player = Player("random", "random") if name == "random" else Player(name, "actor", path or untrained, greedy=not args.sampled)
    opponents = {"itself": player, **{kind: Player(kind, "controller") for kind in ("LAST_HITTER", "PUSHER", "STILL")}}
    return player, [opponents[name] for name in args.opponents]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("players", nargs="+", metavar="NAME=ACTOR")
    parser.add_argument("--opponents", nargs="+", default=["itself", "LAST_HITTER", "PUSHER", "STILL"], choices=["itself", "LAST_HITTER", "PUSHER", "STILL"])
    parser.add_argument("--sampled", action="store_true")
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out")
    args = parser.parse_args()
    book = start_book.read(BOOK, RULES)
    cfg = Config(ruleset=str(RULESET_PATH), episode_ticks=18000)
    torch.manual_seed(args.seed)
    untrained = str(Path(tempfile.mkdtemp()) / "untrained.pt")
    torch.save(policy.Actor(128).state_dict(), untrained)
    rng = np.random.default_rng(args.seed)
    table = {}
    for text in args.players:
        player, opponents = matches_of(text, args, untrained)
        for opponent in opponents:
            begun = time.perf_counter()
            match = play_match(book, cfg, (player, opponent), args.seed, args.device)
            parts = sums(match, 0)
            if opponent is player:
                other = sums(match, 1)
                parts = {key: parts[key] + other[key] for key in parts}
            table[f"{player.name} vs {'itself' if opponent is player else opponent.name}"] = statistics(parts, rng)
            if opponent.kind == "controller" and opponent.name != "STILL" and text == args.players[0]:
                table[f"{opponent.name} vs {player.name}"] = statistics(sums(match, 1), rng)
            print(f"# {player.name} vs {opponent.name}: {time.perf_counter() - begun:.0f} s", file=sys.stderr)
    Path(untrained).unlink()
    for column in table:
        print(f"\n== {column}")
        for name in STATISTICS:
            print(f"  {name:<72}{text_of(table[column][name])}")
    if args.out:
        Path(args.out).write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
