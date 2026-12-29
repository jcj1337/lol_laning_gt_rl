"""Whole episodes against the scripted controllers, with the diagnostics of docs/v2/f0_pilots.md.

    python -m lanesim.rl.evaluate --checkpoint DIR/checkpoint.pt --book held_out.book
    python -m lanesim.rl.evaluate --book held_out.book --episode-ticks 150 --controllers STILL

With a book, game g begins from start g (`starts_in_order`), so every start is played
equally often. Without one, every game begins at 0:00.

Each controller is met untimed and timed (f0_pilots.md section 9). Against each, seat 0 is
played by the checkpoint with sampled and with greedy actions, and by two baselines that
need no checkpoint: the uniform-random policy that respects the masks, and an agent that
always chooses Continue.

A controller can sit only at seat 1, so its own farming score is measured there, against
the idle agent. From 0:00 the lane is an exact mirror and that game is the one the agent
plays. A book's starts are not symmetric, so the controller needs `--mirror-book`: the
same starts seen in the mirror, which v2/studies/f0_pilots/build_books.py writes beside
each book. Without it a book gets no row for the controller.

Without a book, the games of one batch differ only by the tick of the step at which seat
0's order takes effect and by the sampling. Greedy play then has few distinct games, and
its standard error is smaller than the number of games suggests.

A checkpoint is read from a `held_out_final` book that is neither its run's training book
nor its stopping book, by content and not by name. `--any-book` lifts that, for a
diagnosis such as whether the agent memorized its training starts. The baselines alone
may be measured on any book.

An evaluation of more than 200,000 agent transitions needs `--confirm-long-run`, as a
training run does. The size counts every game that is played, whoever plays seat 0.
"""

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import lanesim
from lanesim import start_book
from lanesim.rl import budget, checkpoint, policy
from lanesim.rl.diagnostics import FIELD, diagnose
from lanesim.rl.ppo import Config
from lanesim.rl.random_policy import random_actions

CONTROLLERS = ("STILL", "PASSIVE", "LAST_HITTER", "PUSHER")
TEN_MINUTES_S = 600.0
GAMES_WITHOUT_BOOK = 32

# What a pass line can be set on, from a row of `measure`.
SCORES = {
    "gold_share": lambda row: None if row["empty_episodes"] is None else 1.0 - row["empty_episodes"],
    "creep_score": lambda row: row["creep_score"],
    "gold": lambda row: row["gold"],
    # The lower end of the 95% interval of the earned-gold lead: above 0, the lead excludes zero (criterion C1).
    "lead_low": lambda row: None if row["gold_lead_per_10_min_se"] is None else row["gold_lead_per_10_min"] - 1.96 * row["gold_lead_per_10_min_se"],
}


class ActorPlayer:
    """Seat 0 of every game, played by an actor."""

    def __init__(self, actor: policy.Actor, games: int, device: torch.device, greedy: bool, seed: int):
        self.actor, self.device, self.greedy = actor, device, greedy
        self.h = torch.zeros(games, actor.width, device=device)
        self.no_reset = torch.zeros(1, games, device=device)
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(seed)

    @torch.no_grad()
    def act(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        logits, self.h = self.actor(torch.from_numpy(obs).to(self.device)[None], self.h, self.no_reset)
        log_probs = policy.head_log_probs(logits[0], torch.from_numpy(mask).to(self.device))
        return policy.sample(log_probs, self.generator, greedy=self.greedy).cpu().numpy()


class RandomPlayer:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return random_actions(mask, self.rng)


class ContinuePlayer:
    def act(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return np.zeros((len(obs), 4), dtype=np.int32)


def play_agent_transitions(games: int, episode_ticks: int, decision_interval: int) -> int:
    """The agent transitions of seat 0 when `play` runs one whole episode of every game."""
    return games * math.ceil(episode_ticks / decision_interval)


def build_env(rules: lanesim.Ruleset, cfg: Config, book: start_book.StartBook | None, games: int | None, seed: int, threads: int) -> lanesim.VecEnv:
    """The batch an evaluation plays: the run's interval, delay and episode length, and one game per start of the book."""
    games = games or (len(book) if book else GAMES_WITHOUT_BOOK)
    return lanesim.VecEnv(rules, games, decision_interval=cfg.decision_interval, observation_delay=cfg.observation_delay,
                          episode_ticks=cfg.episode_ticks, seed=seed, random_phases=cfg.random_phases, threads=threads,
                          starts=book.snapshots if book else [], starts_in_order=True)


@dataclass
class Played:
    """One episode of every game of a batch."""

    final: np.ndarray  # (games, 2, INFO_SIZE): each game's final info
    ends: np.ndarray  # (games,): how each game's episode ended, an EpisodeEnd
    gold_steps: np.ndarray  # (games, 2): the environment steps in which the seat's own gold changed
    steps: int  # environment steps per game

    def of_games(self, chosen: np.ndarray) -> "Played":
        return Played(self.final[chosen], self.ends[chosen], self.gold_steps[chosen], self.steps)


def play(env: lanesim.VecEnv, player, episode_ticks: int, controller: str | list[str], timed: bool) -> Played:
    """One whole episode of every game, seat 0 played by `player` and seat 1 by a controller, or by the one that a list names for each game."""
    games = env.games
    by_game = [controller] * games if isinstance(controller, str) else controller
    for game, name in enumerate(by_game):
        env.set_opponent(game, lanesim.BotKind[name], timed=timed)
    env.reset()
    steps = math.ceil(episode_ticks / env.decision_interval)
    actions = np.zeros((games, lanesim.SEATS, 4), dtype=np.int32)
    played = Played(np.zeros((games, lanesim.SEATS, lanesim.INFO_SIZE)), np.zeros(games, dtype=np.uint8),
                    np.zeros((games, lanesim.SEATS), dtype=np.int64), steps)
    gold = env.info[:, :, FIELD["gold"]].copy()
    for _ in range(steps):
        actions[:, 0] = player.act(env.obs[:, 0].copy(), env.mask[:, 0].copy())
        env.step(actions)
        ended = env.ended != 0
        # A cut game's `info` already belongs to its next episode, whose gold starts at 0.
        played.gold_steps += np.where(ended[:, None], env.final_info[:, :, FIELD["gold"]], env.info[:, :, FIELD["gold"]]) != gold
        gold = env.info[:, :, FIELD["gold"]].copy()
        # A game that the engine fails restarts early, so only each game's first ending is kept.
        first = ended & (played.ends == 0)
        played.final[first] = env.final_info[first]
        played.ends[first] = env.ended[first]
    return played


def measure(played: Played, seat: int, decision_interval: int, episode_ticks: int) -> dict:
    """The scores and diagnostics of one seat over the whole episodes, each with its standard error over games.

    `own_gold_rate` is the share of the seat's environment steps in which its own gold
    changed. Against a controller that earns nothing it is the share of agent transitions
    with a non-zero reward.
    """
    final, ends = played.final, played.ends
    whole = ends == int(lanesim.EpisodeEnd.TRUNCATED)
    count = int(whole.sum())
    row = {"games": count, "failed": int((ends == int(lanesim.EpisodeEnd.FAILED)).sum()), "refused": int((ends == int(lanesim.EpisodeEnd.REFUSED)).sum())}
    if not count:
        return row
    per_ten_minutes = TEN_MINUTES_S / (episode_ticks / lanesim.TICKS_PER_SECOND)
    lead = (final[whole, seat, FIELD["gold"]] - final[whole, 1 - seat, FIELD["gold"]]) * per_ten_minutes
    row["gold_lead_per_10_min"] = float(lead.mean())
    row["gold_lead_per_10_min_se"] = float(lead.std(ddof=1) / math.sqrt(count)) if count > 1 else None
    row["own_gold_rate"] = int(played.gold_steps[whole, seat].sum()) / (played.steps * count)
    row.update(diagnose(final[whole, seat], decision_interval, with_se=True))
    del row["episodes"]
    return row


def evaluate(checkpoint_path: str | Path | None = None, cfg: Config | None = None, book_path: str | Path | None = None,
             games: int | None = None, device: str = "cpu", seed: int = 0, threads: int = 1,
             controllers: tuple[str, ...] = CONTROLLERS, timings: tuple[bool, ...] = (False, True), baselines: bool = True,
             mirror_book_path: str | Path | None = None, any_book: bool = False) -> list[dict]:
    """One row per player, controller and timing.

    The environment's settings come from the checkpoint's configuration, or from `cfg` when
    there is no checkpoint. `cfg` given with a checkpoint replaces the saved settings.

    With a checkpoint, the book must be a `held_out_final` one whose starts are not those of
    the run's training or stopping book. `any_book` lifts that.
    """
    actor = None
    if checkpoint_path is not None:
        saved = checkpoint.saved_config(checkpoint_path)
        cfg = cfg or saved
        rules = lanesim.load_ruleset(cfg.ruleset)
        actor = policy.Actor(saved.width).to(device)
        record = checkpoint.load(checkpoint_path, rules, device)
        actor.load_state_dict(record["actor"])
    else:
        cfg = cfg or Config()
        rules = lanesim.load_ruleset(cfg.ruleset)
    book = start_book.read(book_path, rules) if book_path else None
    if book and actor is not None and not any_book:
        start_book.require_split(book, "held_out_final", "the final reading of a checkpoint", record["books"])
    env = build_env(rules, cfg, book, games, seed, threads)
    # Where a controller at seat 1 meets the starts that seat 0 meets in `env`.
    mirror = env if book is None else None
    if mirror_book_path:
        mirror = build_env(rules, cfg, start_book.read(mirror_book_path, rules), games, seed, threads)

    rows = []
    for name in controllers:
        for timed in timings:
            players = {}
            if actor is not None:
                players["sampled"] = ActorPlayer(actor, env.games, torch.device(device), greedy=False, seed=seed)
                players["greedy"] = ActorPlayer(actor, env.games, torch.device(device), greedy=True, seed=seed)
            if baselines:
                players["uniform_random"] = RandomPlayer(seed)
                players["always_continue"] = ContinuePlayer()
            about = {"controller": name, "timed": timed, "episode_game_time_s": cfg.episode_ticks / lanesim.TICKS_PER_SECOND,
                     "book": book.name if book else None}
            for label, player in players.items():
                played = play(env, player, cfg.episode_ticks, name, timed)
                rows.append({"player": label, "seat": 0, **about, **measure(played, 0, cfg.decision_interval, cfg.episode_ticks)})
            if baselines and mirror is not None:
                played = play(mirror, ContinuePlayer(), cfg.episode_ticks, name, timed)
                rows.append({"player": "controller", "seat": 1, **about, **measure(played, 1, cfg.decision_interval, cfg.episode_ticks)})
    return rows


def with_error(row: dict, name: str, digits: int) -> str:
    value, se = row.get(name), row.get(name + "_se")
    if value is None:
        return "-"
    return f"{value:.{digits}f}" + (f" +-{se:.{digits}f}" if se is not None else "")


COLUMNS = (("gold", 1), ("creep_score", 2), ("own_gold_rate", 4), ("opportunity_rate", 2), ("opportunity_share", 2), ("capture", 2),
           ("masked_rate", 3), ("stale_rate", 3), ("overflow_minions", 3))


def print_rows(rows: list[dict]) -> None:
    print(f"{'player':<16}{'seat':>4}  {'controller':<12}{'timed':<6}{'games':>6}" + "".join(f"{name:>19}" for name, _ in COLUMNS))
    for row in rows:
        head = f"{row['player']:<16}{row['seat']:>4}  {row['controller']:<12}{('yes' if row['timed'] else 'no'):<6}{row['games']:>6}"
        if not row["games"]:
            print(head + f"  no whole episode: failed {row['failed']}, refused {row['refused']}")
            continue
        print(head + "".join(f"{with_error(row, name, digits):>19}" for name, digits in COLUMNS))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", help="without it, only the baselines are measured")
    parser.add_argument("--book", help="a held-out start book. Without it every game begins at 0:00")
    parser.add_argument("--mirror-book", help="the same starts in the mirror, for the controller's own score at seat 1")
    parser.add_argument("--ruleset", help="the ruleset file, when not at the path the checkpoint recorded")
    parser.add_argument("--games", type=int, help="the number of games. By default one per start of the book, or 32 without a book")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--episode-ticks", type=int, help="the length of an episode in simulation ticks, when not the checkpoint's")
    parser.add_argument("--decision-interval", type=int, help="when not the checkpoint's")
    parser.add_argument("--observation-delay", type=int, help="when not the checkpoint's")
    parser.add_argument("--controllers", nargs="+", default=list(CONTROLLERS), choices=list(lanesim.BotKind.__members__))
    parser.add_argument("--timing", choices=("both", "untimed", "timed"), default="both")
    parser.add_argument("--baselines", action=argparse.BooleanOptionalAction, default=True, help="also play the random and the idle agent")
    parser.add_argument("--any-book", action="store_true",
                        help="read the checkpoint from a book that is not a final held-out one, or that its run trained or stopped on")
    parser.add_argument("--confirm-long-run", action="store_true", help="the owner approved an evaluation above 200,000 agent transitions")
    parser.add_argument("--out", help="also write the rows to this JSON file")
    args = parser.parse_args(argv)

    cfg = checkpoint.saved_config(args.checkpoint) if args.checkpoint else Config()
    for name in ("ruleset", "episode_ticks", "decision_interval", "observation_delay"):
        if getattr(args, name) is not None:
            setattr(cfg, name, getattr(args, name))
    timings = {"both": (False, True), "untimed": (False,), "timed": (True,)}[args.timing]

    games = args.games or (len(start_book.header(args.book)["starts"]) if args.book else GAMES_WITHOUT_BOOK)
    # Per controller and timing: the checkpoint sampled and greedy, the two baselines, and the controller's own game.
    plays = (2 if args.checkpoint else 0) + (2 if args.baselines else 0) + (1 if args.baselines and (args.mirror_book or not args.book) else 0)
    planned = len(args.controllers) * len(timings) * plays * play_agent_transitions(games, cfg.episode_ticks, cfg.decision_interval)
    try:
        budget.check(planned, args.confirm_long_run,
                     f"this evaluation is {planned:,} agent transitions: {len(args.controllers) * len(timings) * plays} plays of {games} games "
                     f"of {cfg.episode_ticks:,} simulation ticks")
        rows = evaluate(args.checkpoint, cfg, args.book, args.games, args.device, args.seed, args.threads,
                        tuple(args.controllers), timings, args.baselines, args.mirror_book, args.any_book)
    except (budget.BudgetNotApproved, start_book.WrongSplit) as refusal:
        print(refusal, file=sys.stderr)
        return 2
    print_rows(rows)
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
