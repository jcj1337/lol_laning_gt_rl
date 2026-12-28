"""Training from the command line.

    python -m lanesim.rl.train --games 64 --rollout 64 --iterations 2 --device cpu --out DIR --seed 0
    python -m lanesim.rl.train --resume DIR --iterations 4

One iteration is one rollout and one update. A line of DIR/metrics.jsonl is written per
iteration, and DIR/checkpoint.pt when the run stops and every `--checkpoint-every`
iterations.

A checkpoint holds the running games and the policy's memory of them beside the networks,
so saving changes nothing about the run: on the CPU, a run that is stopped and resumed
gives the parameters of the unbroken run, wherever its checkpoints fall.

With `--eval-every`, a line of DIR/evaluation.jsonl is written every so many iterations:
whole episodes from a held-out start book against every controller of `--eval-controllers`, with sampled and with greedy actions. With
`--pass-line` the run stops early when two evaluations in a row meet the line
(docs/v2/f0_pilots.md section 10.1). `--pause-on-plateau` saves and stops at the first
evaluation that reads as a plateau, and `--resume` goes on from there. `--max-minutes` ends
the run with a last evaluation before that much time has passed, evaluations included.
Every evaluation keeps its actor in DIR/actors, for reading how the behaviour changed.

`--init-actor FILE` begins a new run from the actor of an earlier one, and `--critic-warmup N`
lets only the critic learn in the first N iterations.

A new run needs a folder that holds no earlier run. A resumed run first cuts both files
back to the checkpoint's iteration, so that no iteration is written twice.

`--resume` continues with the saved configuration. Beside `--iterations` it takes only
`--ruleset`, `--device` and `--start-book`, and any other option is an error.

A run of more than 200,000 agent transitions needs `--confirm-long-run`. That flag means
the owner approved the compute budget. The periodic evaluations count toward that size.
"""

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

import lanesim
from lanesim import start_book
from lanesim.rl import budget, checkpoint, evaluate, ppo, selfplay
from lanesim.rl.policy import Actor, Critic
from lanesim.rl.ppo import Config

RUN_FILES = ("checkpoint.pt", "metrics.jsonl", "evaluation.jsonl")
# What `--resume` takes beside the saved configuration.
RESUME_OPTIONS = ("iterations", "ruleset", "device", "start_book")


class RunFolderInUse(ValueError):
    """A new run was pointed at a folder that holds an earlier run."""


def planned_training_transitions(cfg: Config) -> int:
    return cfg.iterations * cfg.rollout * selfplay.agent_rows(cfg)


def planned_evaluations(cfg: Config) -> int:
    """How many times the learning curve is read: every `eval_every` iterations, and at the last one."""
    if not cfg.eval_every:
        return 0
    return cfg.iterations // cfg.eval_every + (1 if cfg.iterations % cfg.eval_every else 0)


def planned_evaluation_transitions(cfg: Config) -> int:
    """The agent transitions of the run's periodic evaluations: each plays every start twice per controller, sampled and greedy."""
    if not cfg.eval_every:
        return 0
    games = len(start_book.header(cfg.eval_book)["starts"]) if cfg.eval_book else evaluate.GAMES_WITHOUT_BOOK
    return planned_evaluations(cfg) * len(cfg.eval_controllers) * 2 * evaluate.play_agent_transitions(games, cfg.episode_ticks, cfg.decision_interval)


def planned_agent_transitions(cfg: Config) -> int:
    """Everything the run plays: its training and its periodic evaluations."""
    return planned_training_transitions(cfg) + planned_evaluation_transitions(cfg)


def check_budget(cfg: Config, confirmed: bool) -> None:
    training, evaluation = planned_training_transitions(cfg), planned_evaluation_transitions(cfg)
    budget.check(training + evaluation, confirmed,
                 f"this run is {training + evaluation:,} agent transitions, {training:,} of training and {evaluation:,} "
                 f"in its {planned_evaluations(cfg)} evaluation(s)")


def critic_value_gold(rollout: ppo.Rollout) -> dict:
    """What the critic gives, in gold, to the first view of an episode and to the view at its end.

    The value at a truncation is part of the target, and play after it never corrects it. If
    it grows while the gold earned does not, the policy is learning from the critic's own
    guess (docs/v2/f0_pilots.md section 10.9).
    """
    def mean(values: torch.Tensor) -> float | None:
        return float(values.mean()) * lanesim.REWARD_GOLD_SCALE if values.numel() else None

    return {"episode_start": mean(rollout.value[1:][rollout.ended[:-1]]), "episode_end": mean(rollout.cut_value[rollout.ended])}


class Trainer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.rules = lanesim.load_ruleset(cfg.ruleset)
        self.device = torch.device(cfg.device)
        torch.manual_seed(cfg.seed)
        self.actor = Actor(cfg.width).to(self.device)
        self.critic = Critic(cfg.width).to(self.device)
        self.optimizer = torch.optim.Adam([*self.actor.parameters(), *self.critic.parameters()], lr=cfg.learning_rate)
        self.normalizer = ppo.ReturnNormalizer()
        self.sampling = torch.Generator(device=self.device)
        self.sampling.manual_seed(cfg.seed)
        self.shuffling = np.random.default_rng(cfg.seed)
        self.iteration = 0
        self.counters = {"environment_steps": 0, "agent_transitions": 0, "simulation_ticks": 0}
        # Seconds spent in `iterate` over the whole run, across resumes.
        self.wall_s = 0.0
        # Seconds the run has taken, evaluations and saving included, across resumes.
        self.run_s = 0.0
        self.book = start_book.read(cfg.start_book, self.rules) if cfg.start_book else None
        if self.book:
            start_book.require_split(self.book, "training", "training")
        # The book of the learning curve. It decides when the run stops, so it is neither the
        # training book nor the book kept for the final reading.
        self.eval_book = start_book.read(cfg.eval_book, self.rules) if cfg.eval_every and cfg.eval_book else None
        if self.eval_book:
            start_book.require_split(self.eval_book, "held_out_stopping", "the learning curve",
                                     {"training": self.book.digest() if self.book else ""})
        # The first episodes are staggered: otherwise every game of the batch is at the same
        # game time, and a rollout holds a few seconds of one stretch of the game.
        self.env = lanesim.VecEnv(self.rules, cfg.games, decision_interval=cfg.decision_interval, observation_delay=cfg.observation_delay,
                                  episode_ticks=cfg.episode_ticks, seed=cfg.seed, random_phases=cfg.random_phases,
                                  stagger_first_episode=True, threads=cfg.threads, starts=self.book.snapshots if self.book else [])
        self.collector = selfplay.Collector(self.env, self.actor, self.critic, cfg, self.device, self.sampling)

    def iterate(self) -> dict:
        """One rollout and one update. Returns the iteration's line of metrics."""
        cfg = self.cfg
        begun = time.perf_counter()
        rollout, episodes, wall = self.collector.collect(cfg.rollout, self.normalizer)
        update_begun = time.perf_counter()
        stats = ppo.update(self.actor, self.critic, self.optimizer, self.normalizer, rollout, cfg, self.shuffling,
                           train_actor=self.iteration >= cfg.critic_warmup)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        ended = time.perf_counter()
        wall["update"] = ended - update_begun
        wall["total"] = ended - begun

        steps = cfg.rollout * cfg.games
        transitions = cfg.rollout * selfplay.agent_rows(cfg)
        self.iteration += 1
        self.counters["environment_steps"] += steps
        self.counters["agent_transitions"] += transitions
        # A game that the engine failed stops inside its step, so this is an upper bound when `episode_ends` reports FAILED.
        self.counters["simulation_ticks"] += steps * cfg.decision_interval
        self.wall_s += wall["total"]
        return {
            "iteration": self.iteration,
            **self.counters,
            "game_time_s": self.counters["simulation_ticks"] / lanesim.TICKS_PER_SECOND,
            "rollout_game_time_s": cfg.rollout * cfg.decision_interval / lanesim.TICKS_PER_SECOND,
            "wall_s": wall,
            "wall_total_s": self.wall_s,
            "agent_transitions_per_s": transitions / wall["total"],
            "environment_steps_per_s": steps / wall["total"],
            "episode_ends": episodes.ends,
            "episodes": episodes.report(),
            "reward_sparsity": episodes.reward_sparsity(rollout.reward.cpu().numpy()),
            "explained_variance": stats["explained_variance"],
            "critic_value_gold": critic_value_gold(rollout),
            "entropy": stats["entropy"],
            "entropy_per_head": stats["entropy_per_head"],
            "approx_kl": stats["approx_kl"],
            "clip_fraction": stats["clip_fraction"],
            "policy_loss": stats["policy_loss"],
            "value_loss": stats["value_loss"],
            "gamma": stats["gamma"],
            "gae_lambda": stats["gae_lambda"],
        }

    def save(self, path: str | Path) -> None:
        """Writes everything the next iteration depends on. The run itself is left as it was."""
        checkpoint.save(path, {
            "config": dataclasses.asdict(self.cfg),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "normalizer": self.normalizer.state(),
            "iteration": self.iteration,
            "counters": dict(self.counters),
            "wall_s": self.wall_s,
            "run_s": self.run_s,
            "torch_rng": self.sampling.get_state(),
            "numpy_rng": self.shuffling.bit_generator.state,
            "games": checkpoint.pack_games(self.env.snapshot()),
            # What a later evaluation must not be read from (lanesim.rl.evaluate).
            "books": {"training": self.book.digest() if self.book else "", "stopping": self.eval_book.digest() if self.eval_book else ""},
            "actor_h": self.collector.actor_h,
            "critic_h": self.collector.critic_h,
        }, self.rules)

    def load(self, record: dict) -> None:
        """Continues from a checkpoint's record. Raises CheckpointMismatch when its games are not this trainer's games."""
        collector = self.collector
        if record["actor_h"].shape != collector.actor_h.shape or record["critic_h"].shape != collector.critic_h.shape:
            raise checkpoint.CheckpointMismatch("the checkpoint was saved with another number of games, controller share or network width")
        try:
            self.env.restore(checkpoint.unpack_games(record["games"]))
        except ValueError as refusal:
            raise checkpoint.CheckpointMismatch(f"the checkpoint's saved games do not fit this run: {refusal}") from refusal
        collector.actor_h = record["actor_h"].to(self.device)
        collector.critic_h = record["critic_h"].to(self.device)
        self.actor.load_state_dict(record["actor"])
        self.critic.load_state_dict(record["critic"])
        self.optimizer.load_state_dict(record["optimizer"])
        self.normalizer.load(record["normalizer"])
        self.iteration = record["iteration"]
        self.counters = dict(record["counters"])
        self.wall_s = record["wall_s"]
        self.run_s = record.get("run_s", record["wall_s"])
        self.sampling.set_state(record["torch_rng"].cpu())
        self.shuffling.bit_generator.state = record["numpy_rng"]

    @staticmethod
    def resume(path: str | Path, ruleset: str | None = None, device: str | None = None, start_book: str | None = None) -> "Trainer":
        """The trainer a checkpoint was saved from, with its games where they were.

        `ruleset`, `device` and `start_book` replace the saved ones when given: the first
        and the last for a file that has moved, not for another one.
        """
        cfg = checkpoint.saved_config(path)
        if ruleset is not None:
            cfg.ruleset = ruleset
        if device is not None:
            cfg.device = device
        if start_book is not None:
            cfg.start_book = start_book
        trainer = Trainer(cfg)
        trainer.load(checkpoint.load(path, trainer.rules, trainer.device))
        return trainer


class LearningCurve:
    """The periodic evaluation of a run: whole episodes at seat 0 against each controller,
    from a held-out book in order, with its own games and its own random stream. Nothing
    of the training run is read but the actor, and nothing of it is changed.

    All controllers are met in one batch, which holds the book once for each of them."""

    def __init__(self, trainer: Trainer):
        cfg = trainer.cfg
        self.trainer, self.cfg = trainer, cfg
        self.book = trainer.eval_book
        starts = len(self.book) if self.book else evaluate.GAMES_WITHOUT_BOOK
        self.controller_of = [name for name in cfg.eval_controllers for _ in range(starts)]
        self.env = evaluate.build_env(trainer.rules, cfg, self.book, len(self.controller_of), cfg.seed + 1, cfg.threads)

    def line(self) -> dict:
        trainer, cfg = self.trainer, self.cfg
        begun = time.perf_counter()
        line = {"iteration": trainer.iteration, **trainer.counters, "wall_s": trainer.wall_s,
                "game_time_s": trainer.counters["simulation_ticks"] / lanesim.TICKS_PER_SECOND,
                "book": self.book.name if self.book else None, "controllers": list(cfg.eval_controllers), "timed": cfg.controllers_timed,
                "by_controller": {name: {} for name in cfg.eval_controllers}}
        for label, greedy in (("sampled", False), ("greedy", True)):
            player = evaluate.ActorPlayer(trainer.actor, self.env.games, trainer.device, greedy, seed=cfg.seed * 1_000_003 + trainer.iteration)
            played = evaluate.play(self.env, player, cfg.episode_ticks, self.controller_of, cfg.controllers_timed)
            line[label] = evaluate.measure(played, 0, cfg.decision_interval, cfg.episode_ticks)
            for name in cfg.eval_controllers:
                of_it = played.of_games(np.array(self.controller_of) == name)
                line["by_controller"][name][label] = evaluate.measure(of_it, 0, cfg.decision_interval, cfg.episode_ticks)
        line["score_name"] = cfg.pass_score
        line["score"] = lowest_score(line, cfg.pass_score, "greedy")
        line["evaluation_wall_s"] = time.perf_counter() - begun
        return line


def lowest_score(line: dict, name: str, label: str) -> float | None:
    """The score against the controller it is lowest against, or None when one has no whole episode."""
    rows = [of_it[label] for of_it in line["by_controller"].values()]
    scores = [evaluate.SCORES[name](row) if row["games"] else None for row in rows]
    return None if None in scores else min(scores)


def stop_reason(history: list[tuple[int, float]], pass_line: float) -> str | None:
    """Why a run stops early, or None (docs/v2/f0_pilots.md section 10.1, step 6).

    `history` is (agent transitions of training, score) of every evaluation so far, oldest
    first. The run stops when the pass line is met at two evaluations in a row. Nothing
    else stops it before its budget: a flat greedy score can come just before a jump.
    """
    if pass_line > 0 and len(history) >= 2 and history[-1][1] >= pass_line and history[-2][1] >= pass_line:
        return "passed"
    return None


def plateau(history: list[tuple[int, float]], budget_transitions: int, pass_line: float, least_gain: float = 0.0) -> bool:
    """A reading for the person who looks at the curve. It never stops a run.

    True when, past the middle of the training budget, the latest quarter of the budget
    improved the score by less than `least_gain`, or by less than 5% of the pass line when that is 0.
    """
    if pass_line <= 0 or not history:
        return False
    now, score = history[-1]
    a_quarter_ago = [earlier for transitions, earlier in history if transitions <= now - budget_transitions / 4]
    return now > budget_transitions / 2 and bool(a_quarter_ago) and score - a_quarter_ago[-1] < (least_gain or 0.05 * pass_line)


def claim_folder(out: Path, iteration: int) -> None:
    """Makes `out` the folder of a run that is at `iteration`.

    A new run refuses a folder that holds an earlier run: its lines would be read as this
    run's. A resumed run cuts the two line files back to the checkpoint's iteration, because
    a run stopped between two checkpoints has written lines the resumed run writes again.
    """
    out.mkdir(parents=True, exist_ok=True)
    if iteration == 0:
        used = [name for name in RUN_FILES if (out / name).exists()]
        if used:
            raise RunFolderInUse(f"{out} already holds a run ({', '.join(used)}). Give a new run an empty folder, or continue that run with --resume.")
        return
    for name in ("metrics.jsonl", "evaluation.jsonl"):
        path = out / name
        if not path.exists():
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        kept = [text for text in lines if json.loads(text)["iteration"] <= iteration]
        if len(kept) != len(lines):
            partial = path.with_suffix(".partial")
            partial.write_text("".join(text + "\n" for text in kept), encoding="utf-8")
            partial.replace(path)


def run(trainer: Trainer, out: Path, log=print) -> list[dict]:
    """Trains up to the configured number of iterations. Returns the metrics of the iterations it ran."""
    cfg = trainer.cfg
    claim_folder(out, trainer.iteration)
    if cfg.init_actor and trainer.iteration == 0:
        trainer.actor.load_state_dict(torch.load(cfg.init_actor, map_location=trainer.device, weights_only=True))
    lines = []
    curve = LearningCurve(trainer) if cfg.eval_every else None
    curve_path = out / "evaluation.jsonl"
    # A resumed run takes up the curve where the checkpoint left it.
    history = []
    may_pause = cfg.pause_on_plateau
    limit_s = cfg.max_minutes * 60 if cfg.max_minutes else math.inf
    evaluation_s = 0.0
    if curve and curve_path.exists():
        earlier = [json.loads(text) for text in curve_path.read_text(encoding="utf-8").splitlines()]
        history = [(line["agent_transitions"], line["score"]) for line in earlier if line["score"] is not None]
        may_pause = may_pause and not any(line["stopped"] == "plateau" for line in earlier)
        evaluation_s = max((line["evaluation_wall_s"] for line in earlier), default=0.0)
    begun = time.perf_counter() - trainer.run_s
    with open(out / "metrics.jsonl", "a", encoding="utf-8") as metrics:
        while trainer.iteration < cfg.iterations:
            line = trainer.iterate()
            metrics.write(json.dumps(line) + "\n")
            metrics.flush()
            lines.append(line)
            log(f"iteration {line['iteration']}: {line['agent_transitions']:,} agent transitions, "
                f"{line['agent_transitions_per_s']:,.0f} per second, explained variance {line['explained_variance']:.3f}, "
                f"entropy {line['entropy']:.3f}, critic's gold at an episode's start and end "
                + " and ".join("-" if value is None else f"{value:.0f}" for value in line["critic_value_gold"].values()))
            trainer.run_s = time.perf_counter() - begun
            # Out of time when another iteration and its evaluation would pass the limit.
            out_of_time = trainer.run_s + 2 * (line["wall_s"]["total"] + evaluation_s) > limit_s
            last = trainer.iteration == cfg.iterations or out_of_time
            stop = None
            if curve and (last or trainer.iteration % cfg.eval_every == 0):
                point = curve.line()
                if point["score"] is not None:
                    history.append((point["agent_transitions"], point["score"]))
                stop = stop_reason(history, cfg.pass_line)
                point["plateau"] = plateau(history, planned_training_transitions(cfg), cfg.pass_line, cfg.plateau_gain)
                if not stop and out_of_time:
                    stop = "time"
                if not stop and may_pause and point["plateau"]:
                    stop = "plateau"
                evaluation_s = max(evaluation_s, point["evaluation_wall_s"])
                trainer.run_s = time.perf_counter() - begun
                point["run_s"] = trainer.run_s
                point["stopped"] = stop
                (out / "actors").mkdir(exist_ok=True)
                torch.save(trainer.actor.state_dict(), out / "actors" / f"{trainer.iteration:06d}.pt")
                with open(curve_path, "a", encoding="utf-8") as curve_file:
                    curve_file.write(json.dumps(point) + "\n")
                log(f"  evaluation: {cfg.pass_score} greedy {point['score']}, sampled "
                    f"{lowest_score(point, cfg.pass_score, 'sampled')}"
                    + (f", stopping early: {stop}" if stop else "") + (", plateau by the greedy score" if point["plateau"] else ""))
            if last or stop or (cfg.checkpoint_every and trainer.iteration % cfg.checkpoint_every == 0):
                trainer.save(out / "checkpoint.pt")
            if stop or last:
                break
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", help="the run's folder")
    parser.add_argument("--resume", metavar="DIR", help="continue the run in DIR from its checkpoint, with its saved configuration")
    parser.add_argument("--iterations", type=int, help="the run's total number of iterations")
    parser.add_argument("--confirm-long-run", action="store_true", help="the owner approved a run above 200,000 agent transitions")
    defaults = Config()
    for f in dataclasses.fields(Config):
        if f.name in ("out", "iterations"):
            continue
        name = "--" + f.name.replace("_", "-")
        if f.type is bool:
            parser.add_argument(name, action=argparse.BooleanOptionalAction, default=None)
        elif f.name in ("controllers", "eval_controllers"):
            parser.add_argument(name, nargs="*", default=None, choices=[kind.name for kind in lanesim.BotKind])
        elif f.name == "pass_score":
            parser.add_argument(name, default=None, choices=list(evaluate.SCORES))
        else:
            parser.add_argument(name, type=type(getattr(defaults, f.name)), default=None)
    args = parser.parse_args(argv)

    if args.resume:
        given = [f.name for f in dataclasses.fields(Config) if f.name not in RESUME_OPTIONS and getattr(args, f.name, None) is not None]
        if given:
            parser.error("--resume continues a run with its saved configuration. It takes --iterations, --ruleset, --device and --start-book, not "
                         + ", ".join("--" + name.replace("_", "-") for name in given))
        out = Path(args.resume)
        trainer = Trainer.resume(out / "checkpoint.pt", ruleset=args.ruleset, device=args.device, start_book=args.start_book)
        cfg = trainer.cfg
        if args.iterations is not None:
            cfg.iterations = args.iterations
    else:
        if not args.out:
            parser.error("--out or --resume is needed")
        out = Path(args.out)
        given = {f.name: getattr(args, f.name, None) for f in dataclasses.fields(Config)}
        cfg = Config(**{name: value for name, value in given.items() if value is not None})
        cfg.controllers, cfg.eval_controllers = tuple(cfg.controllers), tuple(cfg.eval_controllers)
        trainer = None

    try:
        check_budget(cfg, args.confirm_long_run)
    except budget.BudgetNotApproved as refusal:
        print(refusal, file=sys.stderr)
        return 2
    try:
        if trainer is None:
            trainer = Trainer(cfg)
        run(trainer, out)
    except (RunFolderInUse, start_book.WrongSplit) as refusal:
        print(refusal, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
