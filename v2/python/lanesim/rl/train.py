"""Training from the command line.

    python -m lanesim.rl.train --games 64 --rollout 64 --iterations 2 --device cpu --out DIR --seed 0
    python -m lanesim.rl.train --resume DIR --iterations 4

One iteration is one rollout and one update. A line of DIR/metrics.jsonl is written per
iteration, and DIR/checkpoint.pt when the run stops and every `--checkpoint-every`
iterations.

The batch of games cannot be saved, so every checkpoint also starts the games again. A run
and its resumed copy are therefore identical when they checkpoint at the same iterations.

A run of more than 200,000 agent transitions needs `--confirm-long-run`. That flag means
the owner approved the compute budget.
"""

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import lanesim
from lanesim.rl import checkpoint, ppo, selfplay
from lanesim.rl.policy import Actor, Critic
from lanesim.rl.ppo import Config

LONG_RUN_AGENT_TRANSITIONS = 200_000


class BudgetNotApproved(RuntimeError):
    pass


def planned_agent_transitions(cfg: Config) -> int:
    return cfg.iterations * cfg.rollout * selfplay.agent_rows(cfg)


def check_budget(cfg: Config, confirmed: bool) -> None:
    planned = planned_agent_transitions(cfg)
    if planned > LONG_RUN_AGENT_TRANSITIONS and not confirmed:
        raise BudgetNotApproved(
            f"this run is {planned:,} agent transitions, above {LONG_RUN_AGENT_TRANSITIONS:,}. "
            "Pass --confirm-long-run only when the owner has approved the compute budget."
        )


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
        self.start_games()

    def start_games(self) -> None:
        """A fresh batch of games and fresh hidden states. Called at the start and after every checkpoint."""
        cfg = self.cfg
        # A different seed per restart, so the decision phases are not the same after each one.
        # The first episodes are staggered: otherwise every game of the batch is at the same
        # game time, and a rollout holds a few seconds of one stretch of the game.
        seed = cfg.seed * 1_000_003 + self.iteration
        self.env = lanesim.VecEnv(self.rules, cfg.games, decision_interval=cfg.decision_interval, observation_delay=cfg.observation_delay,
                                  episode_ticks=cfg.episode_ticks, seed=seed, random_phases=cfg.random_phases,
                                  stagger_first_episode=True, threads=cfg.threads)
        self.collector = selfplay.Collector(self.env, self.actor, self.critic, cfg, self.device, self.sampling)

    def iterate(self) -> dict:
        """One rollout and one update. Returns the iteration's line of metrics."""
        cfg = self.cfg
        begun = time.perf_counter()
        rollout, episodes, wall = self.collector.collect(cfg.rollout, self.normalizer)
        update_begun = time.perf_counter()
        stats = ppo.update(self.actor, self.critic, self.optimizer, self.normalizer, rollout, cfg, self.shuffling)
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
        return {
            "iteration": self.iteration,
            **self.counters,
            "game_time_s": self.counters["simulation_ticks"] / lanesim.TICKS_PER_SECOND,
            "wall_s": wall,
            "agent_transitions_per_s": transitions / wall["total"],
            "environment_steps_per_s": steps / wall["total"],
            "episode_ends": episodes.ends,
            "episodes": episodes.report(),
            "explained_variance": stats["explained_variance"],
            "entropy": stats["entropy"],
            "entropy_per_head": stats["entropy_per_head"],
            "approx_kl": stats["approx_kl"],
            "clip_fraction": stats["clip_fraction"],
            "policy_loss": stats["policy_loss"],
            "value_loss": stats["value_loss"],
            "gamma": stats["gamma"],
        }

    def save(self, path: str | Path) -> None:
        """Writes the checkpoint and starts the games again, as a run resumed from it would.

        The batch of games cannot be saved yet (docs/v2/decisions.md, O-63), so this is what
        keeps a resumed run identical to an unbroken one. Its price: games never grow older
        than the time between two checkpoints.
        """
        checkpoint.save(path, {
            "config": dataclasses.asdict(self.cfg),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "normalizer": self.normalizer.state(),
            "iteration": self.iteration,
            "counters": dict(self.counters),
            "torch_rng": self.sampling.get_state(),
            "numpy_rng": self.shuffling.bit_generator.state,
        }, self.rules)
        self.start_games()

    @staticmethod
    def resume(path: str | Path, ruleset: str | None = None, device: str | None = None) -> "Trainer":
        """The trainer a checkpoint was saved from. `ruleset` and `device` replace the saved ones when given."""
        cfg = checkpoint.saved_config(path)
        if ruleset is not None:
            cfg.ruleset = ruleset
        if device is not None:
            cfg.device = device
        trainer = Trainer(cfg)
        record = checkpoint.load(path, trainer.rules, trainer.device)
        trainer.actor.load_state_dict(record["actor"])
        trainer.critic.load_state_dict(record["critic"])
        trainer.optimizer.load_state_dict(record["optimizer"])
        trainer.normalizer.load(record["normalizer"])
        trainer.iteration = record["iteration"]
        trainer.counters = dict(record["counters"])
        trainer.sampling.set_state(record["torch_rng"].cpu())
        trainer.shuffling.bit_generator.state = record["numpy_rng"]
        trainer.start_games()
        return trainer


def run(trainer: Trainer, out: Path, log=print) -> list[dict]:
    """Trains up to the configured number of iterations. Returns the metrics of the iterations it ran."""
    cfg = trainer.cfg
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    with open(out / "metrics.jsonl", "a", encoding="utf-8") as metrics:
        while trainer.iteration < cfg.iterations:
            line = trainer.iterate()
            metrics.write(json.dumps(line) + "\n")
            metrics.flush()
            lines.append(line)
            log(f"iteration {line['iteration']}: {line['agent_transitions']:,} agent transitions, "
                f"{line['agent_transitions_per_s']:,.0f} per second, explained variance {line['explained_variance']:.3f}, "
                f"entropy {line['entropy']:.3f}")
            last = trainer.iteration == cfg.iterations
            if last or (cfg.checkpoint_every and trainer.iteration % cfg.checkpoint_every == 0):
                trainer.save(out / "checkpoint.pt")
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
        elif f.name == "controllers":
            parser.add_argument(name, nargs="*", default=None, choices=[kind.name for kind in lanesim.BotKind])
        else:
            parser.add_argument(name, type=type(getattr(defaults, f.name)), default=None)
    args = parser.parse_args(argv)

    if args.resume:
        out = Path(args.resume)
        trainer = Trainer.resume(out / "checkpoint.pt", ruleset=args.ruleset, device=args.device)
        cfg = trainer.cfg
        if args.iterations is not None:
            cfg.iterations = args.iterations
    else:
        if not args.out:
            parser.error("--out or --resume is needed")
        out = Path(args.out)
        given = {f.name: getattr(args, f.name, None) for f in dataclasses.fields(Config)}
        cfg = Config(**{name: value for name, value in given.items() if value is not None})
        cfg.controllers = tuple(cfg.controllers)
        trainer = None

    try:
        check_budget(cfg, args.confirm_long_run)
    except BudgetNotApproved as refusal:
        print(refusal, file=sys.stderr)
        return 2
    if trainer is None:
        trainer = Trainer(cfg)
    run(trainer, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
