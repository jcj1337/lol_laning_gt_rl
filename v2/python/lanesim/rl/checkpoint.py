"""Saving and loading a training run.

A checkpoint carries what it was trained under: the ruleset hash, the mechanics version
and the layout of observations and actions. Loading it under anything else is refused,
because the networks would read the wrong numbers without any error.

It also carries the running games. The file holds tensors, numbers, texts, lists and
dicts only, so `torch.load(weights_only=True)` reads it. The games are bytes, which that
mode does not take, so they are stored as a tensor of bytes.
"""

import os
import subprocess
import zlib
from pathlib import Path

import torch

import lanesim
from lanesim.rl.ppo import Config

# Format 2 added the running games and the collector's hidden states (O-63). Format 3 added
# the digests of the run's training book and stopping book.
FORMAT = 3


class CheckpointMismatch(ValueError):
    """The checkpoint was made under a different ruleset, engine or layout."""


def trained_under(rules: lanesim.Ruleset) -> dict:
    return {
        "ruleset_hash": rules.hash.hex(),
        "mechanics_version": int(lanesim.MECHANICS_VERSION),
        "obs_sections": [list(section) for section in lanesim.obs_sections()],
        "head_sizes": list(lanesim.HEAD_SIZES),
        "mask_size": int(lanesim.MASK_SIZE),
    }


def git_commit() -> str | None:
    """The commit of the working directory's repository, or None outside one."""
    try:
        done = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def save(path: str | Path, state: dict, rules: lanesim.Ruleset) -> None:
    """Writes `state` with the record of what it was trained under. The file appears whole or not at all."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"format": FORMAT, "trained_under": trained_under(rules), "git_commit": git_commit(), **state}
    partial = path.with_suffix(".partial")
    torch.save(record, partial)
    os.replace(partial, path)


def pack_games(snapshot: bytes) -> torch.Tensor:
    """`VecEnv.snapshot()` as a tensor of bytes. A snapshot is mostly zeros, so it is compressed."""
    return torch.frombuffer(bytearray(zlib.compress(snapshot, 1)), dtype=torch.uint8)


def unpack_games(packed: torch.Tensor) -> bytes:
    return zlib.decompress(packed.cpu().numpy().tobytes())


def read(path: str | Path, device: str | torch.device) -> dict:
    record = torch.load(Path(path), map_location=device, weights_only=True)
    if record.get("format") != FORMAT:
        raise CheckpointMismatch(
            f"{path} is a checkpoint of format {record.get('format')}, and this trainer reads format {FORMAT}. "
            "Format 1 did not save the running games, and format 2 did not record the run's start books. Start the run again."
        )
    return record


def saved_config(path: str | Path) -> Config:
    """The configuration of the run a checkpoint was saved from."""
    saved = read(path, "cpu")["config"]
    return Config(**{**saved, "controllers": tuple(saved["controllers"]), "eval_controllers": tuple(saved["eval_controllers"])})


def load(path: str | Path, rules: lanesim.Ruleset, device: str | torch.device = "cpu") -> dict:
    """Reads a checkpoint. Raises CheckpointMismatch when it does not belong to this ruleset, engine or layout."""
    record = read(path, device)
    saved, now = record["trained_under"], trained_under(rules)
    for key, what in (("ruleset_hash", "ruleset hash"), ("mechanics_version", "mechanics version"),
                      ("obs_sections", "observation layout"), ("head_sizes", "action heads"), ("mask_size", "mask size")):
        if saved[key] != now[key]:
            raise CheckpointMismatch(f"the checkpoint was trained under a different {what}: it has {saved[key]}, this engine has {now[key]}")
    return record
