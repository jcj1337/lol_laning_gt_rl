"""Reading and writing ruleset and replay files.

The engine itself never touches a file: it takes text and bytes. Files are read and written
here, always as bytes, so that Windows never rewrites a line ending inside one.
"""

from pathlib import Path

from lanesim._core import Player, Ruleset


def read_ruleset_text(path: str | Path) -> str:
    """The TOML text of a ruleset file, exactly as stored."""
    return Path(path).read_bytes().decode("utf-8")


def load_ruleset(path: str | Path) -> Ruleset:
    """Reads and validates a ruleset file. Raises ValueError with the reason if it is not valid."""
    return Ruleset.parse(read_ruleset_text(path))


def write_replay(path: str | Path, replay: bytes) -> None:
    Path(path).write_bytes(replay)


def read_replay(path: str | Path) -> bytes:
    return Path(path).read_bytes()


def verify_replay(replay: bytes) -> Player:
    """Plays a replay to its end and returns the player.

    `player.status` is "finished" when every recorded digest matched, and "diverged" when
    this engine did not reproduce the recorded game. Raises ValueError for bytes that are not
    a replay this engine can play.
    """
    player = Player(replay)
    player.run_to_end()
    return player
