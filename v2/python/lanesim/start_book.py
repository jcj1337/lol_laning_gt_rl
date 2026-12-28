"""Start books on disk: the game states that episodes begin from. NumPy-free and PyTorch-free.

A book file is three parts, in this order:

1. the line ``LANESIM-START-BOOK 1``;
2. one line of JSON, the header: the book's name, its split, the ruleset hash and the
   mechanics version its states were made under, the size of one state, a free ``about``
   record from the script that built it, and ``starts``, a table with one row per start;
3. every start's `Game.snapshot()` bytes in the table's order, compressed together with zlib.

A row of the table says what the builder varied for that start. The environment never
reads the table: `VecEnv(..., starts=book.snapshots)` gets the states, and an episode's
`start_index` in `info` is the row's number.
"""

import hashlib
import json
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import lanesim

MAGIC = b"LANESIM-START-BOOK 1\n"
# A book is used for exactly one thing, so that no start is trained on and also evaluated.
SPLITS = ("training", "held_out_stopping", "held_out_final")


class BookMismatch(ValueError):
    """The file is not a start book, or it was built under another ruleset or engine."""


class WrongSplit(ValueError):
    """The book was built for another use than the one it is given to."""


@dataclass
class StartBook:
    name: str
    split: str
    table: list[dict]
    snapshots: list[bytes]
    about: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.snapshots)

    def digest(self) -> str:
        """Names the states and their order. Two books with the same digest give the same episodes."""
        return hashlib.blake2b(b"".join(self.snapshots), digest_size=16).hexdigest()


def write(path: str | Path, book: StartBook, rules: lanesim.Ruleset) -> None:
    if book.split not in SPLITS:
        raise ValueError(f"a book's split is one of {SPLITS}, not {book.split!r}")
    if len(book.table) != len(book.snapshots) or not book.snapshots:
        raise ValueError("a book needs at least one start and one table row for each")
    if any(len(snapshot) != lanesim.STATE_SIZE for snapshot in book.snapshots):
        raise ValueError("a start is not a Game.snapshot() of this engine")
    header = {
        "name": book.name,
        "split": book.split,
        "ruleset_hash": rules.hash.hex(),
        "mechanics_version": int(lanesim.MECHANICS_VERSION),
        "state_size": int(lanesim.STATE_SIZE),
        "digest": book.digest(),
        "about": book.about,
        "starts": book.table,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(MAGIC + json.dumps(header).encode("utf-8") + b"\n" + zlib.compress(b"".join(book.snapshots), 6))


def header(path: str | Path) -> dict:
    """A book's header alone: its name, split, digest and table, without its states."""
    with open(path, "rb") as file:
        if file.read(len(MAGIC)) != MAGIC:
            raise BookMismatch(f"{path} is not a start book of format 1")
        return json.loads(file.readline())


def read(path: str | Path, rules: lanesim.Ruleset) -> StartBook:
    """Reads a book. Raises BookMismatch when it cannot be played under `rules` by this engine."""
    data = Path(path).read_bytes()
    if not data.startswith(MAGIC):
        raise BookMismatch(f"{path} is not a start book of format 1")
    line, _, packed = data[len(MAGIC):].partition(b"\n")
    header = json.loads(line)
    now = {"ruleset_hash": rules.hash.hex(), "mechanics_version": int(lanesim.MECHANICS_VERSION), "state_size": int(lanesim.STATE_SIZE)}
    for key, value in now.items():
        if header[key] != value:
            raise BookMismatch(f"{path} was built under another {key.replace('_', ' ')}: it has {header[key]}, this engine has {value}")
    states = zlib.decompress(packed)
    size = lanesim.STATE_SIZE
    if len(states) != size * len(header["starts"]):
        raise BookMismatch(f"{path} does not hold one state for each row of its table")
    book = StartBook(header["name"], header["split"], header["starts"], [states[i:i + size] for i in range(0, len(states), size)], header["about"])
    if book.digest() != header["digest"]:
        raise BookMismatch(f"{path} is damaged: its states do not match its digest")
    return book


def require_split(book: StartBook, split: str, use: str, others: dict[str, str] | None = None) -> None:
    """Raises WrongSplit unless `book` may be used for `use`: its split must be `split`, and its
    states must not be those of another book of the run. `others` maps what each of those
    books is used for to its digest, so a copy under another name or split is caught too."""
    if book.split != split:
        raise WrongSplit(f"the book {book.name!r} has the split {book.split!r}, and {use} takes a {split!r} book")
    for other_use, digest in (others or {}).items():
        if digest and digest == book.digest():
            raise WrongSplit(f"the book {book.name!r} holds the same starts as the run's {other_use} book, so it cannot be used for {use}")
