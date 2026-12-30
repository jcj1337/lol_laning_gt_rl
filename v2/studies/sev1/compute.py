"""Keeps the owner's compute limit for SEV1: four hours of simulation in all, by the clock on the wall.

    "$LANESIM_PY" studies/sev1/compute.py      # what was spent

Every program of this folder that plays games for the record does it inside `simulation`, which writes down its
wall time also when it fails or is stopped. A run whose limit does not fit into what is left does not start.
Tests and the first looks at whether a scene works are not counted (the assignment of 2026-12-29).
"""

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

LEDGER = Path(__file__).with_name("compute.json")
ALL_MINUTES = 240.0


def runs() -> list[dict]:
    return json.loads(LEDGER.read_text(encoding="utf-8")) if LEDGER.exists() else []


def spent() -> float:
    """Minutes. A run that never closed its entry counts with its whole limit."""
    return sum(run["minutes"] if run["minutes"] is not None else run["limit"] for run in runs())


def _write(rows: list[dict]) -> None:
    LEDGER.write_text("[\n" + ",\n".join(json.dumps(row) for row in rows) + "\n]\n", encoding="utf-8", newline="\n")


class Clock:
    """Says when a run has to stop. The run adds what it did to `notes`."""

    def __init__(self, limit: float) -> None:
        self.began, self.limit, self.notes = time.perf_counter(), limit, {}

    def minutes(self) -> float:
        return (time.perf_counter() - self.began) / 60.0

    def over(self) -> bool:
        return self.minutes() >= self.limit


@contextmanager
def simulation(name: str, limit: float) -> Iterator[Clock]:
    before = runs()
    if spent() + limit > ALL_MINUTES:
        raise RuntimeError(f"{name} asks for {limit:.0f} minutes, and {ALL_MINUTES - spent():.1f} of {ALL_MINUTES:.0f} are left")
    row = {"run": name, "began": time.strftime("%Y-%m-%d %H:%M"), "limit": limit, "minutes": None}
    _write([*before, row])
    clock = Clock(limit)
    try:
        yield clock
    finally:
        _write([*before, row | {"minutes": round(clock.minutes(), 2)} | clock.notes])


if __name__ == "__main__":
    for run in runs():
        print(run)
    print(f"{spent():.1f} of {ALL_MINUTES:.0f} minutes spent")
