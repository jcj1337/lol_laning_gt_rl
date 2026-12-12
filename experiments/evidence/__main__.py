"""The charts of docs/evidence.md.

    python -m experiments.evidence figures

Writes artifacts/evidence/<figure>.png and artifacts/evidence/figures.json. The JSON lists, per figure, the
SHA-256 of every record it reads and the numbers that docs/evidence.md quotes from it.
"""

from __future__ import annotations

import sys

from . import figures


def main(argv) -> None:
    if argv != ["figures"]:
        print(__doc__)
        return
    for name, path in figures.write().items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
