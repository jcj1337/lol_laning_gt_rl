"""docs/evidence.md quotes numbers from artifacts/evidence/figures.json. The committed file must be what the
records produce today, so a changed record or a changed chart shows up here."""

import json
import os

import pytest

pytest.importorskip("matplotlib")

from experiments.evidence import figures as F


def test_the_committed_manifest_matches_the_records():
    with open(os.path.join(F.OUT, "figures.json"), encoding="utf-8") as f:
        committed = json.load(f)
    assert json.loads(json.dumps(F.manifest())) == committed


def test_every_figure_the_document_shows_exists_and_is_in_the_manifest():
    with open(os.path.join("docs", "evidence.md"), encoding="utf-8") as f:
        text = f.read()
    for name in F.FIGURES:
        assert f"../artifacts/evidence/{name}.png" in text
        assert os.path.exists(os.path.join(F.OUT, name + ".png"))
