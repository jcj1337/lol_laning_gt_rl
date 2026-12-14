from pathlib import Path

import pytest

import lanesim

RULESET_PATH = Path(__file__).resolve().parents[1] / "data" / "ruleset.toml"


@pytest.fixture
def ruleset_text() -> str:
    return lanesim.read_ruleset_text(RULESET_PATH)


@pytest.fixture
def rules() -> lanesim.Ruleset:
    return lanesim.load_ruleset(RULESET_PATH)


@pytest.fixture
def game(rules) -> lanesim.Game:
    return lanesim.Game(rules)
