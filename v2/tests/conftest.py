from pathlib import Path

import pytest

import lanesim

RULESET_PATH = Path(__file__).resolve().parents[1] / "data" / "ruleset.toml"


def with_value(ruleset_text: str, key: str, value: int) -> str:
    """The ruleset text with the value of one table, such as "caster.missile_speed", replaced."""
    head, table, rest = ruleset_text.partition(f"[{key}]")
    assert table, key
    line, newline, tail = rest.lstrip("\r\n").partition("\n")
    assert line.startswith("value = "), line
    ending = "\r" if line.endswith("\r") else ""
    return f"{head}{table}\nvalue = {value}{ending}{newline}{tail}"


@pytest.fixture
def ruleset_text() -> str:
    return lanesim.read_ruleset_text(RULESET_PATH)


@pytest.fixture
def rules() -> lanesim.Ruleset:
    return lanesim.load_ruleset(RULESET_PATH)


@pytest.fixture
def game(rules) -> lanesim.Game:
    return lanesim.Game(rules)


@pytest.fixture
def quiet_game(ruleset_text) -> lanesim.Game:
    """A game in which no wave spawns for an hour, so it holds only what a test places."""
    return lanesim.Game(lanesim.Ruleset.parse(with_value(ruleset_text, "waves.first_spawn_ms", 3_600_000)))
