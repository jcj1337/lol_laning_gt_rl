"""Rewards for the full map, computed from records alone (docs/v2/rewards.md).

Four things are kept apart. The engine's *facts* are in a record. A *score* is one number for each
champion, computed from one record. A *reward* is computed from the scores of two records. What a
learner *optimizes* is a choice of all three, a RewardSpec. So any reward can be computed again from
records that were kept, without playing the game again.

A record is the pair (champions, teams), with the shapes (..., 10, fields) and (..., 2, fields). All
functions accept any number of leading axes, such as time and games.

There are two ways to turn scores into a reward, and the difference matters more than the weights:

  difference   r = score(s') - score(s)
  potential    r = g * score(s') - score(s), and score = 0 after the end of the game

with g the discount from s to s'. A difference pays for a lead at the moment it grows, and keeps what it
paid when the game ends. So it can be better to let a lead grow first and win later, and that changes
what is best. A lead that stays as it is pays nothing. The potential changes nothing about what is best
(section 4 of the document, with the conditions under which this holds).
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from lanesim._core import CHAMPION_FIELDS, TEAM_FIELDS

CHAMPION = {name: i for i, name in enumerate(CHAMPION_FIELDS)}
TEAM = {name: i for i, name in enumerate(TEAM_FIELDS)}

STRUCTURES_PER_TEAM = {"outer": 3, "inner": 3, "inhibitor_tower": 3, "nexus_tower": 2, "inhibitor": 3, "nexus": 1}
_STANDING = {"outer": "outer_standing", "inner": "inner_standing", "inhibitor_tower": "inhibitor_towers_standing",
             "nexus_tower": "nexus_towers_standing", "inhibitor": "inhibitors_standing", "nexus": "nexus_standing"}
_HP = {name: f"{name}_hp" for name in STRUCTURES_PER_TEAM}


@dataclass(frozen=True)
class RewardSpec:
    """One objective. Every weight is reward per unit of the named quantity."""

    name: str
    champion: Mapping[str, float] = field(default_factory=dict)
    """Weights on a champion's own fields, such as {"gold": 0.01}."""
    team: Mapping[str, float] = field(default_factory=dict)
    """Weights on fields of the champion's team. Every member gets the whole amount."""
    structures: Mapping[str, float] = field(default_factory=dict)
    """What losing one whole structure of a class costs each member of its team: two thirds by its HP, one third when it falls."""
    health: float = 0.0
    """Weight on OpenAI Five's concave health term (x + 1 - (1 - x)**4) / 2 of the HP share x."""
    potential: bool = False
    """Whether the score above is used as a potential instead of by its difference."""
    win: float = 0.0
    """Reward of each member of the winning team at the end. The loser gets it through `zero_sum`."""
    team_spirit: float = 0.0
    """0: a champion gets its own reward. 1: the mean of its team."""
    zero_sum: bool = True
    """Whether the mean reward of the enemy team is taken off."""
    decay_per_10_min: float = 1.0
    """Factor on everything but `win` for each ten minutes of game time (OpenAI Five: 0.6)."""


def score(spec: RewardSpec, champions: np.ndarray, teams: np.ndarray) -> np.ndarray:
    """The score of each champion, shape (..., 10). It does not know about the end of the game or the enemy."""
    out = np.zeros(champions.shape[:-1])
    for name, weight in spec.champion.items():
        out += weight * champions[..., CHAMPION[name]]
    if spec.health:
        share = np.clip(champions[..., CHAMPION["hp"]] / champions[..., CHAMPION["max_hp"]], 0.0, 1.0)
        out += spec.health * (share + 1.0 - (1.0 - share) ** 4) / 2.0
    shared = np.zeros(teams.shape[:-1])
    for name, weight in spec.team.items():
        shared += weight * teams[..., TEAM[name]]
    for group, weight in spec.structures.items():
        shared += weight * (teams[..., TEAM[_HP[group]]] * 2.0 + teams[..., TEAM[_STANDING[group]]]) / 3.0
    return out + np.repeat(shared, 5, axis=-1)


def blend(values: np.ndarray, team_spirit: float, zero_sum: bool) -> np.ndarray:
    """Mixes each champion's number with its team's mean, then takes off the enemy team's mean.

    With zero_sum the ten results add up to 0 for every team spirit, and the difference of two
    teammates shrinks by the factor 1 - team_spirit.
    """
    teams = values.reshape(*values.shape[:-1], 2, 5)
    mean = teams.mean(axis=-1, keepdims=True)
    out = (1.0 - team_spirit) * teams + team_spirit * mean
    if zero_sum:
        out = out - mean[..., ::-1, :]
    return out.reshape(values.shape)


def reward(spec: RewardSpec, before: tuple[np.ndarray, np.ndarray], after: tuple[np.ndarray, np.ndarray], discount: float | np.ndarray = 1.0) -> np.ndarray:
    """The reward of each champion for one step from `before` to `after`, shape (..., 10).

    `discount` is the learner's discount for the step, and only a potential uses it. It may have the
    leading axes. The step in which a Nexus falls is found from the record. A cut of an episode is not
    an end: pass the record of the cut as `after` and let the learner bootstrap from its value.
    """
    over = after[1][..., 0, TEAM["over"]] > 0.5
    already_over = before[1][..., 0, TEAM["over"]] > 0.5
    seconds = after[1][..., 0, TEAM["seconds"]]
    old, new = score(spec, *before), score(spec, *after)
    factor = (spec.decay_per_10_min ** (seconds / 600.0))[..., None]
    if spec.potential:
        # Each score is weighted by its own time, so that the factor is a part of the potential.
        factor_before = (spec.decay_per_10_min ** (before[1][..., 0, TEAM["seconds"]] / 600.0))[..., None]
        new = np.where(over[..., None], 0.0, new) * factor * np.asarray(discount)[..., None]
        old = np.where(already_over[..., None], 0.0, old) * factor_before
        change = new - old
    else:
        change = (new - old) * factor
    out = blend(change, spec.team_spirit, spec.zero_sum)
    if spec.win:
        won = np.repeat(after[1][..., TEAM["won"]] - before[1][..., TEAM["won"]], 5, axis=-1)
        out = out + spec.win * blend(won, 0.0, spec.zero_sum)
    return out


def discount_for(seconds: float | np.ndarray, half_life: float) -> np.ndarray:
    """The discount of a step of so many seconds of game time, when value halves every `half_life` seconds."""
    return np.asarray(2.0 ** (-np.asarray(seconds, dtype=float) / half_life))


def horizon_of(half_life: float) -> float:
    """The horizon H = T / (1 - g) of OpenAI Five for a half-life, in the limit of short steps, in the same unit."""
    return half_life / np.log(2.0)


def returns(rewards: np.ndarray, discounts: np.ndarray, last: np.ndarray | float = 0.0) -> np.ndarray:
    """Discounted sums of what follows, along axis 0. `discounts[t]` leads from step t to t + 1, and `last` is the value after the final step."""
    out = np.empty_like(rewards)
    following = np.broadcast_to(np.asarray(last, dtype=float), rewards.shape[1:])
    for t in range(len(rewards) - 1, -1, -1):
        following = rewards[t] + discounts[t] * following
        out[t] = following
    return out


# Gold that one XP is worth: what a level from 9 to 12 adds to HP, mana, attack, armor and speed, at the
# price items ask for the same. The average over all levels is 0.67. It is too low for the first nine
# levels, which also make the Orb stronger and are worth about 1.5 (studies/rift_rewards/prices.py).
# Nearly half of a level's value is priced with items that this game's shop does not sell.
XP_IN_GOLD = 0.42

GOLD = RewardSpec("gold", champion={"gold": 0.01})
GOLD_XP = RewardSpec("gold_xp", champion={"gold": 0.01, "xp": 0.01 * XP_IN_GOLD})
WIN = RewardSpec("win", win=1.0)
