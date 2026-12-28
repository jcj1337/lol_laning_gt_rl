"""The pilot diagnostics of docs/v2/f0_pilots.md section 7, from the environment's counters.

Every number here is read after the fact from `final_info`. No policy sees one and none is
rewarded. The names are the document's. NumPy only.

A diagnostic is a ratio of two sums over episodes, such as creep score over deaths in
range. Its standard error treats each episode as one draw (the linearized error of a ratio
estimator), because the ticks inside an episode are nearly copies of each other.
"""

import math

import numpy as np

import lanesim

FIELD = {name: index for index, name in enumerate(lanesim.info_fields())}
TICKS_PER_MINUTE = 60 * lanesim.TICKS_PER_SECOND


def columns(final_info: np.ndarray, decision_interval: int) -> dict[str, np.ndarray]:
    """The per-episode quantities the diagnostics are ratios of. `final_info` is (episodes, INFO_SIZE)."""
    info = {name: final_info[:, index].astype(np.float64) for name, index in FIELD.items()}
    ones = np.ones(len(final_info))
    return {
        **info,
        "episodes": ones,
        "minutes": info["ticks"] / TICKS_PER_MINUTE,
        "missed_in_range": info["enemy_minion_deaths_in_range"] - info["creep_score"],
        "empty": (info["gold"] == 0).astype(np.float64),
        # One view per environment step, and the first one of the episode.
        "views": info["ticks"] / decision_interval + 1,
        "orders_issued": info["orders_accepted"] + info["masked_orders"] + info["stale_orders"],
    }


# name: (numerator, denominator), both columns of `columns`.
RATIOS = {
    "gold": ("gold", "episodes"),
    "creep_score": ("creep_score", "episodes"),
    "deaths": ("deaths", "episodes"),
    "kills": ("kills", "episodes"),
    "opportunity_rate": ("enemy_minion_deaths_in_range", "minutes"),
    "opportunity_share": ("enemy_minion_deaths_in_range", "enemy_minion_deaths"),
    "capture": ("creep_score", "enemy_minion_deaths_in_range"),
    "missed_in_range": ("missed_in_range", "episodes"),
    "empty_episodes": ("empty", "episodes"),
    "overflow_minions": ("views_with_dropped_minions", "views"),
    "overflow_projectiles": ("views_with_dropped_projectiles", "views"),
    "orders_issued": ("orders_issued", "episodes"),
    "masked_rate": ("masked_orders", "orders_issued"),
    "stale_rate": ("stale_orders", "orders_issued"),
}


def ratio(top: np.ndarray, bottom: np.ndarray) -> tuple[float | None, float | None]:
    """sum(top) / sum(bottom) and its standard error over episodes, or None where there is none."""
    total = float(bottom.sum())
    if total == 0.0:
        return None, None
    value = float(top.sum()) / total
    n = len(top)
    if n < 2:
        return value, None
    residual = top - value * bottom
    return value, math.sqrt(n / (n - 1) * float((residual * residual).sum())) / total


def diagnose(final_info: np.ndarray, decision_interval: int, with_se: bool = False) -> dict:
    """The diagnostics of one seat over these episodes. `final_info` is (episodes, INFO_SIZE).

    A diagnostic whose denominator is zero is None: no order was issued, or no minion died in range.
    """
    cols = columns(final_info, decision_interval)
    out = {"episodes": len(final_info), "game_time_s": float(cols["ticks"].sum()) / lanesim.TICKS_PER_SECOND}
    for name, (top, bottom) in RATIOS.items():
        value, se = ratio(cols[top], cols[bottom])
        out[name] = value
        if with_se:
            out[name + "_se"] = se
    return out
