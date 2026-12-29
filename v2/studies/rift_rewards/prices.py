"""What 100 XP are worth in gold: the price of what a level gives (docs/v2/rewards.md section 3.2).

A level adds HP, mana, attack, armor and speed, and at levels 4, 5, 7 and 9 a stronger Orb. Each is priced
at what the cheapest item asks for the same. The prices of the stats that this game's shop does not
sell are those of the reference game's basic items.

    "$LANESIM_PY" studies/rift_rewards/prices.py          # from v2/
"""

import tomllib
from pathlib import Path

RULES = tomllib.loads((Path(__file__).resolve().parents[2] / "data" / "ruleset.toml").read_text(encoding="utf-8"))
LEVELS = 18


def value(group: str, name: str) -> float:
    return float(RULES[group][name]["value"])


def item(name: str, field: str) -> float:
    return float(RULES["item"][name][field]) / 100.0


# Gold for one point. The first three are this game's items, the last four the reference game's Long Sword,
# Cloth Armor, Null-Magic Mantle and Dagger, `assumed` from general knowledge of the reference.
ABILITY_POWER = item("amplifying_tome", "cost") / item("amplifying_tome", "ability_power")
HP = item("ruby_crystal", "cost") / item("ruby_crystal", "hp")
MANA = item("sapphire_crystal", "cost") / item("sapphire_crystal", "mana")
ATTACK, ARMOR, MAGIC_RESIST, ATTACK_SPEED_PERCENT = 35.0, 20.0, 20.0, 25.0


def level_gold(level: int) -> tuple[float, float]:
    """The price of what the step from `level` to the next gives: the stats, and the Orb."""
    growth = (value("champion", "growth_base_share") + value("champion", "growth_step_share") * level) / 10_000
    stats = (value("champion", "hp_per_level") / 100 * HP + value("champion", "mana_per_level") / 100 * MANA + value("champion", "ad_per_level") / 100 * ATTACK
             + value("champion", "armor_per_level") / 1000 * ARMOR + value("champion", "magic_resist_per_level") / 1000 * MAGIC_RESIST
             + value("champion", "attack_speed_per_level") / 100 * ATTACK_SPEED_PERCENT)
    orb = 0.0
    for rank in range(2, 6):
        if value("orb", f"rank_{rank}_level") == level + 1:
            more = (value("orb", f"rank_{rank}_damage") - value("orb", f"rank_{rank - 1}_damage")) / 100
            orb = more / (value("orb", "ability_power_share") / 10_000) * ABILITY_POWER
    return growth * stats, orb


def level_xp(level: int) -> float:
    return (value("champion", "xp_first_level") + value("champion", "xp_level_step") * (level - 1)) / 100


def gold_per_xp(first: int, last: int) -> tuple[float, float]:
    """Gold for one XP between two levels: the stats alone, and with the Orb."""
    xp = sum(level_xp(n) for n in range(first, last))
    stats = sum(level_gold(n)[0] for n in range(first, last))
    return stats / xp, (stats + sum(level_gold(n)[1] for n in range(first, last))) / xp


def main() -> None:
    print(f"One point costs: ability power {ABILITY_POWER:.1f}, HP {HP:.2f}, mana {MANA:.2f} gold.")
    print("levels      XP   stats   Orb   gold per XP (stats alone)")
    for first, last in ((1, 4), (4, 7), (7, 9), (9, 12), (12, 15), (15, 18), (1, 9), (9, 18), (1, 18)):
        steps = range(first, last)
        alone, whole = gold_per_xp(first, last)
        print(f"{first:2d} to {last:2d} {sum(map(level_xp, steps)):7.0f} {sum(level_gold(n)[0] for n in steps):7.0f} {sum(level_gold(n)[1] for n in steps):6.0f}   {whole:.2f} ({alone:.2f})")


if __name__ == "__main__":
    main()
