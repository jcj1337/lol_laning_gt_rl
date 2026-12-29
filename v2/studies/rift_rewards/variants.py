"""The reward definitions that the studies compare (docs/v2/rewards.md section 5).

The library has only the parts and the plain ones (lanesim/rift/rewards.py). What is here is a
candidate or a specimen, and a specimen may be a bad idea on purpose.
"""

from dataclasses import replace

from lanesim.rift.rewards import GOLD, GOLD_XP, WIN, XP_IN_GOLD, RewardSpec

# OpenAI Five's weights (arXiv 1912.06680, appendix G) on the nearest thing this map has. They were set for
# Dota 2, where gold and XP have another scale and pace, so they are a reference and not a calibration.
# Left out: mana, denies, the lane assignment penalty, shrines, the courier. Aegis is put on the Baron.
OPENAI_FIVE = RewardSpec(
    "openai_five",
    champion={"gold": 0.006, "xp": 0.002, "kills": -0.6, "creep_score": -0.16, "deaths": -1.0},
    team={"barons": 5.0},
    structures={"outer": 2.25, "inner": 3.0, "inhibitor_tower": 4.5, "nexus_tower": 2.25, "inhibitor": 6.0, "nexus": 5.0},
    health=2.0, win=5.0, team_spirit=0.3, decay_per_10_min=0.6,
)

# Every hit pays. A specimen of a dense signal that can be farmed.
COMBAT = RewardSpec("combat", champion={"gold": 0.01, "xp": 0.01 * XP_IN_GOLD, "damage_champions": 0.002, "damage_monsters": 0.0005, "damage_structures": 0.002, "damage_taken": -0.001})

# Gold and XP, and what stands of the base. The structures weigh as much against gold as they do in
# OPENAI_FIVE. The gold that a fallen tower paid is already in the gold, so this is for what it opens.
TERRITORY = RewardSpec("territory", champion=GOLD_XP.champion, structures={name: round(weight / 0.6, 2) for name, weight in OPENAI_FIVE.structures.items()})

# The end of the game, with a guide on the way there: by its difference, and as a potential.
WIN_GOLD_XP = replace(GOLD_XP, name="win_gold_xp", win=10.0)
WIN_POTENTIAL = replace(GOLD_XP, name="win_potential", win=10.0, potential=True)

VARIANTS = {spec.name: spec for spec in (GOLD, GOLD_XP, TERRITORY, OPENAI_FIVE, COMBAT, WIN, WIN_GOLD_XP, WIN_POTENTIAL)}
