"""The five experiments of SEV1 by name."""

import invade
import priority
import recall
import roam
import skirmish

MODULES = {"priority": priority, "recall": recall, "roam": roam, "skirmish": skirmish, "invade": invade}
SCENARIOS = {name: module.SCENARIO for name, module in MODULES.items()}
CLAIMS = {name: module.CLAIMS for name, module in MODULES.items()}
