"""The verdict on each scenario of the lane book, written after the engine ran it.

The numbers are those of the engine after the correction that followed the S3 audit
(champions move before minions, decision D-89). docs/v2/lane_results.md gives the
numbers of the runs before it.
"""

VERDICT: dict[str, str] = {
    "farm-lasthit": ("Met for the share: 27 of the 50 enemy minions that died were credited, 54%. Missed for the pace: the drift was not slow. "
                     "Team 0's wave stood in the range of team 1's tower at 2:16."),
    "farm-push": ("Met. Team 0's wave reached team 1's tower at 1:31, and the champion was credited with 16 of 50, 32%. Not predicted: the "
                  "controller died once. Enemy minions killed it. It has no rule about its own HP."),
    "farm-mirror": ("The mirror is exact, which it could not fail to be: 34 minions and 614 gold on both sides, and the fight at x = 0 to the "
                    "end. The clause that could fail is missed: 34 is 7 more than the 27 of the empty-lane run. With both champions "
                    "last-hitting, the fight stays at the lane, where both can reach every minion."),
    "lasthit-vs-push": ("The wave part is met: team 1's wave stood in team 0's tower range at 1:20. The share part is met: 20 of 51, 39%, "
                        "against 54% in the empty lane. The third clause is missed: the audit found the tower shooting team 1's champion with no "
                        "team 1 minion in its reach. Team 1's champion died once, to minions, and still ended with more gold, 461 against 328."),
    "under-tower": "Met: 6 of 12, all six of them melee minions.",
    "hold-1-lasthit": ("H-2 is missed. The fight entered the tower's reach at 0:14, against 0:46 with no champion. Team 0's three melee minions "
                       "died within the same second. The enemy melee minions then had no minion inside their 500 search range, took the champion "
                       "as their only target, and followed it as the controller walked back behind its casters."),
    "hold-1-empty": "The S2 comparison: the fight entered the tower's reach at 0:46.",
    "hold-3-lasthit": "H-2 is missed here too: 0:11, against 0:10 with no champion. With three extra casters the fight moves in at once either way.",
    "hold-3-empty": "The S2 comparison: the fight entered the tower's reach at 0:10.",
    "trade-into-wave": ("Met for champion 0: it lost 102 HP. Missed for champion 1, which lost 219 HP, not 130. The team 1 minions that turned on "
                        "champion 0 stopped fighting team 0's wave, and all six died within 30 s for two of team 0's. The four team 0 minions "
                        "left then had only champion 1 in range and attacked it."),
    "trade-alone": "Met: champion 1 lost 129.5 HP, three attacks of 43.2 less a little regeneration, and champion 0 lost none. It restates arithmetic that a test checks.",
    "tower-dive": ("Met, after a correction to the setup. In the first version champion 1 stood in front of its tower, and champion 0 could attack "
                   "it from outside the tower's range for 20 s without being shot. With champion 1 behind the tower: the first attack landed on "
                   "tick 89, the tower turned on tick 90, and champion 0 died to the third shot after landing three attacks."),
    "recall-return": "Met to the tick: at the fountain 8.03 s after the order and back at x = -1000 at 0:36.67. It restates arithmetic that a test checks.",
}
