"""The texts the viewer shows beside each scenario.

PREDICTION was written from docs/v2/wave_model.md before the engine ran the book.
VERDICT was written afterwards, from docs/v2/wave_results.md.
"""
PREDICTION = {
    "neutral": "P-1, P-2. The fight's midpoint is x = 0 at every tick for 20 minutes. Fights outlast the wave interval, so a few minions carry over. The peak is 10 to 16 living minions per team.",
    "nudge": "P-5. The 100 HP deficit grows. Team 1 reaches team 0's tower before 4:00 (coarse model 2:17).",
    "fight-6v6": "P-3. Both sides die on the same tick, 42 to 62 s after the start.",
    "fight-7v6": "P-4. Team 0 wins with 3 to 5 survivors holding 700 to 1,300 HP, in 22 to 35 s.",
    "fight-9v6": "P-4. Team 0 wins with 5 to 7 survivors holding 1,400 to 2,100 HP, sooner than with one extra caster.",
    "plus-1-caster": "P-6, P-8. The advantage grows every wave and never turns back. Team 0 reaches the tower between 1:50 and 3:10 (coarse model 2:10).",
    "plus-3-casters": "P-7. Reaches the tower sooner than one extra caster (coarse model 2:01).",
    "plus-wave": "P-7. Reaches the tower soonest of the three (coarse model 1:40).",
    "thin-casters": "P-7. Within 30 s of the three-extra-casters scenario.",
    "crash-1-wave": "P-9 to P-11. The wave enters the tower's reach near 0:56 and is dead by 1:12 to 1:30. The next fights stand just outside team 1's tower, then the lane bounces: team 1 reaches team 0's tower between 2:10 and 3:40. It keeps going from tower to tower.",
    "crash-3-waves": "P-12. The stack reaches the tower near 1:08 and takes at least 30% of its HP. The coarse model has the tower fall (low confidence).",
    "siege-surplus": "P-13. Worth more than one caster: team 0 reaches the tower sooner after contact than in the one-extra-caster scenario (coarse model 21 s against 48 s).",
    "siege-crash": "P-14. The siege wave lasts 8 to 12 s longer under the tower than a plain wave.",
    "hold-0": "P-15. Nothing holds here. Team 0, reinforced first, pushes out and reaches team 1's tower (coarse model 1:06).",
    "hold-2": "P-15. Team 1 enters the tower's reach within 15 s, loses the wave there, and the lane bounces.",
    "hold-3": "P-15. As with two extra casters: into the tower within 15 s, then a bounce.",
    "hold-4": "P-15. The stack grows faster than the tower kills it. The coarse model has team 0's tower fall (low confidence).",
    "hold-6": "P-15. As with four, sooner.",
    "late-waves": "P-16. Even fights form at x = 700 and stay within 100 units of it for all ten waves.",
    "after-14": "P-17. The lane stays at x = 0. The peak number of living minions is higher after 14:00 than before.",
}
VERDICT: dict[str, str] = {
    "neutral": "Met. An exact mirror for 20 minutes, peak 13 per team. At 18:48 the two waves pass through each other once.",
    "nudge": "Team 1 reaches the tower at 2:42, as predicted, but this run is one draw. The audit ran 60 variants: 1 HP dies out, and below one whole minion the direction is close to arbitrary.",
    "fight-6v6": "Met: a double kill at 46.9 s.",
    "fight-7v6": "Met: 4 survivors with 750 HP at 28 s. They then walk into the tower and die.",
    "fight-9v6": "Met: 7 survivors with 1,723 HP at 20 s.",
    "plus-1-caster": "Missed by its own test: the fight drifted back to the midpoint once. It reached the tower at 2:17, inside the predicted window. The lane then swings from tower to tower.",
    "plus-3-casters": "Met: 2:11.",
    "plus-wave": "Met: 1:45.",
    "thin-casters": "Met narrowly: 1:42, 29 s before the three-extra-casters scenario.",
    "crash-1-wave": "The crash was as predicted. The bounce was not: the wave died about a second before team 1's next wave arrived, and the game returned to an exact mirror.",
    "crash-3-waves": "Missed: the stack took 17% of the tower's HP, not 30%. The lane bounces afterwards.",
    "siege-surplus": "Met: 25 s after contact against 55 s.",
    "siege-crash": "Met: about 28 s under the tower against 19 s. This crash does bounce.",
    "hold-0": "Team 0 pushes out. The fight left its starting band after 33 s.",
    "hold-2": "Met: into the tower's reach at 11 s, then a bounce.",
    "hold-3": "Met: into the tower's reach at 10 s, then a bounce.",
    "hold-4": "Into the tower's reach at 9 s as predicted. The tower does not fall.",
    "hold-6": "Into the tower's reach at 8 s as predicted. The tower does not fall.",
    "late-waves": "Every fight at x = 700. The scenario is an exact mirror about that point, so this could not have failed.",
    "after-14": "Missed: the peak is 11 after 14:00 against 13 before. Damage grows faster than HP.",
}
