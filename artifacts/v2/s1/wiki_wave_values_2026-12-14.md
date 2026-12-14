# Wiki read of the wave values, 2026-12-14

A record of what an agent read on the League of Legends Wiki on 2026-12-14 while stage S1 was built. It is a second read, independent of the one behind `docs/v2/reference_mechanics.md`. The agent fetched each page through a tool that returns the first part of a page verbatim and summarizes the rest. Quotes below are from the verbatim part unless marked. Nobody has checked them by eye, and the owner has not reviewed them.

Pages: `Minion_(League_of_Legends)` (verbatim for the first 39,926 of 224,085 characters, flagged outdated on the wiki), `Siege_minion`, `Melee_minion`, `Caster_minion`, all under `https://wiki.leagueoflegends.com/en-us/`. The minion type pages have a patch history ending at V26.09.

| Topic | Quote | Page |
|---|---|---|
| First wave and interval | "Starting from **00:30**, _waves_ spawn every 30 seconds." | Minion |
| Interval from 14:00 | "At **14:00**, _waves_ spawn every 25 seconds (with sequence of 13:30 / 14:00 / 14:25)." | Minion |
| Interval from 30:00 | "At **30:00**, _waves_ spawn every 20 seconds (with sequence of 29:25 / 29:50 / 30:10)." | Minion |
| Spacing | "Minions within a wave spawn 0.792 seconds apart from each other." | Minion |
| Order | "Each minion wave comprises several types of minions, which spawn in this order:" Super, Melee, Siege, Caster | Minion |
| Counts | "Three melee minions spawn in each minion wave." "Three caster minions spawn in each minion wave." | Melee minion, Caster minion |
| Fewer minions later | "After **14:00**, when a siege minion spawns on these waves, one fewer melee minion spawns." "After **30:00**, one fewer caster minion spawns per wave." | Minion |
| First siege minion | "The first one spawns with the third wave (at 01:30)." | Minion |
| Siege cadence | "Then, for the first 14 minutes, one spawns every three waves." "After the 14 minute mark, one spawns every two waves (with sequence of 12:00 / 13:30 / 14:25 / 15:15)." "After the 25 minute mark, one spawns every wave (with sequence of 24:25 / 25:15 / 25:40)." | Minion |
| Movement speed | "Minions have movement speed 350 / 375 / 400 / 425 / 450 (based on minutes) base movement speed (before caps)." | Minion |
| Radii | Gameplay radius 48, pathing radius 35.7437 (melee and caster). Gameplay radius 65, pathing radius 55.7437 (siege). | type pages, table cells |
| Movement | "While minions have not acquired a target, they will strictly path linearly along a lane until they find a valid enemy unit." "Minions respect unit collision as well as player-generated terrain." | Minion |

## Conflicts the read found

1. The Siege minion page's patch history (V25.S1.1) says "First spawn time increased to 4th wave (02:35) from 3rd wave (02:05)" and shows no later reversal. The Minion page says wave 3 at 01:30. Open question O-26.
2. The summarized part of the Minion page gave movement speeds of 325 / 350 / 375 / 400 / 425 and a change from 325 to 350 in V26.01. The verbatim part gives 350 to 450. Open question O-25.
3. The "every two waves" sequence lists 12:00 and 13:30, which are before 14:00.

## What S1 took from it

The ruleset values for the first wave, the two intervals, the spacing, the counts, the siege cadence and the radii agree with these quotes. The ruleset does not model the fewer melee minions on late siege waves, the 25:00 and 30:00 changes, or the rise in movement speed (O-24, O-25).
