# The full map

Status: built on 2026-12-29, accepted by the owner on the same day and merged into `main` as the milestone `full-map` with mechanics version 2. Mechanics version 3 since the corrections made for MC1 and MC2 (D-159 to D-161). It runs, it is tested, and scripts play whole games on it. Learners have been trained on small parts of it ([mc1_mc2.md](mc1_mc2.md)). **One thing was compared with real games, the first jungle clear, and one number was fitted to it.** The lane game of S1 to F1.5 is unchanged: its ruleset hash and its pinned digests are the same as before.

## 1. What it is for

The project's aim is an advisor that takes a moment of a game and says what another decision would have been worth. Macro decisions are about where to be: a wave, a camp, a dragon, another lane, home. A single lane has almost none of them. So the map comes first, and learning then grows inside it, one decision at a time ([macro_curriculum.md](macro_curriculum.md)).

One rule runs through all of it. **We build what makes a strategy valuable, and never the strategy.** The engine knows that a dragon has 5,106 HP and gives a buff. It does not know that one should push a wave first. No order, no reward and no observation names such an idea.

## 2. The map

The positions come from the reference game's map file, through `v2/tools/build_rift_map.py`: 30 structures, 16 camps, the minion paths of three lanes, walls, river and brush. The ground is a grid of 297 by 297 cells of 50 units.

| | Units | Seconds for a champion without boots |
|---|---:|---:|
| Fountain to the middle of the top, mid and bottom lane | 13,403, 9,856, 11,840 | 32, 23, 29 |
| Middle of mid to the middle of either side lane | 7,724 | 23 |
| Middle of mid to the dragon or to the pit | 4,427 | 13 |
| Middle of the bottom lane to the dragon | 4,859 | 15 |
| Middle of the top lane to the dragon | 11,800 | 36 |
| Own blue camp to own red camp | 7,167 | 22 |

Measured by walking in the engine (`v2/studies/rift_map/measure.py`). A walk from the fountain has the homeguard bonus at its start.

**Both teams have the same map.** The reference map is not exactly symmetric. We average each structure, camp and path with the half turn of its counterpart, and we take the terrain of one half for both. A half turn swaps the top and the bottom lane. So team 0's top lane and team 1's bottom lane are images of each other, and a mirrored game stays the mirrored game to the last byte (tested over 300 s with ten champions). The two pits are the exception, because the dragon and the Baron differ.

**Finding a way.** At load time the engine lists the corners of all walls and the shortest way between every pair. In a game, a unit looks for the few corners it can see and picks the best sum. A champion keeps its corner until it reaches it. A test walks 300 random ways. The longest detour is 0.04% above the promised length, and nobody gets stuck (`test_rift_map.cpp`).

## 3. The rules

Everything is in `v2/data/rift/rules.toml`, one table for each group of values, with its provenance and source. The sources are listed in [rift_reference.md](rift_reference.md). What both games share, such as minions, the champion, the Orb and the first eight items, stays in the lane's `ruleset.toml`.

| Part | What is there |
|---|---|
| Lanes | Three independent waves on the reference paths. Alone and beside others, a lane plays the same game byte for byte (tested for 480 s). |
| Structures | Outer, inner and inhibitor towers with five plates each, two Nexus towers, inhibitors that come back after 5 minutes, and the Nexus. Each opens the next. A tower with no enemy minion near takes far less damage. |
| Super minions | Walk while an enemy inhibitor is down, two in each wave while all three are |
| Champions | Ten, each with orders of its own, any of them absent if a study wants. One kit, with small differences by role (section 4). |
| Shared rewards | Minion experience is split among champions in range, minion gold goes to the last hit. Kills pay the killer, helpers and experience in range. |
| Jungle | Six camps on each side with levels, a leash, healing, buffs and respawns, two scuttlers that leave sight of the river behind, Smite with charges, and the jungler's pet |
| Objectives | The dragon with four elements, soul and Elder, then in the other pit three grubs, the Herald who can be summoned, and the Baron with his buff for champions and minions |
| Sight | Each team sees what its units, structures and wards see, past walls and brush. An attack from the dark on an enemy unit reveals the attacker for 2 s. |
| Economy | The lane's gold, 36 items and ten builds, tower and plate gold, first blood, first tower, and income for the support |
| The end | A Nexus falls. Nothing else ends a game. |

Every part can be switched off by an override such as `game.jungle = 0`. Cheap experiments stay cheap that way, and a study can ask what one part does.

**How strong the monsters are here** (`studies/rift_map/measure.py`). The dragon at 6:00 has 5,106 HP. A lone jungler of level 6 kills it in 27 s and keeps 58% of its HP, two champions need 20 s, four need 14 s. Three champions take the grubs at 9:00 in 9 s and the Herald at 16:00 in 26 s. Five take the Baron at 21:00 in 20 s. We did not compare these times with the reference. So an objective costs mostly the way to it and the risk on the way, and little time in the pit.

## 4. Roles

The ten champions share the lane's champion. A role changes a few shares: a little more HP on the top side, more attack and less Orb for the carry, more damage to monsters, Smite and the pet for the jungler, less damage and an income for the support. These numbers are `assumed`. They exist so that the five are not interchangeable, and they stand in for a draft that we do not model.

The jungler's damage to monsters is the one number that was fitted (D-159). Under version 3 it is the value that comes closest to the times at which six champions finish each of their six camps on a public match tracker. Our fastest full clear is 2:54. Trackers give 2:51 to 2:53 for fast champions and 2:57 for all junglers of Master and above ([rift_reference.md](rift_reference.md) §10). **The full clear is part of what was fitted, so it confirms nothing.**

## 5. What is simpler than the reference

| Left out or replaced | Why it may matter |
|---|---|
| One kit for ten champions, no ultimates, no crowd control | Fights are decided by numbers, HP and items. Engagement and peeling do not exist. |
| An item is its attributes. Burns, shields, actives and other effects are left out | A finished item is worth a little less than in the reference. Which item to buy is no decision here, and a script takes it (D-160). |
| Nobody destroys wards. No sweepers, no control wards | Wards are worth more than they should be |
| Dragons have no special attacks, monsters no abilities, no Chemtech dragon | Objectives punish less |
| Krugs and Baron's mites do not split or appear | Camp gold is paid at once instead |
| The scuttler stands still | It is easier to find |
| Patience of monsters is a leash distance | Pulling a camp away works differently |
| Homeguard ends at a distance from the fountain | Returns after 14:00 are a little different |
| No catch-up rules for side lanes, no Nexus tower return, no tower healing | Comebacks may be harder |
| The first ward is there from the start, the Herald can be called within 1,200 units of a lane | `assumed`, no source found |
| No junglers' penalty on lane minion gold | A jungler who farms lanes is paid too well |
| An inhibitor pays its 50 gold to those near it, and not to the one who hit it last | Small |
| A broken plate gives the tower no armor for a while | Towers fall a little faster to a group |
| Super minions walk until the inhibitor is back. In the reference they stop two waves before | A lost inhibitor costs a little more |
| Minions with the Baron's buff take half the damage from champions at any time. In the reference the share grows to 70% | The buff is weaker late |
| Epic monsters do not hit pets and minions harder, and soul bonuses that grow with attributes are left out | Small |
| Smite's and the wards' charges have no pause between two uses | Two at once are possible |
| First blood is shared by all kills of the first tick with a kill | Almost never happens |

What the first ability and the shop change in the lane is in [f1_orb.md](f1_orb.md) and [f1_5_economy.md](f1_5_economy.md). The limits named there hold here too.

## 6. How the code is arranged

The lane's engine is not copied. The phases of the tick, such as targeting, movement, projectiles, damage and deaths, are function templates over a state and its rules. The lane instantiates them with `State`, the full map with `RiftState`. What differs between the two worlds is a handful of small functions with the same names in `core/lane_world.hpp` and `rift/rift_world.hpp`, and the compiler picks by argument. The walkthrough explains this step by step ([walkthroughs/e5_full_map.md](walkthroughs/e5_full_map.md)).

| File in `v2/engine/rift` | What it holds |
|---|---|
| `rift_types`, `rift_state` | Names, numbers and the state: 26 kB, plain bytes, no pointers |
| `rift_values`, `rift_rules` | The rules and their file |
| `rift_map` | Walls, brush, corners and shortest ways |
| `rift_world` | What the shared phases ask of this map |
| `rift_vision`, `rift_monsters`, `rift_tick` | Sight, monsters, and the phases only this map has |
| `rift_game`, `rift_replay`, `rift_view` | A game, its replay, and flat records for a viewer |

The scripts are in `v2/engine/bots/rift_bots.cpp` and the learning interface in `v2/engine/env/rift_*.cpp`, both outside the core as before.

## 7. The scripted players

**Four styles** (`bots::Style`, D-162). The first is the script of version 2 with the new shop. *Reactive* answers what happens near it, *aggressive* looks for weak enemies and foreign camps, and *quiet* farms. Studies use them as teammates and opponents. What follows describes the first style.

They are **fixtures**: something that plays all ten positions so that the map can be watched, measured and compared. Every idea in them was written by hand. Whatever they do, such as pushing before a dragon or grouping late, is no finding.

The work is split in two. `plan` gives each of the five a **job**: rest, farm a lane, push a lane, clear a camp, guard a place, hunt a champion. `act` carries a job out: whom to hit, where to stand, when to run. A study replaces the jobs of some champions and leaves the rest alone. Two alternatives then differ in what a champion is asked to do, not in how well it does it.

A script reads the state but uses only what its team can know. A test plays the same position with everything hidden changed and expects the same orders. It decides about four times a second and has no memory.

In 384 games of at most an hour under version 3, 366 ended, between 26 and 60 minutes, and 18 did not. The median length is 43 minutes if the unfinished ones count as an hour. Blue won 172 and red 194, which is within chance. In the first 20 minutes the top took 4.6 minions a minute, the middle 4.4 and the carry 3.1. **Both numbers are far from good play:** the games are long and the farming is poor. Under version 2, 20 of 96 games had not ended after an hour. The new items are the likely reason for the difference (`styles.py` plays both lists of items: 2 against 6 unfinished of 32).

## 8. The learning interface

The rules of [learning_interface.md](learning_interface.md) §1 hold: no order that executes a tactic, no derived tactical feature.

**Ten seats.** Each is played in one of three ways, chosen for each game and seat.

| Control | The agent decides | For |
|---|---|---|
| Orders | A move, an attack, the Orb, a ward, Smite, every 8 ticks: four numbers | Learning everything but the shop |
| Job | One of 29 jobs. The scripted hand carries it out. | Learning **where to be** without first learning to last-hit |
| Script | Nothing | Teammates and opponents that cost no network |

The job control is the piece that makes macro learning affordable. It is also a crutch: a policy over jobs can only be as good as the hand that carries them out, and the hand is not good.

**The shop is a script for every seat** (D-160). A champion buys the next item of its build whenever it is at home and can pay for a part of it. What a learner decides is when to go home.

**The observation** has 917 numbers in 15 sections: the clock, the champion itself, its items, what the next one costs, all ten champions, 30 structures, 16 camps, the pit, both teams, minions along each lane, the nearest units, marked ground and wards. Both teams see themselves at the bottom left.

**Nothing hidden may leak.** A test changes everything a team cannot see, such as positions, HP and cooldowns of unseen enemies, and requires that not one number of the observation or of the mask changes, over nine minutes. The order of the enemy rows is fixed by role, and the rows of near units are sorted by distance of what is seen.

**What the interface does not do yet:** no observation delay (the lane has one), no projectiles in the observation, the enemy's Orb marks only while the caster is visible, no snapshot of a whole batch.

**The record.** Beside the observation, each step gives two arrays of facts about both teams without fog: 34 numbers for each champion and 27 for each team. They are for rewards, metrics and studies, and a policy never sees them. [rewards.md](rewards.md) starts from there.

## 9. What was checked

| Check | Result |
|---|---|
| The lane's golden digests and ruleset hash | Unchanged |
| A game twice, from a snapshot, from its replay, with random legal orders | The same bytes |
| The same scripted game with Clang on Windows and in WebAssembly | The same pinned digests |
| The mirrored game with ten champions, 300 s | The same bytes |
| A lane alone and beside the others, 480 s | The same bytes |
| Hidden facts changed | No observation, mask or script order changes |
| Gold by source against gold earned, over scripted games | Adds up exactly |
| Lanes without champions, 60 minutes | A standstill with at most 17 minions of a team in a lane, no structure lost |
| Bases opened by hand, no champions | Super minions win after 14 minutes, at most 67 minions of a team at once, nothing overflows |
| Twelve scenes for the faults that the independent review found | Each failed before its correction (`test_rift_edges.cpp`) |
| Super minions in the mirrored game, 90 s | The same bytes |

**Faults found on the way,** and worth knowing because each was invisible to ordinary tests:

1. *Monsters got stuck behind walls* on their way home. Watching scripted games showed it. They now go around, as champions do.
2. *A camp gave up on a champion who hit it from the edge of its range.* Enumerating all 720 orders of the first clear showed it: 607 of them did not finish, and the usual one was among those (noted in [the log of the night](logs/full_map_run.tsv)). Reach was measured between centres and attack range from edge to edge. After the fix 611 finish.
3. *Clearing a camp revealed the jungler through the fog.* The viewer showed it.
4. *The browser computed other digests.* One table counted in 8 bytes natively and in 4 in WebAssembly. The game was the same, its fingerprint was not.
5. *Five rules did not say what their source says.* Super minions broke a base five times too fast, for example. No test can find this, because the test is written by the one who misread. An independent reviewer compared rule by rule with [rift_reference.md](rift_reference.md) (D-157).
6. *A jungler was healed out of its death* by the monster it killed in the same tick. The reviewer found this and seven more faults by reading. All needed two events in one tick or a sight that no script uses.

**Corrected with version 3** (D-161), after another reviewer had read the corrections above: kills that two teammates share in one instant went to a fixed seat, the mountain soul's shield was ready at once, a jungler that fell with a new buff passed it on, and a team that saw an empty pit believed the dragon gone. Each has its scene in `test_rift_edges.cpp`.

## 10. How to watch it

```bash
source v2/env.sh                                                    # from the repository root
cd v2 && cmake --preset clang-release && cmake --build --preset clang-release
"$LANESIM_PY" studies/rift_map/make_replays.py                      # six recorded scenes and one whole game
cd viewer && npm install && npm run sync && npm run dev             # then open /rift.html
```

![A scripted game at 10:00, seen without fog](figures/full_map.png)

![The same game at 8:50, as the blue team sees it. A question mark is a camp that the team cannot see now. It believes the monsters there, or does not know when they return.](figures/full_map_fog.png)

The page plays, pauses and jumps, draws the fog of either team, targets, tower ranges and camp timers, and shows any champion's numbers. `lanesim_rift play data SEED MINUTES FILE` records any other game, and `lanesim_rift trace data SEED MINUTES` prints what each champion was told to do.
