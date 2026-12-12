# V2 reference-game mechanics

Status: provisional dossier, collected 2026-12-12. The owner reviews it at roadmap stage S0 before any value enters the ruleset.

This page records what League of Legends does, with a source for each value. It does not say what V2 models. [design.md](design.md) decides that and cites this page.

## How to read the confidence column

- **wiki** means an agent extracted the value from the named page of the official League of Legends Wiki on 2026-12-12. The agent read each page through a summarizing fetch tool, so nobody has checked the table cell by eye. Check each value by eye before it becomes a ruleset constant.
- **patch notes** means the value comes from Riot's patch 26.1 notes.
- **recollection** means no page confirmed the value. Treat it as a guess to replace.
- **unknown** means we found nothing.

The pages describe patch 26.23. The live patch on the collection date was 26.24. Sources use these keys, where W is `https://wiki.leagueoflegends.com/en-us/`.

| Key | Page |
|---|---|
| Min, Mel, Cas, Sie | W`Minion_(League_of_Legends)`, W`Melee_minion`, W`Caster_minion`, W`Siege_minion` |
| Tur | W`Turret` |
| Syn | W`Syndra` |
| XP, Gold, Bty | W`Experience_(champion)`, W`Gold`, W`Champion_gold_bounties` |
| Dth, Rec, Ftn, HG | W`Death`, W`Recall`, W`Fountain`, W`Homeguard` |
| AS, BA, Arm, Sight | W`Attack_speed`, W`Basic_attack`, W`Armor`, W`Sight` |
| PN | `https://www.leagueoflegends.com/en-us/news/game-updates/patch-26-1-notes/` |

## Minions

| Quantity | Value | Source | Confidence |
|---|---|---|---|
| First spawn and interval | 0:30, then every 30 s. Every 25 s from 14:00. (Before patch 26.1 the first spawn was 1:05.) | Min, PN | wiki |
| Spacing inside a wave | 0.792 s between minions. Order is 3 melee, the siege minion if any, 3 casters. | Min | wiki |
| Siege cadence | First on wave 3 (1:30), every third wave until 14:00, every second wave after | Min, Sie | wiki |
| Stat upgrades | Every 90 s, from 0:30 | Min | wiki |
| Melee | HP 465 to 1550, AD 11 to 80, attack speed 1.25, range 110, armor 0 to 20, gold 20, XP 62, radius 48 | Mel | wiki |
| Caster | HP 284 to 600, AD 21 to 125, attack speed 0.667, range 550, gold 14, XP 31, radius 48 | Cas | wiki |
| Siege | HP 835 to 5850, AD 37.5 to 126, attack speed 1.0, range 300, gold 50 plus 1 per upgrade, XP 75, radius 65. The patch notes give base AD 39. | Sie, PN | wiki, one conflict |
| Per-upgrade increments | Not found | | unknown |
| Movement speed | 350 early, rising in steps to 450 | Min | values wiki, breakpoints unknown |
| Missile speeds, attack windups | Caster about 650, siege about 1200 | | recollection |
| Acquisition range | 500. A call for help reaches 1000. | Min | wiki |
| Target priority | 1 enemy champion attacking an allied champion. 2 enemy minion attacking an allied champion. 3 enemy minion attacking an allied minion. 4 enemy turret attacking an allied minion. 5 closest enemy minion. 6 closest enemy champion. A minion switches only to a higher priority. | Min | wiki |
| Call for help | A basic attack or a unit-targeted ability on an enemy champion triggers it. Since patch 26.10, a champion attacking a minion does not. | Min | wiki |
| Target re-evaluation interval | "Every few seconds", during the attack windup | Min | interval unknown |
| How long minions keep attacking a champion | 2 to 3 s | | recollection |
| Collision | Minions respect unit collision. No spreading rule is documented. | Min | wiki, qualitative |
| Damage to champions | 60% | Min | wiki |
| Damage to turrets | 60% for melee and caster, 84% for siege | Min, Sie, PN | wiki |
| Minion-on-minion bonus | Each hit adds a share of the target's current HP. Melee 2%, caster 3.5%, siege 5%. | Mel, Cas, Sie | wiki |
| Turret shot on a minion | A share of maximum HP. Melee 45% (3 shots), caster 70% (2 shots), siege 14% from an outer turret (8 shots). | Tur | wiki |
| Last-hit grace | Lethal minion damage on a minion below 0.35% HP leaves it at 1 HP for 0.066 s | Min | wiki |
| Pushing advantage | From 3:30, the higher-level team's minions deal (5% + 5% × turret advantage) × level advantage more damage to minions, with the level advantage capped at 3, and take slightly less | Min | wiki |
| Minion level | Follows the team's average champion level | Min | wiki |

## Outer turret

| Quantity | Value | Source | Confidence |
|---|---|---|---|
| HP | 9000 (5000 before patch 26.1) | Tur, PN | wiki |
| AD | 182 to 350, rising to 14:00 | Tur | wiki |
| Attack speed, range, sight | 0.833, 750, 1350 | Tur | wiki |
| Armor and magic resistance | 60 each, falling by 15 per minute from 11:00 to 15:00 | Tur, PN | wiki |
| Missile speed | 1200 | Tur | wiki |
| Ramp on champions | Each hit on a champion adds 50% damage, up to +150%. The ramp resets 5 s after the last champion hit. | Tur | wiki |
| Target priority | Siege, then melee, then caster, then champions. Closest first inside a tier. | Tur | wiki |
| Switch rule | A turret that is not already attacking a champion switches to an enemy champion who damages an allied champion within 1400 | Tur | wiki |
| Plates | 5 plates, 120 gold each. The thresholds sit at 10, 25, 45, 70 and 100% missing HP. Plates are permanent since patch 26.1 (they fell at 14:00 before). Plate gold falls by 10 per minute from 11:00, by at most 40. | Tur, PN | wiki |
| Destruction gold | 0 local, 50 global, 300 more for the first turret of the game | Tur, PN | wiki |
| Champion basic attacks on turrets | 100% AD plus 60% AP | Tur, BA | wiki |
| Deeper turrets | Invulnerable while a turret in front of them stands | Tur | wiki |

Season-specific turret systems exist that V2 excludes (see design.md §11): Bulwark stacks, Crystalline Overgrowth, and the backdoor reduction.

## Lane geometry

| Quantity | Value | Source | Confidence |
|---|---|---|---|
| Lane width | About 1000 | W`Lanes`, flagged outdated | wiki |
| Fountain to fountain | About 20,500 along the diagonal | W`Summoner%27s_Rift` | wiki |
| Mid outer turret to mid outer turret | About 3,760 | | recollection of map coordinates |
| Outer turret to inner turret | About 1,770 | | recollection of map coordinates |
| Time for the first waves to meet | About 24 to 25 s after spawn | | recollection |

Stage S0 replaces the recollections with measurements from public map coordinate data, checked against the owner's in-game stopwatch timings.

## Experience and gold

| Quantity | Value | Source | Confidence |
|---|---|---|---|
| Minion XP range | 1500 | XP | wiki |
| XP to the next level | 280 for level 2, then 100 more per level, up to 1880 for level 18 | XP | wiki |
| Champion kill XP | 42 to 990 by victim level, with level-difference adjustments | XP | range wiki, table unknown |
| Minion catch-up XP | A champion more than one level below the minion level gains bonus minion XP, up to +240% at six levels below. Active once enemy minions are level 6. | XP | wiki |
| Starting gold | 500 | Gold | wiki |
| Passive gold | 20.4 per 10 s from 1:05 | Gold, PN | wiki |
| Kill gold | 300 at levels 1 to 6, then 10 more per level, 420 at 18 | Bty | wiki |
| First blood | 100 more | Bty, PN | wiki |
| Bounties | Farm and kill leads add a bounty to the leader | Bty | wiki |

## Death, recall, base

| Quantity | Value | Source | Confidence |
|---|---|---|---|
| Respawn time, levels 1 to 18 | 10, 10, 12, 12, 14, 16, 20, 25, 28, 32.5, 35, 37.5, 40, 42.5, 45, 47.5, 50, 52.5 s | Dth | wiki |
| Time factor | None before 15:00, then +0.425% per 30 s | Dth | wiki |
| Recall | An 8 s channel. Damage and hard crowd control interrupt it. | Rec | wiki |
| Fountain regeneration | 2% of maximum HP and 2.5% of maximum mana every 0.25 s | Ftn | wiki |
| Homeguard | Before 14:00, +80% movement speed that decays to 40% over 4 s after leaving the fountain. It ends on combat. | HG, PN | wiki |

## Champion reference (Syndra, patch 26.23)

| Quantity | Value | Source | Confidence |
|---|---|---|---|
| HP, mana | 583 +100 per level, 480 +40 per level | Syn | wiki |
| HP and mana regeneration per 5 s | 6.5 +0.6, 8 +0.8 | Syn | wiki |
| AD, armor, magic resistance | 54 +2.9, 25 +4, 30 +1.3 | Syn | wiki |
| Attack speed | Base 0.658, ratio 0.625, +2% per level, windup 18.75% of the attack time | Syn | wiki |
| Attack range, attack missile speed, movement speed | 550, 1800, 330 | Syn | wiki |
| Gameplay radius | 65 | Syn | wiki |
| Q | Range 800, radius 210, no cast time, lands after 0.6 s. Damage 90/125/160/195/230 + 70% AP. Cooldown 7 s. Mana 40 to 60. The sphere lasts 6 s. | Syn | wiki |
| W | Grabs a sphere or a minion, holds it up to 5 s, throws it up to 950. Radius 225. Damage 70/100/130/160/190 + 65% AP. Slow 25% for 1.5 s. Cooldown 13 to 9 s. Mana 60 to 100. | Syn | wiki, grab range unclear |
| E | Cast time 0.25 s, range 700, cone 56°. Damage 60/95/130/165/200 + 60% AP. Knocks enemies back. Pushed spheres travel 950 to 1200 and stun for 1.25 s. Cooldown 17 to 15 s. Mana 60. | Syn | wiki, stun-line width unclear (120 or 200) |
| R | Range 675, cast time 0.25 s. Damage 80/120/160 + 20% AP per sphere, 3 to 7 spheres. Cooldown 120/100/80 s. Mana 100. | Syn | wiki |
| Passive | Splinters upgrade each ability at thresholds | Syn | wiki |
| Skill order | Q first, then W, then E. R at levels 6, 11, 16. | third-party guide | one source |

## Items on a common build

Builds change by patch, and the sources we read disagree on the first item.

| Item | Cost | Stats | Confidence |
|---|---|---|---|
| Doran's Ring | 400 | 18 AP, 90 HP, mana regeneration, +5 damage to minions on hit | wiki |
| Amplifying Tome, Sapphire Crystal | 400, 300 | components | wiki |
| Lost Chapter | 1200 | 40 AP, 10 ability haste, 300 mana | wiki |
| Luden's Echo | 2750 | 100 AP, 10 ability haste, 600 mana, a damage proc | wiki |
| Boots, Sorcerer's Shoes | 300, 1100 | +25 and +45 movement speed, 12 magic penetration | wiki |
| Needlessly Large Rod | 1200 | component | wiki |
| Shadowflame | 3200 | 110 AP, 15 magic penetration | wiki |
| Health Potion | 50 | 120 HP over 15 s | wiki |

## Combat formulas

| Quantity | Value | Source | Confidence |
|---|---|---|---|
| Mitigation | Damage × 100 / (100 + R) for resistance R ≥ 0 | Arm | wiki |
| Attack time | 1 / (base + ratio × bonus) | AS | wiki |
| Windup | Windup share × attack time. A new command cancels a windup. A fired basic attack always lands. | AS, BA | wiki |
| Sight | Champions and turrets 1350, lane minions 1200 | Sight | wiki |

## Open items for stage S0

1. Check every "wiki" value by eye and record the page revision date.
2. Measure or source the unknowns: minion missile speeds and windups, per-upgrade stat increments, movement-speed breakpoints, the target re-evaluation interval, how long minions keep attacking a champion, the W grab range, the E stun-line width.
3. Measure the lane distances.
4. Decide the patch pin (decision D-14 in [decisions.md](decisions.md)).
