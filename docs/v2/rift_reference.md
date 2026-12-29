# Reference values of the full map

Collected on 2026-12-28 for `v2/data/rift/rules.toml` and `v2/data/rift/map.toml`, whose `source` lines name the rows below as "Dossier: M1". Community Dragon `latest` reported `16.24.8469498+branch.releases-16-24`, the internal number of live patch 26.24.

Two older collections of patch 26.22 belong to another project of the owner. The rows of theirs that the rules cite are repeated in section 9, so that nothing here depends on that project. Rows marked `not found` or `recollection` are not used as reference values. Where the rules leave something out or replace it, [full_map.md](full_map.md) section 5 says so.

## How to read this

Confidence labels:

- **verbatim-raw**: a script read the field from a Community Dragon file.
- **wiki**: summarized from a wiki page through the fetch tool. **wiki-src** means the page's source text (`?action=raw`) was read, still through the tool.
- **PN 26.1** / **PN 26.11**: Riot patch notes, read through the fetch tool.
- **computed**: arithmetic on the values above.
- **recollection**: from memory, unconfirmed. **not found**: searched and missing.

Source keys:

- CDc/`x` = https://raw.communitydragon.org/latest/game/data/characters/x/x.bin.json , record `CharacterRecords/Root`
- CDs = https://raw.communitydragon.org/latest/game/shared.cdtb.bin.json , object `Shared/Spells/<name>`
- CDm = https://raw.communitydragon.org/latest/game/data/maps/shipping/map11/map11.bin.json , level script `SR_DragonLevelScript` (object `{02a3f5cc}`)
- W/`Page` = https://wiki.leagueoflegends.com/en-us/Page
- PN 26.1 = https://www.leagueoflegends.com/en-us/news/game-updates/patch-26-1-notes/
- PN 26.11 = https://www.leagueoflegends.com/en-us/news/game-updates/league-of-legends-patch-26-11-notes/

## 0. Two scaling rules (needed by every table below)

| id | fact | value | source | confidence |
|---|---|---|---|---|
| S1 | Epic monster growth (since 26.1) | stat(L) = base + growth × (L − 1) × (0.7025 + 0.0175 × (L − 1)), the champion formula | PN 26.1 ("base stats and level ups similar to how champions do"). Checked: drake L6 = 5106.25, elder L13 = 17796.25, baron L11 = 17791.75, all equal to the wiki | verbatim-raw for base and growth, computed for the levels |
| S2 | Ordinary camp level | average level of all champions when the camp spawns (row B10g of the older collection) | W/Monster | wiki |
| S3 | Camp HP multiplier, Gromp, Murk Wolves, Raptors, Krugs | L1 (and L2) ×1.0; L3 to L11 ×1.2 to ×2.0 in steps of 0.1; L12 to L18 ×2.05 to ×2.35 in steps of 0.05 | W/Template:Jungle_monster_stat | wiki-src |
| S4 | Camp HP multiplier, Blue Sentinel (Red has the same end points) | L1 ×1.0; L3 ×1.2 (2760); then +0.1 per level to L18 ×2.7 (6210). So 2300 + 230 × (L − 1) from L3 | W/Blue_Sentinel | wiki-src; Red assumed equal from its 2300 to 6210 range |
| S5 | Camp AD multiplier, all camps | L1 ×1.0; L3 to L18: 1.1, 1.15, 1.2, 1.25, 1.35, 1.45, 1.55, 1.65, 1.8, 1.95, 2.1, 2.25, 2.4, 2.6, 2.8, 3.0 | W/Template:Jungle_monster_stat | wiki-src |
| S6 | Camp XP multiplier, all camps | L1 1.0, L2 1.0, L3 1.25, L4 1.3, L5 1.35, L6 1.4, L7 1.45, L8 and above 1.5 | same | wiki-src |
| S7 | Level 2 for HP and AD | the source lists level 1 and then level 3; level 2 reads as equal to level 1 | same | inferred |
| S8 | Armor and MR of ordinary camps | flat, no growth | CDc records have no growth field | verbatim-raw |

This closes gap 7 of the older economy collection (per-level camp curve).

## 1. Dragons

### 1.1 Timing and rules

| id | fact | value | source | confidence |
|---|---|---|---|---|
| D1 | First spawn | 5:00 (the script says game-start countdown + 235 s, so the countdown must be 65 s) | W/Dragon, CDm | wiki, consistent with raw |
| D2 | Respawn | 300 s after the kill; the spawn animation lasts 6.5 s | CDm `DragonSpawnRate` 300, `SpawnDurationSecs` 6.5 | verbatim-raw |
| D3 | Level | average champion level at spawn, minimum 6 | PN 26.1 | wiki + PN |
| D4 | Element order | first drake random of 6; second random among the 5 others; the map transforms after the 2nd kill; the third drake is a new element and every later drake repeats it | CDm `DRAGONS_TO_TERRAINCHANGE` 2, W/Dragon_pit | verbatim-raw for the 2, wiki-src |
| D5 | Dragon Soul | the team that kills its 4th elemental drake gets the soul of the rift's element, for the rest of the game. So the soul falls on the 4th to 7th drake of the game | CDm `DRAGONS_TO_ELDER` 4, W/Dragon | verbatim-raw for the 4, wiki; the 4th to 7th is computed |
| D6 | After a soul | no more elemental drakes; Elder Dragon takes the pit | W/Dragon | wiki |
| D7 | Elder first spawn | 6:00 after the drake that gave the soul (360 s since a 14.3 hotfix) | W/Dragon_pit | wiki-src |
| D8 | Elder respawn | 360 s | CDm `ElderDragonSpawnRate` 360 | verbatim-raw |
| D9 | Ancient Grudge | the pit dragon takes 15% less damage from a team per Dragon Slayer stack that team has, cap 60% (26.1; was 7%, cap 28%) | W/Dragon, PN 26.1 ("15/30/45%") | wiki + PN |
| D10 | Comeback XP | +25% XP per average level the killing team is behind, up to ×2 at 4 levels | PN 26.1 (Baron line), W/Dragon | wiki + PN |

### 1.2 Stats (all fields verbatim-raw from CDc unless noted)

| field | Infernal | Mountain | Ocean | Cloud | Hextech | Chemtech | Elder |
|---|---|---|---|---|---|---|---|
| record | sru_dragon_fire | _earth | _water | _air | _hextech | _chemtech | _elder |
| HP base + growth | 3625 + 375 | 4200 + 430 | 3625 + 375 | 3625 + 375 | 3625 + 375 | 3625 + 375 | 11500 + 575 |
| HP at min level, at 18 (computed) | 5106, 10000 | 5899, 11510 | 5106, 10000 | 5106, 10000 | 5106, 10000 | 5106, 10000 | 17796, 21275 |
| AD (no growth) | 70 | 105 | 70 | 35 | 47 | 47 | 150 |
| attacks per second | 0.5 | 0.25 | 0.5 | 1.0 | 0.75 | 0.5 | 0.5 |
| AD × AS (computed) | 35 | 26.3 | 35 | 35 | 35.3 | 23.5 | 75 |
| killer gold | 75 | 75 | 75 | 75 | 75 | 75 | 100 |
| global gold, each teammate | 0 | 0 | 0 | 0 | 0 | 0 | 150 |
| XP field | 160 local | same | same | same | same | same | 650 global, 0 local |

Same for all seven: armor 34 + 8 growth, MR 32 + 4 growth, attack range 500, move speed 330, acquisition range 1000,
attack total time 2.0 s with a 0.8 s windup, HP regeneration 0, XP radius 2000, gameplay radius 125, 4 CS (verbatim-raw).

| id | fact | value | source | confidence |
|---|---|---|---|---|
| D20 | Drake HP by level 6 to 18 | 5106, 5442, 5791, 6153, 6528, 6916, 7317, 7731, 8159, 8599, 9053, 9520, 10000 | S1 | computed |
| D21 | Armor by level 6 to 18 | 65.6, 72.8, 80.2, 87.9, 95.9, 104.2, 112.8, 121.6, 130.7, 140.1, 149.8, 159.8, 170 | S1 | computed, ends match the wiki |
| D22 | MR by level 6 to 18 | 47.8, 51.4, 55.1, 59.0, 63.0, 67.1, 71.4, 75.8, 80.4, 85.1, 89.9, 94.9, 100 | S1 | computed, ends match the wiki |
| D23 | Drake XP | 160 to 400 by level (6 to 18). A local pool for living allies within 2000, since Riot's "total experience" lines count local XP once and global XP five times. How the pool is split and the per-level curve are not found | PN 26.1, CDc (raw base 160, radius 2000), W/Dragon_pit | wiki + PN, pool reading inferred |
| D24 | On-hit bonus, share of the target's current HP, physical | Infernal 5%, Ocean 5%, Mountain **7%**, Cloud 4%, Hextech 4%, Chemtech 4%. The wiki says 5% for all but Chemtech. Elder: not in the file | CDc attack spells, `PercentCurrentHealthRatio` | verbatim-raw, conflicts with the wiki |
| D24b | Attack shape | Infernal: splash radius 350. Hextech: field `EveryXAttacks` 4, chains to 4 units within 700, slow 40% for 2 s. Others: one target. Elder: missile, cast radius 100 | CDc attack spells | verbatim-raw for numbers, shape inferred from field names |
| D24c | Armor penetration of dragons | 30% | W/Dragon | wiki |
| D25 | Damage to non-champions | +50% ("matching Dragon and Baron") | PN 26.1, void grub section | PN |
| D26 | Knockback on engage | knocks back enemies within 550 when it takes flight | W/Dragon | wiki |

### 1.3 What one drake gives (whole team, permanent, per stack)

| element | per stack | 4 stacks | source | confidence |
|---|---|---|---|---|
| Infernal | +3% AD and AP (multiplies total AD and AP) | 12% | CDs `SRX_DragonBuffInfernal` 0.03, W/Infernal_Might | verbatim-raw |
| Mountain | +5% armor and MR | 20% | `SRX_DragonBuffMountain` 0.05 | verbatim-raw |
| Ocean | heal 2% of missing HP every 5 s | 8% | `SRX_DragonBuffOcean` 0.02, 5 s | verbatim-raw |
| Cloud | +5% slow resist and +5% out-of-combat move speed | 20% | `SRX_DragonBuffCloud` 0.05, 0.05 | verbatim-raw, out-of-combat from the wiki |
| Hextech | +5 ability haste and +5% attack speed | 20, 20% | `SRX_DragonBuffHextech` 5, 0.05 | verbatim-raw |
| Chemtech | +6% tenacity and +6% heal and shield power | 24% | `SRX_DragonBuffChemTech` 0.06, 0.06 | verbatim-raw |

### 1.4 Souls and Elder

| id | fact | value | source | confidence |
|---|---|---|---|---|
| D40 | Infernal Soul | next hit explodes in radius 250 for 100 + 22.5% bonus AD + 13.5% AP + 2.75% bonus HP; 3 s cooldown | CDs `SRX_DragonSoulBuffInfernal` | verbatim-raw |
| D41 | Mountain Soul | after 5 s without damage, shield of 220 + 16% bonus AD + 12% AP + 12% bonus HP | CDs `...Mountain` | verbatim-raw |
| D42 | Ocean Soul | on damaging an enemy, over 4 s: heal 150 + 26% bonus AD + 17% AP + 7% bonus HP, mana 100 + 3.5% max; 30% effect from minions and monsters | CDs `...Ocean` | verbatim-raw |
| D43 | Cloud Soul | +15% move speed always; +50% (raw `MSAmount` 0.5; wiki says 60% in total) for 6 s after the ultimate, 30 s cooldown | CDs `...Cloud`, W/Infernal_Might | verbatim-raw, see conflict 7 |
| D44 | Hextech Soul | attack chains to 4 units (first plus 3), 25 to 50 true damage by level, slow 45% melee or 35% ranged decaying over 2 s, bounce range 600; 8 s cooldown | CDs `...Hextech` | verbatim-raw |
| D45 | Chemtech Soul | below 50% HP: +13% damage dealt, 13% less damage taken | CDs `...ChemTech` | verbatim-raw |
| D46 | Elder buff duration | 150 s, living teammates only, lost on death | W/Infernal_Might | wiki |
| D47 | Elder burn | true damage 75 to 225 over 2.25 s, by game time: 25 to 75 per tick, growing from 25:00 to 45:00 | CDs `ElderDragonBuff` 25, 75, 25, 45; W/Infernal_Might | verbatim-raw for the numbers |
| D48 | Elder execute | kills a champion below 20% max HP that the holder damages, 0.5 s delay, 2 s per-target cooldown | CDs `ElderDragonBuff` 0.2, 2.0; W/Infernal_Might | verbatim-raw |
| D49 | Elder team total | 850 gold (100 + 5 × 150), 3250 XP (5 × 650) | PN 26.1 | PN |

## 2. Void Grubs (`sru_horde`)

| id | fact | value | source | confidence |
|---|---|---|---|---|
| G1 | Count, spawn, respawn | 3 grubs, once, at 8:00, no respawn | W/Voidgrub | wiki |
| G2 | Despawn | 14:45, or 14:55 if in combat | W/Voidgrub | wiki |
| G3 | Level | average, minimum 7 | PN 26.1, W/Voidgrub | wiki + PN |
| G4 | HP | 1300 + 200 growth: 2269 at L7, 2455 L8, 2648 L9, 2848 L10, 3055 L11, 4700 at L18 | CDc/sru_horde | verbatim-raw, computed by level |
| G5 | AD | 12 + 2 growth: 21.7 at L7, 27.5 at L10, 46 at L18 | CDc/sru_horde | verbatim-raw, computed by level |
| G6 | Attack speed | raw field 1.0 with a 1.5 s attack time and 0.6 s windup; the wiki says 0.5 | CDc/sru_horde, W/Voidgrub | conflicting |
| G7 | Range, move speed | 500, 350 | CDc/sru_horde | verbatim-raw |
| G8 | Armor, MR | 34 + 8 growth, 32 + 4 growth (72.8 and 51.4 at L7) | CDc/sru_horde | verbatim-raw |
| G9 | Gold | 30 to the killer per grub (90 per camp), 0 global | CDc/sru_horde, PN 26.1 | verbatim-raw |
| G10 | XP | 65 per grub (195 per camp), radius 2000 | CDc/sru_horde, PN 26.1 | verbatim-raw |
| G11 | CS, pathing radius | 2 CS each; pathing radius 70. No gameplay-radius override in the file | CDc/sru_horde | verbatim-raw |
| G12 | Damage to non-champions | +50% | PN 26.1 | PN |
| G13 | Voidmites | each grub summons 4 every 12 s in combat, lifetime 5.5 s (wiki: about 6 s) | CDs `SRT_2024_Horde_SpawnMinis` | verbatim-raw |
| G14 | Voidmite stats | HP 180 + 30 growth (325 at L7, 690 at L18), AD 1.8 + 0.3 growth (3.25, 6.9), AS 2.0, range 125, MS 420, armor 0, 1 gold, 0 XP | CDc/sru_horde_mini | verbatim-raw |
| G15 | Survivors when a grub dies | heal 30% max + 30% missing HP, then lose the same over 10 s | W/Voidgrub | wiki |
| G20 | Touch of the Void, who and how many | every member of the killing team, 1 stack per grub, cap 3 (raw `MaxStacks` 3). W/Touch_of_the_Void still says 6 | CDs `SRT_2024_Horde_DoT`, W/Voidgrub_camp | verbatim-raw for the cap, wiki-src |
| G21 | Touch of the Void, effect | basic attacks on structures start a burn: true damage every 0.5 s for 4 s, refreshed by each attack | CDs, W/Touch_of_the_Void | verbatim-raw |
| G22 | Damage per tick at 1, 2, 3 stacks | melee 4, 12, 16; ranged 2, 6, 8 | CDs, PN 26.11 (was 3, 9, 12 and 1.5, 4.5, 6) | verbatim-raw |
| G23 | Per full 4 s burn | melee 32, 96, 128; ranged 16, 48, 64. That is 8, 24, 32 per second melee | G21, G22 | computed |
| G24 | Hunger of the Void | with 3 stacks (all three grubs), fighting a structure summons 1 allied Voidmite every 15 s, HP equal to 100% of a melee minion since 26.11 | CDs `SRT_2024_Horde_Summoner` (15 s), PN 26.11 (HP), https://www.riftpatchnotes.com/lol/unit/void-grubs (3 stacks, 1 Voidmite, since 25.9) | verbatim-raw for 15 s, second-hand for the rest |

## 3. Rift Herald (`sru_riftherald`, summoned form `sru_riftherald_mercenary`)

| id | fact | value | source | confidence |
|---|---|---|---|---|
| H1 | Spawn, despawn | once at 15:00; leaves at 19:45, or 19:55 in combat | W/Rift_Herald | wiki |
| H2 | Level | average, minimum 9 | PN 26.1 | wiki + PN |
| H3 | HP | 7000 + 700 growth: 11718 L9, 12418, 13142, 13892, 14665 L13, 18900 L18 | CDc/sru_riftherald | verbatim-raw, computed by level |
| H4 | AD | 60 + 10 growth: 127.4 at L9, 137.4, 147.8, 158.4, 169.5 L13, 230 at L18. The wiki's 99.5 is this formula at level 6, the minimum before 26.1, so its "99.5 to 250" looks stale | CDc, W/Rift_Herald | verbatim-raw, computed by level |
| H5 | AS, range, MS | 0.4, 250, 325; attack time 2.0 s, windup 0.5 s | CDc | verbatim-raw |
| H6 | Armor, MR | 34 + 8 growth (87.9 at L9), 32 + 4 growth (59.0 at L9) | CDc | verbatim-raw |
| H7 | On-hit | +20% of the target's current HP, physical | W/Rift_Herald | wiki |
| H8 | Gold, XP | 100 to the killer; 240 XP local, radius 2000; 4 CS | CDc, PN 26.1 | verbatim-raw |
| H9 | Eye on the back | a hit on the open eye deals 12% of her max HP as true damage, then it stays closed 6 s; does not open below 15% HP | CDc `RiftHeraldMercenary` (`EncounterEyeMaxHPDmg` 0.12, `EncounterEyeCD` 6), W/Rift_Herald | verbatim-raw, wiki for the 15% |
| H9b | Damage to non-champions | +50% (since 26.1) | https://www.riftpatchnotes.com/lol/unit/rift-herald | second-hand |
| H10 | Leash range | 1200 | W/Rift_Herald | wiki |
| H11 | Eye of the Herald item | lies 20 s at the pit entrance. The holder loses it after 4 minutes if unused: only a V7.9 note says so | W/Rift_Herald | wiki, low for the 4 minutes |
| H20 | Summoned Herald HP | 2500 + 270 growth: 4320 at L9, 7090 at L18 | CDc/sru_riftherald_mercenary | verbatim-raw |
| H21 | Summoned Herald AD | 48 + 8 growth: 101.9 at L9, 184 at L18. The wiki's "80 to 200" starts at level 6 | CDc, W/Rift_Herald | verbatim-raw, computed by level |
| H22 | AS, range, MS, armor, MR | 0.5, 250, 425, same armor and MR as H6 | CDc | verbatim-raw |
| H23 | Charge on a structure | 3000 true damage, 2.5 s windup; each later charge ×2/3 (3000, 2000, 1333, 889, 593) | CDc `HeraldLeapAttack` constant 3000; W/Rift_Herald for the sequence | verbatim-raw for 3000, wiki |
| H24 | Cost to herself | 66% of her current HP per charge | CDc `CurrentHealthRatioToSelf` 0.66 | verbatim-raw |
| H25 | Champion ride | up to 14 s raw (wiki 12.5), speed 150 to 600 in 4 s raw (wiki 5 s), up to 1050 near a tower, 250 true damage and a 1 s knock-up to champions hit | CDs `SRU_RiftHerald_ControlBattleSled` | verbatim-raw, small wiki mismatch |
| H26 | Gold for killing the summoned one | 25 | W/Rift_Herald | wiki |

## 4. Baron Nashor (`sru_baron`)

| id | fact | value | source | confidence |
|---|---|---|---|---|
| B1 | Spawn, respawn | 20:00, then 6:00 after the kill | W/Baron_Nashor, PN 26.1 | wiki + PN |
| B2 | Level | average, minimum 11. Updates only after 30 s out of combat | PN 26.1, W/Baron_Nashor | wiki + PN |
| B3 | HP by level 11 to 18 | 16300 + 170 growth: 17792, 17974, 18162, 18355, 18555, 18761, 18972, 19190 | CDc/sru_baron | verbatim-raw, computed by level |
| B4 | AD by level 11 to 18 | 175 + 20 growth: 350.5, 371.9, 394.0, 416.8, 440.3, 464.5, 489.4, 515 | CDc/sru_baron | verbatim-raw, computed by level |
| B5 | Attack speed | 0.625 (attack time 1.6 s, windup 0.283 s) | CDc | verbatim-raw |
| B6 | Range | 900 raw, 955 on the wiki (probably 900 + 55 for a target's radius) | CDc, W/Baron_Nashor | conflicting |
| B7 | Armor, MR | 34 + 8 growth (104.2 at L11), 32 + 4 growth (67.1 at L11), HP regeneration 0 | CDc | verbatim-raw |
| B8 | Gold | 150 to every teammate, plus 100 to the killer: 850 in total | CDc, PN 26.1 | verbatim-raw |
| B9 | XP | 650 to every teammate, at any distance and even dead; 0 local: 3250 in total. Comeback bonus as D10 | CDc, PN 26.1, W/Experience_(champion) | verbatim-raw, wiki for "even dead" |
| B10 | Movement | stationary, no leash ring | W/Monster | wiki |
| B11 | Baron's Gaze | the unit he attacked last deals 50% less damage to him, for 8 s | W/Baron_Nashor | wiki |
| B12 | Void Corruption | −0.5 armor and MR per stack on his attackers, cap 100 stacks (−50), 8 s | W/Baron_Nashor | wiki |
| B13 | Abilities | one every 6th attack, 100% AD magic in most cases, 1.25 s knock-up on the tentacle | W/Baron_Nashor | wiki |
| B20 | Hand of Baron | 180 s, living teammates only. "Lost on death" is recollection | CDc `BaronBuffDuration` 180, W/Hand_of_Baron | verbatim-raw for 180 |
| B21 | Bonus AD at 20, 22, ... 40 min | 12, 14, 16, 19, 22, 26, 30, 34, 39, 43, 48 | W/Hand_of_Baron | wiki-src; the 2-minute spacing is inferred from 11 values over 20 to 40 |
| B22 | Bonus AP at the same times | 20, 23, 27, 32, 37, 43, 50, 57, 65, 72, 80 | W/Hand_of_Baron | wiki-src |
| B23 | Recall | 4 s channel | older map collection, row C9b | wiki |
| B24 | Aura reach | a minion within 600 of a holder starts it, then all minions within 1450; it ends past 1500 | W/Hand_of_Baron | wiki |
| B25 | Minion speed | at least 92.5% of the nearby holders' average, cap 500 | W/Hand_of_Baron | wiki |
| B26 | Melee minion | +75 range; +50% MS within 500 of enemy minions or turrets; takes 85% less from minions | W/Hand_of_Baron | wiki-src |
| B27 | Caster minion | +100 range; +20 AD; missile speed 650 to 900 | W/Hand_of_Baron | wiki-src |
| B28 | Siege minion | +750 range (1050 in total); +50 AD; half attack speed; splash 200; on structures 200% base AD + 300% bonus AD; missile speed 1600 | W/Hand_of_Baron; splash 200 and missile 1600 also in CDs `S5_BaronMinionSiegeAttack` | wiki-src, verbatim-raw for the last two |
| B29 | Super minion | +25% attack speed; +50% MS within 800 of enemy minions or turrets | W/Hand_of_Baron | wiki-src |
| B30 | Damage taken from champions (melee, caster) | reduced 50% at 20 min, +1 point per minute, 70% at 40 min; 15% less from area, persistent and proc damage | W/Hand_of_Baron | wiki-src |

## 5. Ordinary camps

### 5.1 Base stats at level 1 (verbatim-raw from CDc unless marked)

| monster | record | HP | AD | AS | range | armor, MR | MS | gameplay radius | pathing radius | gold, XP | on-hit bonus (wiki) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Blue Sentinel | sru_blue | 2300 | 66 | 0.493 | field absent | 42, 42 | 275 | 131 | 30 | 90, 95 | 5% current HP, physical |
| Red Brambleback | sru_red | 2300 | 66 | 0.493 | 200 | 42, 42 | 275 | 120 | 60 | 90, 95 | 5% current HP, physical |
| Gromp | sru_gromp | 2050 | 70 | 0.425 | 150 | 42, 42 | 330 | 120 | 40 | 80, 120 | 5% current HP; all its damage is magic |
| Greater Murk Wolf | sru_murkwolf | 1600 | 30 | 0.625 | 175 | 42, 42 | 525 | 80 | 40 | 55, 50 | 3% current HP |
| Murk Wolf (×2) | sru_murkwolfmini | 630 | 10 (wiki, field absent) | 0.625 | 175 | 20, 20 | 525 | 50 | 31.5 | 15, 15 | none |
| Crimson Raptor | sru_razorbeak | 1200 | 17 | 0.667 | 200 | 42, 42 | 450 | 75 | 30 | 35, 20 | 3% current HP |
| Raptor (×5) | sru_razorbeakmini | 500 | 7 | 1.0 | 125 | 20, 20 | 525 | 50 | 22.5 | 8, 10 | none |
| Ancient Krug | sru_krug | **1400** | 57 | 0.613 | 150 | 42, 42 | 250 | 100 | 85 | 15, 15 | 3% current HP |
| Krug | sru_krugmini | 650 | 20 | 0.613 | 110 | 20, 20 | 400 (wiki 350) | 50 | 50 | 10, 10 | none |
| Mini Krug | sru_krugminimini | 60 | 13 | 0.613 | 110 | 20, 20 | 400 | 25 | 30 | 14, 16 | none |
| Rift Scuttler | sru_crab | 1550 | 35 (never attacks) | 0.638 | 300 | 42, 42 | 255, 155 out of combat (wiki) | 50 | 100 | 55, 100 | none |

Windups: Blue 0.567 s of 2.03, Red 0.53 of 2.03, both wolves 0.5 of 1.6, Crimson Raptor 0.3 of 1.5, Raptor 0.4 of 1.0, Ancient Krug 0.6 of 1.63 (verbatim-raw).
HP, AD and XP grow by S3 to S6. HP regeneration is 0 for all of them.

### 5.2 Leash, patience, targeting

| id | fact | value | source | confidence |
|---|---|---|---|---|
| L1 | Leash range | 650 for Blue, Red, Wolves, Raptors, Krugs; 450 for Gromp; 1200 for Rift Herald; none for Baron | camp pages on the wiki, W/Rift_Herald | wiki |
| L2 | What makes a camp aggressive | only an attack on it. A camp is neutral until then, and the whole camp answers | W/Monster | wiki |
| L3 | Target choice | the nearest champion by walking distance, seen or not | W/Monster | wiki |
| L4 | Patience is lost | while the monster is outside its leash range (faster the farther out, and faster if it is not attacked there), when it cannot reach its target, and at each target change (non-epic) | W/Monster | wiki |
| L5 | Target changes to empty the bar | 6, if nothing else drains it. So about 1/6 of the bar per change | W/Monster | wiki, share computed |
| L6 | Drain rate per second outside the range | not found | | not found |
| L7 | At zero patience: soft reset | 6 s walking home, heals 6% of max HP per second (36% in total), ignores attackers until it is inside its leash range | W/Monster | wiki |
| L8 | Ending a soft reset | an attack inside the leash range ends it, gives back some patience (amount not found) and stops loss for 1.5 s | W/Monster | wiki |
| L9 | Hard reset | after the 6 s: ignores everyone, heals "much faster" (rate not found), walks home faster | W/Monster | wiki |
| L10 | Speed when patience is out | +20% move speed | W/Template:Monster_patience | wiki-src |
| L11 | Recovery | starts 2 s after arrival, then over 2 s | W/Monster | wiki-src |
| L12 | Small monsters | share the large one's patience while it lives and is within 700 | W/Monster | wiki |
| L13 | Scuttler | never attacks; flees when a champion damages it; moves 100 slower out of combat | W/Rift_Scuttler | wiki |
| L14 | Scuttler HP by level | 1550 × (1 + 0.1 × (L − 1)) to L9, then 2790 + 310 × (L − 9), 5270 at L17 and above. First spawn: ×0.65 | W/Rift_Scuttler_camp | wiki-src |
| L15 | Scuttler gold by level 1 to 17 | 55 × 1, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2, 2.1, 2.2 | W/Rift_Scuttler_camp | wiki-src |
| L16 | Speed shrine | the page says "allies walking on the shrine", so enemies are excluded. This answers row C15d of the older collection | W/Rift_Scuttler_camp | wiki-src, indirect |

## 6. Smite and jungle item

| id | fact | value | source | confidence |
|---|---|---|---|---|
| M1 | Smite damage (true, to monsters and minions) | 600; 1000 after 15 treats; 1400 after 35 treats, and then to all nearby monsters too | CDs `SummonerSmite`, PN 26.1 | verbatim-raw |
| M2 | Charges | max 2, recharge 90 s, 15 s between casts, range 500 | CDs `SummonerSmite` | verbatim-raw |
| M3 | Start | 1 charge at the start; the recharge starts at 0:48 | W/Smite | wiki |
| M4 | On champions (from the first evolution) | 40 true damage, 20% slow for 2 s | CDs `SummonerSmite` | verbatim-raw |
| M5 | Heal from Smite | none since 12.22 | W/Smite | wiki |
| M6 | Pet damage | once per second: 20 to 150 by level + 10% bonus AD + 16% AP + 4% bonus HP + 25% bonus armor + 25% bonus MR, true damage to each monster | CDs `SummonerSmite` PetDPS, W/Gustwalker_Hatchling | verbatim-raw |
| M7 | Pet heal while fighting | 6 per second at levels 1 to 3, then +2 per level: 36 at level 18 | CDs `SummonerSmite` PetHPS | verbatim-raw |
| M8 | Heal per large monster killed | cap 90 to 250 by average level (70 + 20 per level, cap 250 at level 9), scaled by missing HP: 1.25% per 1% missing, so the full amount at 80% missing | CDs `Monster_Heal_Mis`, W/Gustwalker_Hatchling, PN 26.1 | verbatim-raw for the cap |
| M9 | Mana per large monster killed | 19 to 87 by average level (15 + 4 per level), more when mana is missing; 15 energy | CDs `Monster_Heal_Mis` | verbatim-raw |
| M10 | Damage to non-epic monsters | +10% (25% before 26.1) | PN 26.1 | wiki + PN |
| M11 | Damage taken from non-epic monsters | halved for the owner of a jungle item | PN 26.1 | wiki + PN |

## 7. Inhibitor, Nexus, super minion

| id | fact | value | source | confidence |
|---|---|---|---|---|
| I1 | Inhibitor HP, regeneration | 4000, 15 per second | CDc/inhibitor, records `SR_Order` and `SR_Chaos` | verbatim-raw |
| I2 | Inhibitor armor, MR | 20, 0 (armor is not in the record) | W/Inhibitor | wiki |
| I3 | Respawn | 5:00 after it falls; announced 15 s before | W/Inhibitor | wiki |
| I4 | Gold | 50 to the last hitter only, nothing global | W/Inhibitor | wiki |
| I5 | Radius | pathing radius 213.75. No gameplay-radius field | CDc/inhibitor | verbatim-raw |
| I6 | Gating | invulnerable while its turret stands | W/Inhibitor | wiki |
| I7 | Super minions per fallen inhibitor | about 8 waves, none in the last 2 waves before it returns | W/Inhibitor. The 8 predates or ignores the 25 s and 20 s wave intervals | wiki, medium |
| N1 | Nexus HP, regeneration | 5500, 20 per second | CDc/nexus Root | verbatim-raw |
| N2 | Nexus armor, MR | 20, 0 | W/Nexus | wiki |
| N3 | Nexus radius, sight | pathing radius 304 in Root, 350 in a second unnamed record; selection radius 397; sight 1350 | CDc/nexus | verbatim-raw, see conflict 9 |
| N4 | Gating | invulnerable while all 3 inhibitors stand, or while either Nexus turret stands | W/Nexus | wiki |
| U1 | Super minion | AS 0.85, attack time 1.44 s, windup 0.5 s, gameplay radius 65, pathing radius 55.5, range 170, HP regeneration field 10, MS 350, 49 gold base, 75 XP | CDc/sru_orderminionsuper | verbatim-raw |

## 8. Gameplay radii in one place (verbatim-raw, `overrideGameplayCollisionRadius`)

Dragons 125, Baron 105, Herald 110, summoned Herald 110, Blue 131, Red 120, Gromp 120, Greater Wolf 80, Wolf 50, Crimson Raptor 75,
Raptor 50, Ancient Krug 100, Krug 50, Mini Krug 25, Scuttler 50, super minion 65. Grub, Voidmite, inhibitor and Nexus have no such field, only pathing
radii 70, 30, 213.75 and 304.

## Conflicts and gaps

### Conflicts

1. **On-hit share of the drakes.** The raw attack spells give 7% for Mountain and 4% for Cloud and Hextech. The wiki gives 5% for all but Chemtech. The raw value is preferred.
2. **Herald AD.** The wiki's ranges start from the old minimum level 6. Use the raw base and growth (H4, H21).
3. **Grub attack speed.** Raw 1.0 with a 1.5 s attack time and no ratio field. Wiki 0.5. If grub DPS matters, use 0.5 as the more cautious reading, labelled assumed.
4. **Baron range.** Raw 900, wiki 955.
5. **Ancient Krug HP.** Raw 1400. The older collection has 1350 to 3172.5 from the wiki, so with raw the level-18 value would be 3290 (computed).
6. **Krug move speed.** Raw 400, wiki 350.
7. **Cloud Soul.** Raw burst 0.5 and permanent 0.15. The wiki says 60% after the ultimate. Neither 0.5 nor 0.65 equals 0.6.
8. **Touch of the Void cap.** Raw 3, one wiki page 6. Only 3 grubs exist, so 3 is the effective cap either way.
9. **Nexus pathing radius.** Root 304, a second record 350. Which record Summoner's Rift uses is not confirmed: Root by [reference_mechanics.md](reference_mechanics.md).
10. **Baron spell data.** `BaronAttackMelee` still holds `HealthPerMinute` 190 and `ADPerMinute` 10. PN 26.1 replaced these with level growth, and riftpatchnotes.com repeats the old per-minute rule. Use level growth.
11. **The 8 super-minion waves (I7)** were written for 30 s waves. A simulator should use 5:00 and its own wave clock.

### Gaps

1. Patience drain per second outside the leash range, the amount an attack restores, and the hard-reset heal rate: not found on the wiki and not in the client files searched.
2. Leash range of the dragons and the Void Grubs: not found. Dragons do have a leash ring since 13.17.
3. Per-level drake XP between 160 and 400, and how a local epic XP pool is split among allies: not found.
4. How long a champion can hold the Eye of the Herald in 2026, and what Glimpse of the Void gives now: not found.
5. Elder Dragon's on-hit share: not in the raw file. The wiki's 5% is the only figure.
6. Blue Sentinel attack range: the field is absent, so the engine default applies (unknown). Red has 200.
7. Small Murk Wolf AD: field absent, 10 from the wiki.
8. Gameplay radius of the grub, inhibitor and Nexus: no such field. Only pathing radii.
9. Inhibitor and Nexus armor: absent from the raw records, 20 from the wiki.
10. Hand of Baron AD and AP by minute, and the minion bonuses: only two fields were found raw (splash 200, missile 1600). The rest is wiki source text last changed in 9.2 and 9.23.
11. Live patch notes 26.23 and 26.24 mention no monster, Smite, inhibitor or Nexus change. Notes 26.2 to 26.10 and 26.12 to 26.22 were not read one by one: the raw files already hold their result, but wiki-only rows could be stale.
12. How long a first clear takes in the current season: **found on 2026-12-29, see section 10.** Before that we had only a guide. A guide of 2026-03-24 (dodge.gg, "Jungle Guide for League of Legends (2026)") says "a clean full clear finishes around 3:15 to 3:30" and, in the same text, "scuttle crab spawns at 3:30". The second is the timing from before patch 26.1 (C13a), so the first belongs to it as well. `role.jungle.monster_share` was set with that range (O-86).

### Reproduce

Downloads with plain `curl` of the CDc, CDs and CDm addresses above. The growth formula S1 is the whole computation.

## 9. Rows from the older collections of patch 26.22

Read on 2026-11-11 and copied unchanged. `fetched` means read on a page or in a file at that time. WIKI, W- and RIOT name the same wiki and patch notes as above. DD is Data Dragon 16.22.1, CD-MAP and CD-GEO are Community Dragon's `map11.bin.json` and `base_srx.materials.bin.json` of 16.22. The positions of the structures, camps, lane paths, walls and brush come from CD-GEO directly, through `v2/tools/build_rift_map.py`.

| id | fact | value | source | confidence |
|---|---|---|---|---|
| A2d | Super minions | Spawn in a lane while that lane's enemy inhibitor is down, replace the siege minion, at front of wave. 1 per lane; 2 per lane when all three inhibitors are down. Stop spawning two waves before the inhibitor respawns | W-Super; W-Minion | fetched |
| A4e | Super minion stats | HP 1600 - 7500; AD 185 - 480; AS 0.85; armor 100; MR -30; aura +35 armor and +35 MR to nearby non-super minions | W-Super | fetched (page internally inconsistent on AD, see conflicts) |
| A4i | Super minion vs non-turret structures | 12.5% damage | W-Super | fetched |
| A4j | Turret damage to minions (per shot, % of minion max HP, pre-mitigation) | Melee 45%; caster 70%; siege 14% / 11% / 8% by turret tier; super 7% | W-Melee; W-Caster; W-Siege; W-Super | fetched |
| A5a | First minion wave spawn time | 0:30 (was 1:05 before patch 26.1) | RIOT 26.1; WIKI Minion; CD-MAP BarracksConfig `InitialSpawnTimeSecs` 30 | fetched |
| A6b | Minion XP split | Per-champion share of base XP by number of sharing champions 1 / 2 / 3 / 4 / 5 / 6: 100 / 65 / 43.3 / 32.5 / 26 / 21.7%. So solo = 100%, any shared kill = about 130% total split equally. Before V26.01: 95 / 62 / 41.3 / 31 / 24.8 / 20.7% (solo 95%, shared 124%) | W-XP; W-Minion; R-26.1 | fetched x2 |
| B6f | Movement speed formula and soft caps | (base + flat) x (1 + sum of additive %) x product of multiplicative, x (1 - highest slow). Raw 415 to 490: final = raw x 0.8 + 83. Raw above 490: final = raw x 0.5 + 230. Raw below 220: final = 110 + raw x 0.5 | WIKI Movement_speed | fetched |
| B7b | Homeguard speed before 14:00 | +80% MS, decaying to +40% over 4 s after leaving the fountain | WIKI Homeguard; RIOT 26.1 | fetched |
| B7c | Homeguard speed after 14:00 (Riot notes: or after a turret falls in the lane) | +150% MS, decaying to +65% over 4 s | WIKI Homeguard; RIOT 26.1 | fetched |
| B8a | Lane minion base movement speed | 350 (was 325 before 26.1) | RIOT 26.1; WIKI Minion | fetched |
| B8b | Minion speed scaling | +25 four times, giving 350 / 375 / 400 / 425 / 450. Wiki display says steps at 11:00, 16:00, 21:00, 26:00; the data file says first step after 600 s then every 300 s, max 4 times | WIKI Minion; CD-MAP BarracksConfig {147211fb} | fetched (two sources disagree on exact step times, see conflicts) |
| B10h | Jungle-item bonus on large monsters | +80 XP per large monster always, +150 more for the first large monster killed; first camp always gives level 2. After jungle quest: +10 gold and +10 XP per camp | W-Pet; W-Jungling; W-RoleQuest | fetched |
| C13a | Initial spawn | 2:55 (was 3:30 before V26.01) | W-Scuttler; R-26.1 | fetched x2 |
| C13b | Count and location | Two at first spawn: one in the top half of the river, one in the bottom half | W-Scuttler | fetched |
| C13c | Respawn | 2:30 (150 s). Both initial Scuttlers must be killed before the respawn timer starts. After that only one Scuttler can be on the map at a time for the rest of the game; respawn location is random (top or bottom river) and shown ahead of time by a respawn marker | W-Scuttler | fetched |
| C13d | Later-game change | When Baron spawns at 20:00 all Scuttlers become permanently Voidborn: on death a void aura reveals enemy champions 3 s, non-champions 12 s, sets revealed wards to 1 HP. No extra health (wiki calls this a bug) | W-Scuttler | fetched |
| D12c | TIF, 15:00 to 29:59 | ceil(2 x (minutes - 15)) x 0.425%, range 0.425% to 12.75% | WIKI Death; CD-MAP scaling point 900 s, 0.00425 per 30 s | fetched |
| D12d | TIF, 30:00 to 44:59 | 12.75% + ceil(2 x (minutes - 30)) x 0.30%, range 13.05% to 21.75% | WIKI Death; CD-MAP scaling point 1800 s, 0.003 | fetched |
| D12e | TIF, 45:00 to 54:59 | 21.75% + ceil(2 x (minutes - 45)) x 1.45%, range 23.2% to 50.75%, capped at 50% | WIKI Death; CD-MAP scaling point 2700 s, 0.0145, `mScalingPercentCap` 1.5 | fetched |
| D12f | Total | death time = BRW + BRW x TIF; TIF steps every 30 s; displayed timer rounds up; maximum 78.75 s (level 18, 55:00 onward) | WIKI Death | fetched |
| E13a | Health | outer 9000, inner 5000, inhibitor turret 4750, nexus turret 3500 | WIKI Turret; RIOT 26.1 | fetched |
| E14a | Plates | 5 per turret on outer, inner and inhibitor turrets (inner and inhibitor plates are new in 26.1) | WIKI Turret; RIOT 26.1 | fetched |
| E14b | Plate break thresholds | at 10 / 25 / 45 / 70 / 100% missing health (was 20 / 40 / 60 / 80 / 100%) | RIOT 26.1; WIKI V26.01 | fetched |
| E14c | Health per plate | 10%, 15%, 20%, 25%, 30% of max. Outer: 900 / 1350 / 1800 / 2250 / 2700. Inner: 500 / 750 / 1000 / 1250 / 1500. Inhibitor turret: 475 / 712.5 / 950 / 1187.5 / 1425 | from E13a and E14b | fetched (derived) |
| E14d | Gold per plate | 120 local gold (was 125). Outer plates lose 10 gold per minute from 11:00, capped at -40, so 80 from 15:00 | WIKI Turret; RIOT 26.1 | fetched |
| E14e | When plates fall | never. "Turret plating is no longer removed at 14:00" (26.1) | WIKI Turret; RIOT 26.1 | fetched |
| E14f | Bulwark on plate break | each broken plate gives the turret 30 to 50 bonus armor and MR (by enemy champions within 850) for 20 s, stacking up to 4; durations overlap | WIKI Turret (30 to 50 since 26.3) | fetched |
| E14g | Early Fortification | removed. Top and mid outer turrets lost it in 25.5; no Summoner's Rift turret lists it now | WIKI Turret | fetched |
| E14h | Lane Swap Detector | added to top and mid outer turrets in 25.5, removed in 26.1 | WIKI Turret | fetched |
| E15a | Global gold per turret (to every teammate) | outer 50, inner 25, inhibitor turret 25, nexus turret 50 | WIKI Turret | fetched |
| E16b | Structure gating | a turret is invulnerable until the turret in front of it in the lane is destroyed; nexus turrets only become vulnerable once an inhibitor is down | WIKI Turret | fetched |
| E18a | Champion kill gold (base bounty by victim level) | Levels 1 - 6: 300; level 7: 310; +10 per level to 420 at level 18. First Blood +100 (reinstated V26.01). Minimum kill value 50. Single kill capped at base + 700 | W-Bounty | fetched |
| E18b | Assist gold | Assist pool = half the kill bounty paid, capped at 50% of base (150 at level 1 to 210 at level 18), split equally among assistors. Early game the pool is 50% - 100% by game time (breakpoints not stated) | W-Bounty | fetched; breakpoints unverified |
| E20b | Passive gold per 10 s | World Atlas 3; Runic Compass 5; Bounty of Worlds 5; final upgrades 9 (was 5 before V26.01) | W-Atlas; W-Compass; W-BoW; W-GoldIncome; R-26.1 | fetched x2 |
| E20g | Wiki's sustained rates (gold per 10 s, excluding base) | World Atlas: passive 3, minion sharing 10.5, ranged poke 13, melee poke 14. Runic Compass: 5, 15, 16, 17. Time to finish a 400-gold stage: World Atlas 22.2 min passive / 6.3 sharing / 5.1 ranged poke / 4.8 melee poke | W-GoldIncome | fetched (table may predate the V26.16 change to 18/21 gold) |
| E21a | Jungle item, lane minion penalty | 450 gold, requires Smite. Minion XP reduced 70% at game start, scaling to 0% by 20:00 (paused while more than 1.5 levels behind average). "Monster Hunter": if minion gold exceeds 40% of monster gold, minion kills give 13 less gold and 50% less XP; removed at 14:00 | W-Pet; W-XP | fetched x2 |
| F18a | Champion sight radius | 1350 (also pets, super minions, turrets), measured centre to centre | WIKI Sight | fetched |
| F18b | Minion sight radius | 1200 for melee, caster and siege minions; 1350 for super minions | WIKI Sight | fetched |
| F18c | Ward sight radius | 900 for Stealth Wards, Totem Wards and Control Wards; 500 for Farsight Wards | WIKI Sight | fetched |
| F18d | Attack-from-fog reveal | attacker is revealed in a 300 radius for 2 s | WIKI Sight; WIKI Brush | fetched |
| F19a | Stealth Ward trinket charges | 2 charges, 2 s between uses | WIKI Stealth_Ward; DD item 3340 | fetched |
| F19b | Stealth Ward trinket recharge | 210 to 90 s, scaling with average champion level (26.1 set 170 to 90; 26.3 set 210 to 90; before 2026 it was 210 to 120) | WIKI Stealth_Ward; DD item 3340 | fetched |
| F19c | Stealth Ward duration | 90 to 120 s by average champion level; 3 health; 625 placement range; 10 gold to the killer | WIKI Stealth_Ward | fetched |
| F19d | Maximum Stealth Wards per player | 3 on the map (shared between Stealth and Totem wards); placing a fourth removes the oldest (the removal behaviour is from memory) | WIKI Stealth_Ward | fetched |

## 10. The first clear and the items, patch 26.24

Collected on 2026-12-29 from pages and data files that anybody can open. Values marked raw were read in a downloaded file. A page was read as text.

### 10.1 How long a full clear takes

| Source | Sample | What it says |
|---|---|---|
| Fogbreak, [full clear by rank](https://fogbreak.eu/numbers-by-rank/jungle-full-clear-time/), 26.24, raw CSV | 95,684 games. A clear is level 4 with at least 24 jungle minions at 4:00. | Median 196 s in Iron, 186 in Gold, 181 in Emerald, 180 in Diamond, **177 in Master and above** (29,789 clears) |
| Fogbreak by champion, 26.21 to 26.23, raw CSV | At least 200 clears for each champion | Master and above: Shyvana 171, Hecarim 172, Diana 173, Graves 173, Jarvan IV 174, Lee Sin 180, Jax 184 |
| MetaBot, [jungle paths](https://metabot.gg/en/league/jungle-paths), 26.24 | 2,322,902 games, all ranks | Typical 3:01. Karthus 2:49, Hecarim 2:55, Shyvana 2:56, Graves 2:58 |
| LoL Recommender, [clear times](https://www.lolrecommender.com/jungle-clear-times), 26.24 | 1,296 games | Karthus 2:54, Shyvana 2:57, Graves 3:01, Lee Sin 3:28 |

No source separates a clear with help at the first camp from one without. The times agree with what the owner expected (2:57 as the median of Master and above, 2:50 to 2:55 for fast champions).

### 10.2 When each camp dies

MetaBot, 26.24, blue side, the blue buff first, in seconds. These thirty-six times are what `role.jungle.monster_share` was fitted to.

| | Blue | Gromp | Wolves | Raptors | Red | Krugs |
|---|---:|---:|---:|---:|---:|---:|
| Karthus | 75 | 95 | 117 | 135 | 149 | 167 |
| Hecarim | 78 | 97 | 119 | 137 | 152 | 170 |
| Shyvana | 76 | 95 | 117 | 136 | 153 | 172 |
| Diana | 77 | 97 | 119 | 138 | 153 | 172 |
| Graves | 78 | 98 | 120 | 139 | 156 | 175 |
| Nidalee | 80 | 100 | 124 | 143 | 159 | 178 |
| Median | 77.5 | 97 | 119 | 137.5 | 153 | 172 |
| **Ours, share 2.0** | 73.8 | 96.7 | 115.9 | 138.7 | 156.3 | 173.9 |

HP, attack, resistances, gold, XP and the times of appearance of all six camps were compared field by field with the client files of 16.24 and agree with section 5. The six small krugs are left out, and their gold and XP belong to the larger ones. That makes our last camp faster by an estimated 2 to 4 s.

### 10.3 Items

Prices, components and attributes are from Data Dragon 16.24.1 (`item.json`, raw). Each `[gear.*]` table in `rules.toml` names its item. **What an item does beyond its attributes is left out,** such as burns, shields and actives. So an item with a strong effect is worth less here than in the reference, and the choice between items means nothing. What the items are for is the size and the pace of what gold buys.
