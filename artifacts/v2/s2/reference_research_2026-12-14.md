# Reference research for the wave simulation, 2026-12-14

Status: research record. It verifies and extends `docs/v2/reference_mechanics.md` for minion waves and turrets. It
decides nothing. Open questions O-23 to O-27 and P-09 in `docs/v2/decisions.md` are the ones it informs.

## Sources and how they were read

| Key | Source | How it was read |
|---|---|---|
| CD-map | `https://raw.communitydragon.org/latest/game/data/maps/shipping/map11/map11.bin.json` | Downloaded whole and parsed with a script. Values are the file's own numbers. |
| CD-geo | `https://raw.communitydragon.org/latest/game/data/maps/mapgeometry/map11/base_srx.materials.bin.json` | Same. Holds the placed structures, the barracks and the minion paths. |
| CD-min | `https://raw.communitydragon.org/latest/game/data/characters/<name>/<name>.bin.json` for `sru_orderminionmelee`, `sru_orderminionranged`, `sru_orderminionsiege`, the three `sru_chaosminion*` and `sru_chaosminionsuper` | Same. |
| CD-tur | `https://raw.communitydragon.org/latest/game/data/characters/turret/turret.bin.json` | Same. |
| PN | `https://www.leagueoflegends.com/en-us/news/game-updates/patch-26-1-notes/` (dated 2026-01-07) | Through a summarizing fetch tool, asked for verbatim bullets. |
| W-x | `https://wiki.leagueoflegends.com/en-us/<Page>?action=raw` for `Minion`, `Melee_minion`, `Caster_minion`, `Siege_minion`, `Turret`, `Basic_attack`, `Attack_speed` | Raw wikitext through the same tool, asked for verbatim phrases. Direct download is refused (HTTP 403), so no wikitext was read by eye. |

Community Dragon's `latest` reported `"version": "16.24.8469498+branch.releases-16-24.content.release"` in
`https://raw.communitydragon.org/latest/content-metadata.json`. That is the game's internal number for patch 26.24.

Confidence labels:

- **verbatim-raw**: a field read by script from a Community Dragon file.
- **verbatim-wiki**: a phrase the fetch tool returned in quotation marks from raw wikitext or the patch notes. The tool
  can misquote, so these rank below raw data.
- **summarized**: the tool paraphrased.
- **computed**: our arithmetic on verbatim-raw numbers.
- **recollection**: not read in this session.

Which records apply to the standard game: each character file holds several `CharacterRecord` objects (Root, URF,
Brawl, NexusBlitz, Jade and unnamed hashes). We use `CharacterRecords/Root`. `map11.bin.json` holds eight
`BarracksConfig` objects. The six barracks placed in CD-geo reference `{147211fb}` (team 100) and `{e61e55a3}` (team
200). The two are identical except for one unnamed super-minion field, and both match the patch 26.1 notes (first
spawn 30 s, upgrades every 90 s). The other six configs belong to other modes (first spawn 50 s, or upgrades every
40 or 60 s).

## A. Wave schedule

| Quantity | Value | Source and quote | Confidence |
|---|---|---|---|
| First spawn | 30 s | CD-map `"InitialSpawnTimeSecs": 30.0`. W-Minion: "Starting from 00:30, waves spawn every 30 seconds." and, under V26.01, "Minion initial spawn time reduced to 0:30 from 1:05." | verbatim-raw |
| Interval before 14:00 | 30 s | CD-map `"WaveSpawnIntervalSecs": 30.0` | verbatim-raw |
| Interval from 14:00 | 25 s | PN: "At 14 minutes, minion waves now spawn every 25 seconds." Not found in the barracks config. | verbatim-wiki |
| Interval from 30:00 | 20 s | PN: "At 30 minutes, minion waves now spawn every 20 seconds." | verbatim-wiki |
| Spacing inside a wave | 0.8 s | CD-map `"MinionSpawnIntervalSecs": 0.800000011920929`. The wiki template gives 0.79. | verbatim-raw |
| Order inside a wave | Super, melee, siege, caster | The `units` list of the config is in the order `MinionType` 7, 4, 6, 5. The types are identified by their upgrade numbers (4 is melee, 5 caster, 6 siege, 7 super). The wiki lists the same order. | verbatim-raw for the list, summarized for its meaning |
| Melee count | 3. From 840 s, alternating 2 and 3. From 1500 s, always 2. | CD-map, type 4: `ConstantWaveBehavior SpawnCount 3`, then `"StartTimeSecs": 840` `RotatingWaveBehavior "SpawnCountsByWave": [2, 3]`, then `"StartTimeSecs": 1500` `ConstantWaveBehavior SpawnCount 2` | verbatim-raw |
| Caster count | 3. From 1800 s, 2. | CD-map, type 5: `SpawnCount 3`, then `"StartTimeSecs": 1800` `SpawnCount 2`. PN: "One fewer caster minion spawns on these waves." | verbatim-raw |
| Siege count | `[0, 0, 1]` rotating. From 840 s, `[1, 0]` rotating. From 1500 s, 1 every wave. | CD-map, type 6: `RotatingWaveBehavior "SpawnCountsByWave": [0, 0, 1]`, then `"StartTimeSecs": 840` `[1, 0]`, then `"StartTimeSecs": 1500` `ConstantWaveBehavior SpawnCount 1` | verbatim-raw |
| First siege wave | Wave 3, at 1:30 | The `[0, 0, 1]` rotation. PN: "First cannon minion wave: wave 4 ⇒ wave 3". W-Minion: "The first one spawns with the third wave". | verbatim-raw |
| One fewer melee on a siege wave | From 14:00 (840 s) | PN: "When a cannon minion spawns on these waves, one fewer melee minion spawns." (under the 14-minute bullet). W-Minion: "After '''14:00''', when a siege minion spawns on these waves, one fewer melee minion spawns." | verbatim-raw for the time, verbatim-wiki for the wording |

Which waves carry a siege minion after 14:00 (O-23). Waves 1 to 28 spawn at 30 s × n, so wave 27 is at 13:30 and
wave 28 at 14:00. The next waves are at 14:25 (29), 14:50 (30), 15:15 (31). The decisions log records the wiki's
sequence as "12:00 / 13:30 / 14:25 / 15:15". The raw data reproduces it if the rotation is indexed by the global wave
number: `[0, 0, 1]` gives a siege minion on waves 3, 6, ... 27, and `[1, 0]` gives one on odd waves, so 29 and 31 but
not 28. The melee rotation `[2, 3]` under the same index gives 2 melee on odd waves, the siege waves. The two
rotations agree with each other and with the wiki, which supports the reading. The raw file does not say how the
index is computed, so "global wave number" is an inference (computed). A rotation that restarted at 840 s would put a
siege minion on wave 28 at 14:00, which the wiki sequence excludes.

After 25:00 every wave has one siege minion and 2 melee. The patch notes mention no other composition change. A third
change sits in the raw data only: the wave composition of a super-minion wave (`"SpawnCountPerInhibitorDown":
[1, 1, 2]`), outside our scope.

## B. Per-minion stats

Base values, all from CD-min `CharacterRecords/Root`, verbatim-raw. Order and Chaos records agree.

| Field (raw name) | Melee | Caster | Siege |
|---|---|---|---|
| `baseHPModifiable` | 430 | 275 | 750 |
| `baseDamageModifiable` | 11 | 19.5 | 36 |
| `attackSpeedModifiable` | 1.25 | 0.667 | 1.0 |
| `attackRangeModifiable` | 110 | 550 | 300 |
| `baseArmorModifiable` | 0 | 0 | 0 |
| `baseMR` | absent (0) | absent (0) | absent (0) |
| `baseMoveSpeedModifiable` | 350 | 350 | 350 |
| `overrideGameplayCollisionRadius` | 48 | 48 | 65 |
| `pathfindingCollisionRadius` | 35.7437 | 35.7437 | 55.7437 |
| `acquisitionRange` | absent | 700 | absent |
| `wakeUpRange` | 450 | 635 | absent |
| `firstAcquisitionRange` | 1000 | 900 | absent |
| `towerTargetingPriorityBoost` | 2 | 1 | 5 |
| `perceptionBubbleRadius` | 1200 | 1200 | 1200 |
| `expGivenOnDeath`, `goldGivenOnDeath` | 62, 20 | 31, 14 | 75, 49 |
| `experienceRadius` | 1400 | 1400 | 1400 |

The super minion's Root record: HP 1500, AD 180, armor 100, MR −30, attack speed 0.85, range 170, acquisition range
600, radius 65.

Growth, from CD-map `BarracksConfig {147211fb}`, verbatim-raw:

| Field | Melee (type 4) | Caster (type 5) | Siege (type 6) |
|---|---|---|---|
| `HPUpgrade` | 35 | 9 | 85 |
| `HpMaxBonus` | 1120 | 325 | 5100 |
| `DamageUpgrade` | absent | 1.5 | 1.5 |
| `DamageUpgradeLate` | 3 | 2.5 | 2.5 |
| `DamageMax` | 69 | 105.5 | 90 |
| `ArmorUpgradeGrowth`, `ArmorMax` | 0.085, 20 | absent | absent |
| `GoldMax` | absent | absent | 90 |

Shared fields: `"UpgradeIntervalSecs": 90.0`, `"UpgradesBeforeLateGameScaling": 5`.

The wiki's formulas give the meaning of these fields (verbatim-wiki):

- Melee HP: "430 + 35 per upgrade, capped at (430 + 1120) health". AD: "11 for upgrades 1–5; then + 3 per upgrade,
  capped at (11 + 69) attack damage". Armor: "0 for upgrades 1–5; then + (0.085*(upgrade-6)/2*(upgrade-5)), capped at
  20 armor".
- Caster HP: "275 + 9 per upgrade, capped at (275 + 325) health". AD: "19.5 + 1.5 per upgrade for upgrades 1–5; then +
  4 per upgrade, capped at (19.5 + 105.5) attack damage".
- Siege HP: "750 + 85 per upgrade, capped at (750 + 5100) health". AD: "36 + 1.5 per upgrade, capped at (36 + 90)
  attack damage" with "(+4 instead at wave 15+)". Gold: "50 + 1 every upgrade".

So the late increment adds to the early one: 1.5 + 2.5 = 4 for caster and siege, 0 + 3 = 3 for melee. All three match
the wiki (computed). The upgrade size changes once, after upgrade 5. HP increments never change. No magic resistance
growth exists.

When upgrades happen. W-Minion: "Starting at 0:30 and every 90 seconds thereafter (regardless of which minion spawn),
minions gain an 'upgrade'." Upgrade n is at 30 + 90 × (n − 1) s: 0:30, 2:00, 3:30, 5:00, 6:30, then the first late
upgrade (n = 6) at 8:00. On this reading the first wave already has one upgrade: melee 465 HP, caster 284 HP and 21
AD, siege 835 HP and 37.5 AD. Those are the lower bounds the dossier took from the wiki's rendered pages. Whether the
0:30 upgrade really applies to wave 1 is an inference from the wiki text, not a raw value (summarized).

Values at chosen times on that reading (computed):

| Time | Upgrades | Melee HP / AD / armor | Caster HP / AD | Siege HP / AD |
|---|---|---|---|---|
| 0:30 | 1 | 465 / 11 / 0 | 284 / 21 | 835 / 37.5 |
| 5:00 | 4 | 570 / 11 / 0 | 311 / 25.5 | 1090 / 42 |
| 8:00 | 6 | 640 / 14 / 0 | 329 / 31 | 1260 / 47.5 |
| 14:00 | 10 | 780 / 26 / 0.85 | 365 / 47 | 1600 / 63.5 |
| 20:00 | 14 | 920 / 38 / 3.06 | 401 / 63 | 1940 / 79.5 |

Caps are reached after 32 upgrades (melee HP), 37 (caster HP) and 60 (siege HP), all after 20:00.

Movement speed (O-25). Base 350: CD-min `baseMoveSpeedModifiable 350`, PN "Base Movement Speed: 325 ⇒ 350"
(verbatim-raw). Steps: CD-map `"MoveSpeedIncreaseInitialDelaySecs": 600.0`, `"MoveSpeedIncreaseIntervalSecs": 300.0`,
`"MoveSpeedIncreaseIncrement": 25`, `"MoveSpeedIncreaseMaxTimes": 4` (verbatim-raw). That gives 350, 375, 400, 425,
450. The step times are **conflicting**:

- The raw fields read plainly give 10:00, 15:00, 20:00, 25:00. They could also mean 15:00 to 30:00 if the first step
  comes one interval after the delay, or be offset by the 30 s first spawn.
- W-Minion's template says "formula=325, +25 for every 5 minutes after 6:00 and until 26:00", which reads as 11:00,
  16:00, 21:00, 26:00. The same text still says 325, so it predates patch 26.1 at least in part. The page's history
  also holds "Now starts upgrading at minute 11:00 instead of 10:00".

All readings agree that speed is 350 until at least 10:00.

## C. Attack details

From CD-min, `basicAttack` of the Root record and the `...BasicAttack` spell, verbatim-raw:

| Quantity | Melee | Caster | Siege |
|---|---|---|---|
| `mAttackCastTime` (windup) | 0.393 s | 0.47 s | 0.3 s |
| `mAttackTotalTime` | 0.8 s | 1.5 s | 1.0 s |
| Windup share (cast ÷ total) | 49.1% | 31.3% | 30.0% |
| `missileSpeed` / `mMissileSpec.movementComponent.mSpeed` | 0 (no missile) | 650 | 1200 |
| Missile movement type | none | `FixedSpeedMovement` | `FixedSpeedMovement` |
| Missile behaviors | none | `CastOnMovementComplete`, `DestroyOnMovementComplete` | same |

W-Attack_speed gives the rule: "The updated way of calculating the windup percent is" attackCastTime ÷
attackTotalTime, and windup "scales the same as their attack's total time, proportionally to their attack speed"
(verbatim-wiki). Minions have no bonus attack speed in lane, so the windup is the cast time above and the attack
period is 1 ÷ attack speed: 0.8 s, 1.499 s, 1.0 s.

The caster has a second attack with `mAttackProbability 0.5` each (an animation variant with the same numbers) and a
`..._Frenzy` attack with missile speed 1300, which belongs to a Swiftplay rule.

Melee damage timing: a melee attack has no missile, so damage lands when the windup ends. That is the general basic
attack rule, not a sentence we found for minions (recollection for the wording, raw for "no missile").

Homing: the missile spec has a fixed speed and casts its effect when the movement completes. It has no
`mTracksTarget: false` flag, which other non-homing missiles in the map file carry. We read that as a target-following
missile (summarized). Whether a missile in flight disappears when its target dies: **not found**.

Target dies during windup: W-Basic_attack lists windup interruption when the "Attacker or the target dies", and
acquisition ends when "the target becomes invalid (e.g. they die or become untargetable)" (verbatim-wiki).

## D. Target selection

Priority list, W-Minion, verbatim-wiki, in order:

1. "Enemy champions attacking an allied champion."
2. "Enemy minions attacking an allied champion."
3. "Enemy minions attacking an allied minion."
4. "Enemy turrets attacking an allied minion."
5. "The closest enemy minion."
6. "The closest enemy champion."

Other sentences from the same page (verbatim-wiki):

- "In general, valid targets must be within 500 units of the minion in order to be acquired."
- "Allied champions being attacked by an enemy champion may be within 1000 range of the minion" to trigger a call for
  help.
- "Minions reevaluate their target in between each attack windup every few seconds." No number is given.
- "minions will not stop targeting that champion for a short time afterwards." No number is given.
- "When the minion loses sight of its target, the minion switches to a new target or keeps advancing".
- "Call for Help signals are also ignored while minions are already attacking an enemy turret."
- "Minions will prioritize the closest champion in the case there are multiple sources."
- Patch 26.10 removed a champion attacking a minion as a trigger: "We're removing this action entirely from aggroing
  minions."
- First wave: "Top and bottom lanes' minions are ghosted for 28 seconds, while middle lane minions are ghosted for 18
  seconds." and "They will ignore enemy champions until a champion walks much closer to them or until meeting with the
  enemy wave."
- "Minions respect unit collision as well as player-generated terrain."

The page has no leash rule, no chase duration and no rule for how minions arrange themselves around a target.

Raw constants that look like the missing numbers. They are in every `GameModeConstants` object of CD-map with the
same value (verbatim-raw for the numbers; their meaning is our guess from the names):

| Field | Value | Likely meaning |
|---|---|---|
| `ai_TargetMaxNumAttackers` | 5 | A limit on how many attackers the targeting score counts per target |
| `ai_TargetDistanceFactorPerAttacker` | 0.8 | A target looks nearer or farther per unit already attacking it |
| `ai_TargetDistanceFactorPerNeightbor` | 0.6 | The same for neighbours |
| `ai_TargetRangeFactor` | 0.7 | Unknown weighting of range in the score |
| `ai_MinionTargetingHeroBoost` | 150 | A distance bonus for champion targets |
| `ar_ClosingAttackRangeModifier` | 300 | Unknown |
| `ar_stopattackrangemodifier` | 100 | Likely the extra distance before an attacker gives up a target that moves out of range |
| `mvm_MaxLifetime` | 600 | Unknown; 600 s |
| caster `acquisitionRange` | 700 | Conflicts with the wiki's general 500 |
| `wakeUpRange` melee 450, caster 635 | | Likely the first-wave "walks much closer" rule |
| `firstAcquisitionRange` melee 1000, caster 900 | | Unknown |

These suggest the engine scores targets by distance adjusted for crowding, which would be the spreading rule. We
found no document that explains the formula.

## E. Damage modifiers

| Quantity | Value | Source and quote | Confidence |
|---|---|---|---|
| Minion damage to champions and structures | 60% | W-Minion: "Against champions and structures, minions deal 60% damage." PN: "Minion to turret damage: 55% ⇒ 60%" | verbatim-wiki |
| Siege damage to turrets | 84% | W-Siege: "Siege minions uniquely deal '''84%''' damage against turrets specifically instead." PN: "Cannon minion damage to turrets: 82.5% ⇒ 84%" | verbatim-wiki |
| Minion-on-minion bonus | Melee 2%, caster 3.5%, siege 5% of the target's current HP, on hit | W-Melee (V25.S1.1): "Now deals bonus damage on-hit equal to 2% of target's current health against lane minions." W-Caster (V26.09): "On-hit minion health ratio reduced to 3.5% of target's current health from 4%". W-Siege (V26.09): "reduced to 5% of target's current health from 6%". W-Minion: "minions deal bonus physical damage equal to a percentage of their target's current health". | verbatim-wiki |
| Reduction between minion types | None found | No page gives a type-against-type reduction. | not found |
| Turret shot on a minion | 45% melee, 70% caster, 14% siege, 5% super, of maximum HP | W-Turret, **patch history V6.22 only**: "Turret bullets now deal a fixed percent of minion maximum health." The current text has no figures. Its strategy section says "Melee minions may sustain two turret attacks, and then one champion attack to last hit." and "Ranged minions may sustain one champion attack, then one turret attack, then another champion attack to last hit.", which fits 45% and 70%. | verbatim-wiki, old |
| Siege share by turret tier | 14% outer, 11% inner, 8% inhibitor and nexus | Not found in this session. | recollection |
| Last-hit grace | See below | | |

Last-hit grace. W-Minion: "When a minion is below 0.35% of its '''maximum''' health and receives lethal damage from
another minion, its health is set to 1." and "This effect does not take place if the damage to the minion would exceed
190." with a delay template of 0.035. CD-map `GameplayConfig`: `"mMinionDeathDelay": 0.035`, `"mMinionAutoLeeway":
0.035`, `"mMinionAAHelperLimit": 190.0` (verbatim-raw). The delay is 0.035 s, about one server tick, not 0.066 s.

The "0.35%" threshold is as the tool quoted the template `{{fd|0.35}}%`. A threshold that small is below 2 HP for a
melee minion, so the rule only matters when a minion is almost dead. We could not check the number by eye.

Mid lane: W-Siege says siege minions "gain 30% bonus attack speed" "while attacking turrets specifically", as a
mid-lane rule (verbatim-wiki, sentence quoted in two fragments). CD-min siege has `"baseAttackSpeedBonus": 30.0` in
its tool data.

## F. Turrets

CD-tur, `CharacterRecords/SR_Outer`, `SR_Inner`, `SR_Inhibitor`, verbatim-raw:

| Field | Outer | Inner | Inhibitor |
|---|---|---|---|
| `baseHPModifiable` | 9000 | 5000 | 4750 |
| `baseDamageModifiable` | 182 | 187 | 187 |
| `baseArmorModifiable`, `baseMR` | 60, 60 | 60, 60 | 60, 60 |
| `attackSpeedModifiable` | 0.833 | 0.833 | 0.833 |
| `attackRangeModifiable` | 750 | 750 | 750 |
| `overrideGameplayCollisionRadius` | 88.4 | 88.4 | 88.4 |
| `pathfindingCollisionRadius` | 125 | 125 | 125 |
| `basicAttack.mAttackDelayCastOffsetPercent` | −0.161 | −0.161 | −0.161 |
| Missile `mSpeed` (`TurretBasicAttack`) | 1200 | 1200 | 1200 |
| `globalGoldGivenOnDeath` | 50 | 25 | 25 |

- AD growth (verbatim-wiki, W-Turret): outer "182 + 12 at 00:30 and every minute after that, capped at 350 at 13:30."
  Inner "187 + 16 at 3:00 and every minute after that, capped at 427 at 17:00." PN: "Maximum bonus AD: 192 at 16
  minutes ⇒ 168 at 14 minutes". 14 steps of 12 is 168, so the cap is reached at 13:30; the patch notes round to 14.
- Resistances: PN "Base resists: 15 ⇒ 60" and "Lose 15 armor/mr per minute starting at minute 11, capped at -60". The
  wiki's sentence, "Outer turrets decay at 11:00 until 15:00, losing 10 and 15 armor and magic resistance every
  minute", looks garbled; the patch notes win.
- Windup: the turret record has no cast time, only the offset. W-Attack_speed: "The original way of calculating the
  windup percent is" 0.3 + attackOffset. That gives 0.3 − 0.161 = 13.9% of a 1.2005 s attack, so 0.167 s (computed).
- Missile: W-Turret "Their shots travel at a speed of 1200 and are unblockable projectiles." and "Turret attacks, once
  their windup has completed, cannot be evaded".
- Radius: W-Turret "Turrets have a sight radius of 1350, a gameplay radius of 88.4, and an attack range of 750."
- Target retention (verbatim-wiki): a turret will "continue attacking that unit until it dies, leaves the attack
  range of the turret, or stops being targetable." It switches to a champion "once an enemy champion deals damage to
  an allied champion who is within 1400 range of a turret."
- Priority (verbatim-wiki, the lane-relevant items): "If several targets are in range, the turret chooses its new
  target by following this priority list": pets; "Siege Minion or Super Minion"; "Melee Minion"; "Caster Minion";
  "Champion". Inside a tier, "they will attack the closest and most prioritized enemy". The raw
  `towerTargetingPriorityBoost` values (super 6, siege 5, melee 2, caster 1) give the same order.
- Ramp: "The damage dealt by turrets increases by 50% each time they hit a champion, up to 150% bonus damage." "This
  effect resets 5 seconds after the last shot hits a champion, but it does not reset when switching targets."
- Reinforced Armor: "Reduces incoming damage by 80%, including true damage, when no enemy minions or Summoned Rift
  Herald are nearby."
- PN, all turrets: "Turret plates take 17% less damage from minions and ranged champions ⇒ Turrets take 20% more
  damage from melee champions".

How range is measured: **not found**. W-Basic_attack says only that a unit moves until its "attack range meets its
gameplay radius". The common statement is that range runs from the attacker's edge to the target's edge, so two units
are in range when the centre distance is at most range + attacker radius + target radius. That is recollection.
The melee attack spell's `castRange` of 73.9 has no documented meaning.

## G. Mid-lane geometry

All coordinates are (x, z) from CD-geo, chunk `Maps/MapGeometry/Map11/Chunks/SRS_Structures`, the translation row of
each object's `transform`. Mid is `"lane": 1`. Team 100 (Order, blue) is bottom-left. verbatim-raw.

| Object | Record | Order | Chaos |
|---|---|---|---|
| Outer turret | `Characters/Turret/CharacterRecords/SR_Outer` | (5846, 6396) | (8955, 8510) |
| Inner turret | `.../SR_Inner` | (5048, 4812) | (9767, 10113) |
| Inhibitor turret | `.../SR_Inhibitor` | (3651, 3696) | (11134, 11207) |
| Inhibitor | `Characters/Inhibitor/CharacterRecords/SR_Order`, `SR_Chaos` | (3210.6, 3217.5) | (11593.6, 11669.6) |
| Nexus turrets | `.../SR_Nexus` | (1748, 2270), (2177, 1807) | (13052, 12612), (12611, 13084) |
| Nexus | `Characters/Nexus/CharacterRecords/Root` | (1550.7, 1660.3) | (13243, 13235) |
| Mid barracks (spawn point) | `BarracksGeComponentDef "lane": 1` | (2008, 2079) | (12776, 12784) |
| Fountain turret | `SRUAP_Turret_Order5`, `SRUAP_MageCrystal` | (105, 134) | (14576, 14693) |

The champion spawn platform was not found as an object; the fountain turret positions stand in for the fountain.

`MinionPath_Mid` has its origin at (2952, 3474) and 15 waypoints. In absolute coordinates: (2952, 3474), (3856, 4170),
(4874, 5141), (5375, 5589), (5823, 5928), (6270, 6366), (6764, 6864), (7408, 7405), (8079, 8022), (8618, 8647),
(9149, 9105), (9625, 9543), (10193, 10035), (10822, 10646), (11808, 11479). Only the Order barracks carry a
`LinkedPath`; we assume Chaos minions walk the same path in reverse.

Distances (computed):

| Quantity | Value |
|---|---|
| Outer turret to outer turret, straight | 3759.6 |
| Outer to inner | 1773.7 (Order), 1796.9 (Chaos) |
| Inner to inhibitor turret | 1788.0 (Order), 1750.9 (Chaos) |
| Barracks to own inhibitor turret | 2305.2 (Order), 2276.6 (Chaos) |
| Barracks to own outer turret, straight | 5776.4 (Order), 5733.0 (Chaos) |
| Barracks to barracks, straight | 15183.8 |
| Barracks to the midpoint between the outer turrets (7400.5, 7453), straight | 7613.1 (Order), 7570.7 (Chaos) |
| Nexus to nexus | 16452.5 |
| Length of `MinionPath_Mid` | 11954.1 |
| Barracks to the nearer path end | 1684.4 (Order), 1624.8 (Chaos) |
| Barracks to barracks along the path | 15263.3, half is 7631.6 |
| Outer turrets projected on the path | at 4125.6 and 7852.6, 3727.0 apart |
| Turret offset from the path line | outer 318 and 324, inner 358 and 338, inhibitor turret 250 and 227 |

The dossier's recollections of about 3,760 and about 1,770 are confirmed.

First meeting of the waves: no source gives a game-clock time. Computed: at 350 speed each lead minion covers about
7,630 in 21.8 s, so centres would meet at about 0:51.8. Melee minions stop earlier, at attack or acquisition range,
so the first attacks should start near 0:51. This is a prediction for the owner's stopwatch check, not a sourced
value. The wiki's 18 s of ghosting for mid minions ends at 0:48, before the meeting.

Lane width: **not found** in this session. The turrets stand 320 to 360 from the path's centre line, which bounds the
half-width on the turret side.

## H. Pushing advantage and other pre-20:00 rules

Pushing advantage, confirmed:

- W-Minion: "The team with the higher average champion level gains the minion pushing buff." "This buff starts to
  apply at 3:30." "'''Bonus damage''' = (5% + (5% × ''Turret advantage of the lane'')) × ''Team level advantage''" and
  "'''Damage reduction''' = 1 + (''Turret advantage of the lane'' × ''Team level advantage'')". The level advantage is
  capped at 3. The reduction is a flat amount per hit, not a percentage.
- CD-map: `"mvm_StartTime": 210.0`, `"mvm_PercentDamageToOtherMinionsBase": 0.05`,
  `"mvm_PercentDamageToOtherMinionsByTowerAdvantage": 0.05`, `"mvm_LevelDiffCap": 3.0`,
  `"mvm_FlatDRFromOtherMinionsBase": 1.0`, `"mvm_UpdateInterval": 1.0` (verbatim-raw).
- Minion level: "New spawning minions level up based on their team's average champion level, rounded down to integer".

Rules before 20:00 that the dossier does not list:

1. Melee armor grows from upgrade 6 (8:00): 0.85 at 14:00, 3.06 at 20:00.
2. AD growth is in two phases, with the change after upgrade 5 (section B).
3. The first wave is ghosted (18 s in mid) and ignores champions until they come close.
4. The last-hit grace does not apply to a hit above 190 damage.
5. Call-for-help signals are ignored while a minion attacks a turret.
6. Siege minions get 30% bonus attack speed against turrets in the mid lane.
7. Outer turret AD rises by 12 per minute from 0:30, in steps.
8. Reinforced Armor: turrets take 80% less damage with no enemy minions nearby.
9. Minion movement speed may step to 375 at 10:00 or 11:00 and to 400 at 15:00 or 16:00 (conflict, section B).
10. Minion kills give XP within 1400 by the character records (`experienceRadius`), while the barracks config has
    `"ExpRadius": 1500.0` and the wiki says 1500. Outside the wave simulation, but a conflict to keep in mind.

## Still unknown after this search

| Value | Best guess | Basis |
|---|---|---|
| Whether wave 1 already has the 0:30 upgrade (465 or 430 melee HP) | It has it | The wiki's wording and its rendered lower bounds. An in-game look at the first melee minion settles it. |
| The exact time of the first late upgrade ("wave 15" or 8:00) | 8:00, wave 16 | `UpgradesBeforeLateGameScaling: 5` with upgrades from 0:30. The patch notes say "at wave 15" (7:30). |
| Movement speed step times | 10:00, 15:00, 20:00, 25:00 | Raw delay 600 s and interval 300 s. The wiki says 11:00 to 26:00. |
| Rotation index of the siege and melee counts after 14:00 | Global wave number, so 14:25, 15:15, ... | Reproduces the wiki's sequence. |
| Whether the 25 s interval starts with the wave after 14:00 | Yes, wave 29 at 14:25 | The wiki sequence. |
| Target re-evaluation interval | Once per attack cycle | The wiki says "in between each attack windup every few seconds". No number. |
| How long a minion keeps attacking a champion after a call for help | 2 to 3 s | Recollection. The wiki says "a short time". |
| Default acquisition range for melee and siege | 500 | The wiki's general statement. The raw caster value is 700. |
| Leash or chase distance | Target dropped at attack range + 100 | The name of `ar_stopattackrangemodifier`. A guess. |
| The targeting score formula and the spreading rule | Distance scaled by 0.8 per attacker up to 5 attackers | Names of the `ai_Target*` constants only. |
| Which radius minion separation uses (O-27) | Pathfinding radius (35.74, 55.74) for unit-to-unit collision, gameplay radius (48, 65) for ranges and hit tests | The field names. Recollection of how the engine uses them. |
| How attack range is measured | Edge to edge: centre distance ≤ range + both gameplay radii | Recollection. |
| Whether a minion missile disappears when its target dies | It disappears | Recollection. |
| Turret damage per shot by tier on the current patch | 45% / 70% / 14% outer, 11% inner, 8% inhibitor and nexus | A 2016 patch line for the first three, recollection for the tiers. |
| Turret windup | 0.167 s | The old windup formula applied to the raw offset. |
| Minion-on-minion bonus: applied before or after other modifiers, and its damage type | Physical, added on hit, against 0 armor until 8:00 | The wiki says "bonus physical damage". |
| First wave meeting time | Attacks start near 0:51 | Computed from the path and 350 speed. |
| Lane width | About 1000 | The dossier's outdated wiki figure. Not rechecked. |
| Fountain platform position | Near (400, 400) and (14300, 14400) | Recollection. Only the fountain turrets were found. |
| Siege base AD "39" in the patch notes | 36 base, 37.5 with the first upgrade | Raw data and the wiki agree on 36. The patch notes' 39 is unexplained. |

## Conflicts with the existing dossier

| Dossier entry | Dossier value | Finding | Source |
|---|---|---|---|
| Spacing inside a wave | 0.792 s | 0.8 s | CD-map `MinionSpawnIntervalSecs` |
| Siege cadence | "every second wave after" 14:00 | Also one every wave from 25:00 | CD-map, W-Minion |
| Wave composition | 3 melee, 3 casters | 2 melee on siege waves from 14:00, 2 melee always from 25:00, 2 casters from 30:00 | CD-map (already raised as O-24) |
| Melee stats | HP 465, AD 11 | Base 430 + 35 per upgrade. 465 is the value with one upgrade. | CD-min, CD-map |
| Caster stats | HP 284, AD 21 | Base 275 and 19.5. +9 HP per upgrade. AD +1.5 for upgrades 1 to 5, then +4. | CD-min, CD-map |
| Siege stats | HP 835, AD 37.5 (patch notes 39) | Base 750 and 36. +85 HP per upgrade. AD +1.5, then +4. | CD-min, CD-map |
| Per-upgrade increments | Not found | Found, section B | CD-map |
| Melee armor | "0 to 20" | 0 until upgrade 5, then 0.085 × (n−5)(n−6)/2. About 3 at 20:00. | W-Melee, CD-map |
| Movement speed | Breakpoints unknown | Four steps of 25, five minutes apart, starting at 10:00 or 11:00 | CD-map, W-Minion |
| Missile speeds | "about 650, about 1200", recollection | 650 and 1200 exactly | CD-min |
| Attack windups | Unknown | 0.393 s, 0.47 s, 0.3 s | CD-min |
| Acquisition range | 500 | 500 on the wiki; the raw caster record says 700 | CD-min |
| Last-hit grace | "leaves it at 1 HP for 0.066 s" | The delay is 0.035 s. No grace above 190 damage. | CD-map `GameplayConfig`, W-Minion |
| Turret shot on a minion | Listed as a current wiki value | Only in the wiki's V6.22 history. Not confirmed for the current patch. | W-Turret |
| Outer turret AD | "182 to 350, rising to 14:00" | +12 at 0:30 and each minute, 350 at 13:30 | W-Turret |
| Turret target priority | Siege, melee, caster, champions | Pets come first, and super minions share the siege tier | W-Turret |
| Turret gameplay radius | Not listed | 88.4 | CD-tur, W-Turret |
| Minion XP range (experience section) | 1500 | 1500 in the barracks config and the wiki, 1400 in each minion's record | CD-map, CD-min |
| Outer to outer, outer to inner | Recollection, about 3,760 and 1,770 | 3759.6 and 1773.7 / 1796.9, now from raw data | CD-geo |
| First waves meet | "24 to 25 s after spawn", recollection | About 21 to 22 s by our computation | CD-geo, computed |
| O-26, first siege wave | Open | Wave 3. The Siege minion page's "4th wave" line is the V25.S1.1 entry, which patch 26.1 reversed. | PN, CD-map |
