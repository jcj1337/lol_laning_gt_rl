# V2 reference-game mechanics

Status: provisional dossier. First collection 2026-12-12, from the wiki through a summarizing tool. Second collection 2026-12-14 for minions, turrets and the mid lane, read by script from the game's raw data files for patch 26.24 as Community Dragon publishes them, with the wiki and the patch 26.1 notes read again for verbatim phrases. The record of the second collection, with every quote, is `artifacts/v2/s2/reference_research_2026-12-14.md`. The owner's review H0 is still open, and nobody has checked a wiki value by eye.

This page records what League of Legends does, with a source for each value. It does not say what V2 models. [design.md](design.md) and the ruleset decide that and cite this page.

## How to read the confidence column

Rows from the second collection use the record's own labels.

- **verbatim-raw** means a script read the field from a Community Dragon data file.
- **verbatim-wiki** means the fetch tool returned the phrase in quotation marks from raw wikitext or from the patch notes. The tool can misquote, so these rank below raw data.
- **summarized** means the tool paraphrased.
- **computed** means our arithmetic on verbatim-raw numbers.
- **not found** means the second collection looked and found nothing.

Rows the second collection did not revisit keep the labels of the first.

- **wiki** means an agent extracted the value from the named page of the official League of Legends Wiki on 2026-12-12. The agent read each page through a summarizing fetch tool, so nobody has checked the table cell by eye. Check each value by eye before it becomes a ruleset constant.
- **patch notes** means the value comes from Riot's patch 26.1 notes.
- **recollection** means no page confirmed the value. Treat it as a guess to replace.
- **unknown** means we found nothing.

Where the second collection changed a value, the row says "Superseded" and gives the first collection's value, so the owner can see what moved.

The wiki pages describe patch 26.23. The live patch on both collection dates was 26.24. Community Dragon's `latest` files report version `16.24.8469498`, the game's internal number for patch 26.24. Sources use these keys, where W is `https://wiki.leagueoflegends.com/en-us/` and CD is `https://raw.communitydragon.org/latest/game/data/`.

| Key | Source |
|---|---|
| Min, Mel, Cas, Sie | W`Minion_(League_of_Legends)`, W`Melee_minion`, W`Caster_minion`, W`Siege_minion`. The second collection read the raw wikitext (`?action=raw`) of the same pages. |
| Tur | W`Turret` |
| Syn | W`Syndra` |
| XP, Gold, Bty | W`Experience_(champion)`, W`Gold`, W`Champion_gold_bounties` |
| Dth, Rec, Ftn, HG | W`Death`, W`Recall`, W`Fountain`, W`Homeguard` |
| AS, BA, Arm, Sight | W`Attack_speed`, W`Basic_attack`, W`Armor`, W`Sight` |
| PN | `https://www.leagueoflegends.com/en-us/news/game-updates/patch-26-1-notes/` |
| CD-map | CD`maps/shipping/map11/map11.bin.json`: barracks configurations, game-mode constants, gameplay configuration |
| CD-geo | CD`maps/mapgeometry/map11/base_srx.materials.bin.json`: placed structures, barracks and minion paths |
| CD-min | CD`characters/<name>/<name>.bin.json` for `sru_orderminionmelee`, `sru_orderminionranged`, `sru_orderminionsiege`, the three `sru_chaosminion*` files and `sru_chaosminionsuper` |
| CD-tur | CD`characters/turret/turret.bin.json` |

Each character file holds several `CharacterRecord` objects, one per game mode. The standard game's is `CharacterRecords/Root`. The six barracks placed in CD-geo use the barracks configurations `{147211fb}` (team 100) and `{e61e55a3}` (team 200), which agree with each other and with the patch 26.1 notes. The other six configurations in CD-map belong to other modes.

## Minions

### Wave schedule

| Quantity | Value | Source | Confidence |
|---|---|---|---|
| First spawn | 0:30. Before patch 26.1 it was 1:05. | CD-map `InitialSpawnTimeSecs 30`, Min, PN | verbatim-raw |
| Interval between waves | 30 s. 25 s from 14:00. 20 s from 30:00. The 25 s and 20 s are not in the barracks configuration. | CD-map `WaveSpawnIntervalSecs 30`, PN | verbatim-raw for 30 s, verbatim-wiki for 25 s and 20 s |
| Spacing inside a wave | 0.8 s (`0.800000011920929`). The wiki template gives 0.79. Superseded: 0.792 s (wiki). | CD-map `MinionSpawnIntervalSecs` | verbatim-raw |
| Order inside a wave | Super, melee, siege, caster | CD-map, the order of the `units` list (minion types 7, 4, 6, 5). Min lists the same order. | verbatim-raw for the list, summarized for its meaning |
| Melee minions per wave | 3. From 840 s (14:00), 2 and 3 in rotation. From 1,500 s (25:00), always 2. | CD-map, minion type 4 | verbatim-raw |
| Caster minions per wave | 3. From 1,800 s (30:00), 2. | CD-map, minion type 5, PN | verbatim-raw |
| Siege minions per wave | The rotation `[0, 0, 1]`, so one on every third wave from wave 3 (1:30). From 840 s the rotation `[1, 0]`. From 1,500 s one on every wave. Superseded: "every second wave after 14:00", with nothing about 25:00 (wiki). | CD-map, minion type 6, Min, Sie | verbatim-raw |
| Which waves carry a siege minion after 14:00 | 14:25, 15:15, and every second wave after, if the rotation is indexed by the global wave number. That reading reproduces the wiki's sequence "12:00 / 13:30 / 14:25 / 15:15" and agrees with the melee rotation. The data does not say how the index is computed. | CD-map, Min | computed, an inference |
| One fewer melee minion on a siege wave | From 14:00. PN: "When a cannon minion spawns on these waves, one fewer melee minion spawns." | CD-map, PN, Min | verbatim-raw for the time, verbatim-wiki for the wording |
| First siege wave | Wave 3, at 1:30. The Siege minion page's line about the fourth wave is the V25.S1.1 entry, which patch 26.1 reversed (O-26). | CD-map, PN | verbatim-raw |
| Super-minion waves | `SpawnCountPerInhibitorDown [1, 1, 2]` | CD-map | verbatim-raw, outside the mid-lane scope |

### Base stats

Each value is the field of `CharacterRecords/Root` in CD-min, before any upgrade. The team 100 and team 200 records agree. Confidence: verbatim-raw.

| Field | Melee | Caster | Siege |
|---|---|---|---|
| `baseHPModifiable` | 430 | 275 | 750 |
| `baseDamageModifiable` | 11 | 19.5 | 36 |
| `attackSpeedModifiable` | 1.25 | 0.667 | 1.0 |
| `attackRangeModifiable` | 110 | 550 | 300 |
| `baseArmorModifiable` | 0 | 0 | 0 |
| `baseMR` | absent, so 0 | absent, so 0 | absent, so 0 |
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

Superseded: the first collection listed melee HP 465 and AD 11, caster HP 284 and AD 21, siege HP 835 and AD 37.5, as base values (wiki). Those are the values after one upgrade. The patch 26.1 notes give the siege minion a base AD of 39, which neither the raw data nor the wiki explains.

The super minion's Root record: HP 1500, AD 180, armor 100, magic resistance −30, attack speed 0.85, range 170, acquisition range 600, radius 65 (verbatim-raw).

### Growth per upgrade

From the barracks configuration `{147211fb}` in CD-map. Confidence: verbatim-raw. Superseded: the first collection found no per-upgrade increments (unknown).

| Field | Melee (type 4) | Caster (type 5) | Siege (type 6) |
|---|---|---|---|
| `HPUpgrade` | 35 | 9 | 85 |
| `HpMaxBonus` | 1120, so a cap of 1550 | 325, so 600 | 5100, so 5850 |
| `DamageUpgrade` | absent | 1.5 | 1.5 |
| `DamageUpgradeLate` | 3 | 2.5 | 2.5 |
| `DamageMax` | 69, so a cap of 80 | 105.5, so 125 | 90, so 126 |
| `ArmorUpgradeGrowth`, `ArmorMax` | 0.085, 20 | absent | absent |
| `GoldMax` | absent | absent | 90 |

The two shared fields are `UpgradeIntervalSecs 90.0` and `UpgradesBeforeLateGameScaling 5`.

The wiki's formulas give these fields their meaning (verbatim-wiki).

- Melee HP: "430 + 35 per upgrade, capped at (430 + 1120) health". AD: "11 for upgrades 1–5; then + 3 per upgrade, capped at (11 + 69) attack damage". Armor: "0 for upgrades 1–5; then + (0.085*(upgrade-6)/2*(upgrade-5)), capped at 20 armor".
- Caster HP: "275 + 9 per upgrade, capped at (275 + 325) health". AD: "19.5 + 1.5 per upgrade for upgrades 1–5; then + 4 per upgrade, capped at (19.5 + 105.5) attack damage".
- Siege HP: "750 + 85 per upgrade, capped at (750 + 5100) health". AD: "36 + 1.5 per upgrade, capped at (36 + 90) attack damage", with "(+4 instead at wave 15+)". Gold: "50 + 1 every upgrade".

So the late increment adds to the early one: 1.5 + 2.5 = 4 for casters and siege minions, 0 + 3 = 3 for melee minions (computed). The AD step changes once, after upgrade 5. The HP steps never change, and no magic resistance grows. Superseded: the first collection gave melee armor as "0 to 20" (wiki).

**When upgrades happen.** Min: "Starting at 0:30 and every 90 seconds thereafter (regardless of which minion spawn), minions gain an 'upgrade'." On that reading upgrade n comes at 30 + 90 × (n − 1) seconds, and the first wave already has one upgrade. Whether the 0:30 upgrade applies to wave 1 is an inference from the wiki's wording, not a raw value (summarized). The patch notes put the start of the late scaling "at wave 15" (7:30). Five upgrades from 0:30 put it at 8:00, wave 16.

Values at chosen times on that reading (computed):

| Time | Upgrades | Melee HP, AD, armor | Caster HP, AD | Siege HP, AD |
|---|---|---|---|---|
| 0:30 | 1 | 465, 11, 0 | 284, 21 | 835, 37.5 |
| 5:00 | 4 | 570, 11, 0 | 311, 25.5 | 1090, 42 |
| 8:00 | 6 | 640, 14, 0 | 329, 31 | 1260, 47.5 |
| 14:00 | 10 | 780, 26, 0.85 | 365, 47 | 1600, 63.5 |
| 20:00 | 14 | 920, 38, 3.06 | 401, 63 | 1940, 79.5 |

The caps are reached after 32 upgrades (melee HP), 37 (caster HP) and 60 (siege HP), all after 20:00.

### Movement speed

| Quantity | Value | Source | Confidence |
|---|---|---|---|
| Base | 350. PN: "Base Movement Speed: 325 ⇒ 350". | CD-min `baseMoveSpeedModifiable`, PN | verbatim-raw |
| Steps | Four steps of 25, so 375, 400, 425 and 450. Fields: `MoveSpeedIncreaseInitialDelaySecs 600`, `MoveSpeedIncreaseIntervalSecs 300`, `MoveSpeedIncreaseIncrement 25`, `MoveSpeedIncreaseMaxTimes 4`. | CD-map | verbatim-raw |
| Step times | **Conflicting.** Read plainly, the raw fields give 10:00, 15:00, 20:00 and 25:00. They could also mean one interval after the delay, or an offset by the 30 s first spawn. The wiki template says "formula=325, +25 for every 5 minutes after 6:00 and until 26:00", which reads as 11:00 to 26:00 and still says 325, so it predates patch 26.1 at least in part. The page history holds "Now starts upgrading at minute 11:00 instead of 10:00". Every reading keeps 350 until at least 10:00. Superseded: "breakpoints unknown". | CD-map, Min | verbatim-raw for the fields, verbatim-wiki for the template |

### Attacks

From the `basicAttack` of each Root record in CD-min and its `...BasicAttack` spell. Confidence: verbatim-raw unless the row says otherwise.

| Quantity | Melee | Caster | Siege |
|---|---|---|---|
| Windup, `mAttackCastTime` | 0.393 s | 0.47 s | 0.3 s |
| `mAttackTotalTime` | 0.8 s | 1.5 s | 1.0 s |
| Windup share, cast time ÷ total time (computed) | 49.1% | 31.3% | 30.0% |
| Attack period, 1 ÷ attack speed (computed) | 0.8 s | 1.499 s | 1.0 s |
| Missile speed, `missileSpeed` or `mMissileSpec.movementComponent.mSpeed` | 0, no missile | 650 | 1200 |
| Missile movement | none | `FixedSpeedMovement` | `FixedSpeedMovement` |
| Missile behaviours | none | `CastOnMovementComplete`, `DestroyOnMovementComplete` | the same |

Superseded: the first collection had the windups as unknown and the missile speeds as "about 650, about 1200" (recollection).

- **The windup rule.** AS: "The updated way of calculating the windup percent is" attackCastTime ÷ attackTotalTime, and the windup "scales the same as their attack's total time, proportionally to their attack speed" (verbatim-wiki). Lane minions have no bonus attack speed, so the windup is the cast time above.
- **Other attack records.** The caster has a second basic attack with `mAttackProbability 0.5` and the same numbers, an animation variant. A `..._Frenzy` attack with missile speed 1300 belongs to a Swiftplay rule (verbatim-raw).
- **When a melee hit lands.** At the end of the windup, because a melee attack has no missile. That is the general basic-attack rule, not a sentence found for minions (recollection for the wording, verbatim-raw for "no missile").
- **Whether a missile follows its target.** The missile has a fixed speed and casts its effect when its movement completes. It lacks the `mTracksTarget: false` flag that other, non-homing missiles in the map file carry. We read that as a missile that follows its target (summarized).
- **A missile whose target dies in flight.** Not found.
- **A target that dies during the windup.** BA lists windup interruption when the "Attacker or the target dies", and acquisition ends when "the target becomes invalid (e.g. they die or become untargetable)" (verbatim-wiki).
- **How attack range is measured.** Not found. BA says only that a unit moves until its "attack range meets its gameplay radius". The common statement is that range runs from the attacker's edge to the target's edge, so that two units are in range when their centres are at most range + both gameplay radii apart (recollection). The melee attack spell's `castRange` of 73.9 has no documented meaning.

### Target selection

Priority list, from Min, in order (verbatim-wiki):

1. "Enemy champions attacking an allied champion."
2. "Enemy minions attacking an allied champion."
3. "Enemy minions attacking an allied minion."
4. "Enemy turrets attacking an allied minion."
5. "The closest enemy minion."
6. "The closest enemy champion."

The first collection also recorded that "a minion switches only to a higher priority" (wiki). The second collection did not quote that sentence.

Other sentences from Min (verbatim-wiki):

- "In general, valid targets must be within 500 units of the minion in order to be acquired."
- "Allied champions being attacked by an enemy champion may be within 1000 range of the minion" to trigger a call for help.
- "Minions reevaluate their target in between each attack windup every few seconds." No number is given. Superseded: the first collection summarized this as "every few seconds, during the attack windup" (wiki).
- "minions will not stop targeting that champion for a short time afterwards." No number is given.
- "When the minion loses sight of its target, the minion switches to a new target or keeps advancing".
- "Call for Help signals are also ignored while minions are already attacking an enemy turret."
- "Minions will prioritize the closest champion in the case there are multiple sources."
- Patch 26.10 removed a champion attacking a minion as a trigger: "We're removing this action entirely from aggroing minions."
- On the first wave: "Top and bottom lanes' minions are ghosted for 28 seconds, while middle lane minions are ghosted for 18 seconds." and "They will ignore enemy champions until a champion walks much closer to them or until meeting with the enemy wave."
- "Minions respect unit collision as well as player-generated terrain."

The page has no leash rule, no chase duration and no rule for how minions arrange themselves around a target.

| Quantity | Value | Source | Confidence |
|---|---|---|---|
| Acquisition range | 500 for all minions on the wiki. The caster's raw record says 700, and the melee and siege records have no value. | Min, CD-min | verbatim-wiki for 500, verbatim-raw for 700. A conflict. |
| Call for help | A basic attack or a unit-targeted ability on an enemy champion triggers it. Since patch 26.10, a champion attacking a minion does not. | Min | wiki |
| How long minions keep attacking a champion | 2 to 3 s | | recollection |
| Collision | Minions respect unit collision. No spreading rule is documented. | Min | verbatim-wiki, qualitative |

**Constants found in the data, meaning unknown.** These fields sit in every `GameModeConstants` object of CD-map with the same value. The numbers are verbatim-raw. The meanings in the right-hand column are guesses from the field names, not sources. No document explains how the game uses them.

| Field | Value | Guess from the name |
|---|---|---|
| `ai_TargetMaxNumAttackers` | 5 | a limit on how many attackers a targeting score counts per target |
| `ai_TargetDistanceFactorPerAttacker` | 0.8 | a target looks nearer or farther for each unit already attacking it |
| `ai_TargetDistanceFactorPerNeightbor` | 0.6 | the same for neighbours (the field name is spelled this way) |
| `ai_TargetRangeFactor` | 0.7 | a weighting of range in the score |
| `ai_MinionTargetingHeroBoost` | 150 | a distance bonus for champion targets |
| `ar_ClosingAttackRangeModifier` | 300 | unknown |
| `ar_stopattackrangemodifier` | 100 | the extra distance before an attacker gives up a target that moves out of range |
| `mvm_MaxLifetime` | 600 | unknown |
| `wakeUpRange` (melee 450, caster 635) | | the first wave's "walks much closer" rule |
| `firstAcquisitionRange` (melee 1000, caster 900) | | unknown |

Together they suggest that the game scores targets by distance adjusted for how crowded a target is, which would be the spreading rule. That is a guess.

### Damage

| Quantity | Value | Source | Confidence |
|---|---|---|---|
| Minion damage to champions and structures | 60%. Min: "Against champions and structures, minions deal 60% damage." PN: "Minion to turret damage: 55% ⇒ 60%". | Min, PN | verbatim-wiki |
| Siege minion damage to turrets | 84%. Sie: "Siege minions uniquely deal '''84%''' damage against turrets specifically instead." PN: "Cannon minion damage to turrets: 82.5% ⇒ 84%". | Sie, PN | verbatim-wiki |
| Minion-on-minion bonus | Each hit on a lane minion adds a share of the target's current HP: melee 2%, caster 3.5%, siege 5%. Mel (V25.S1.1): "Now deals bonus damage on-hit equal to 2% of target's current health against lane minions." Cas (V26.09): reduced "to 3.5% of target's current health from 4%". Sie (V26.09): "reduced to 5% of target's current health from 6%". Min calls it "bonus physical damage". Whether it applies before or after other modifiers is not found. | Mel, Cas, Sie, Min | verbatim-wiki |
| Reduction between minion types | None found | | not found |
| Turret shot on a minion | A share of the minion's maximum HP: 45% melee, 70% caster, 14% siege, 5% super. Only Tur's patch history for V6.22 gives the figures: "Turret bullets now deal a fixed percent of minion maximum health." The current page has none. Its advice that "Melee minions may sustain two turret attacks, and then one champion attack to last hit" and that "Ranged minions may sustain one champion attack, then one turret attack, then another champion attack to last hit" fits 45% and 70%. Superseded: the first collection listed these as current values (wiki). | Tur | verbatim-wiki, from a 2016 patch line |
| Siege share by turret tier | 14% outer, 11% inner, 8% inhibitor and nexus | | recollection |
| Last-hit grace | Min: "When a minion is below 0.35% of its '''maximum''' health and receives lethal damage from another minion, its health is set to 1." and "This effect does not take place if the damage to the minion would exceed 190." CD-map `GameplayConfig`: `mMinionDeathDelay 0.035`, `mMinionAutoLeeway 0.035`, `mMinionAAHelperLimit 190.0`. The delay is 0.035 s. The 0.35% is how the tool quoted the template `{{fd|0.35}}%`, and nobody has checked it by eye. A threshold that small is under 2 HP for a melee minion. Superseded: "leaves it at 1 HP for 0.066 s" (wiki). | Min, CD-map | verbatim-raw for 0.035 s and 190, verbatim-wiki for 0.35% |
| Siege minion attack speed against turrets | Sie: siege minions "gain 30% bonus attack speed" "while attacking turrets specifically", as a mid-lane rule (quoted in two fragments). The siege record has `baseAttackSpeedBonus 30.0` in its tool data. | Sie, CD-min | verbatim-wiki, verbatim-raw |
| Pushing advantage | Min: "The team with the higher average champion level gains the minion pushing buff." "This buff starts to apply at 3:30." "'''Bonus damage''' = (5% + (5% × ''Turret advantage of the lane'')) × ''Team level advantage''" and "'''Damage reduction''' = 1 + (''Turret advantage of the lane'' × ''Team level advantage'')". The level advantage is capped at 3. The reduction is a flat amount per hit. CD-map: `mvm_StartTime 210.0`, `mvm_PercentDamageToOtherMinionsBase 0.05`, `mvm_PercentDamageToOtherMinionsByTowerAdvantage 0.05`, `mvm_LevelDiffCap 3.0`, `mvm_FlatDRFromOtherMinionsBase 1.0`, `mvm_UpdateInterval 1.0`. | Min, CD-map | verbatim-wiki, verbatim-raw |
| Minion level | Min: "New spawning minions level up based on their team's average champion level, rounded down to integer". | Min | verbatim-wiki |

## Turrets

The turret records in CD-tur, `CharacterRecords/SR_Outer`, `SR_Inner` and `SR_Inhibitor`. Confidence: verbatim-raw.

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

| Quantity | Value | Source | Confidence |
|---|---|---|---|
| HP | Outer 9000 (5000 before patch 26.1) | CD-tur, Tur, PN | verbatim-raw |
| AD growth | Outer: "182 + 12 at 00:30 and every minute after that, capped at 350 at 13:30." Inner: "187 + 16 at 3:00 and every minute after that, capped at 427 at 17:00." PN: "Maximum bonus AD: 192 at 16 minutes ⇒ 168 at 14 minutes". Fourteen steps of 12 make 168, so the cap comes at 13:30, and the patch notes round to 14. Superseded: "182 to 350, rising to 14:00" (wiki). | Tur, PN | verbatim-wiki |
| Armor and magic resistance | PN: "Base resists: 15 ⇒ 60" and "Lose 15 armor/mr per minute starting at minute 11, capped at -60". Whether the first loss is at 11:00 or at 12:00 is not stated. Tur's sentence "Outer turrets decay at 11:00 until 15:00, losing 10 and 15 armor and magic resistance every minute" looks garbled, and the patch notes take precedence. | PN, Tur | verbatim-wiki |
| Attack speed, range, sight | 0.833, 750, 1350. Tur: "Turrets have a sight radius of 1350, a gameplay radius of 88.4, and an attack range of 750." | CD-tur, Tur | verbatim-raw, verbatim-wiki for sight |
| Gameplay radius | 88.4. Not in the first collection. | CD-tur, Tur | verbatim-raw |
| Windup | The record has no cast time, only the offset −0.161. AS: "The original way of calculating the windup percent is" 0.3 + attackOffset, which gives 13.9% of a 1.2005 s attack, 0.167 s. | CD-tur, AS | computed, from an older formula |
| Missile | Speed 1200. Tur: "Their shots travel at a speed of 1200 and are unblockable projectiles." and "Turret attacks, once their windup has completed, cannot be evaded". | CD-tur, Tur | verbatim-raw, verbatim-wiki |
| Ramp on champions | Tur: "The damage dealt by turrets increases by 50% each time they hit a champion, up to 150% bonus damage." "This effect resets 5 seconds after the last shot hits a champion, but it does not reset when switching targets." | Tur | verbatim-wiki |
| Target priority | Tur: "If several targets are in range, the turret chooses its new target by following this priority list": pets, then "Siege Minion or Super Minion", "Melee Minion", "Caster Minion", "Champion". Inside a tier "they will attack the closest and most prioritized enemy". The raw `towerTargetingPriorityBoost` values (super 6, siege 5, melee 2, caster 1) give the same order. Superseded: "siege, then melee, then caster, then champions" (wiki), which lacked pets and super minions. | Tur, CD-min | verbatim-wiki, verbatim-raw for the boosts |
| Keeping a target | Tur: a turret will "continue attacking that unit until it dies, leaves the attack range of the turret, or stops being targetable." | Tur | verbatim-wiki |
| Switch rule | Tur: it switches to a champion "once an enemy champion deals damage to an allied champion who is within 1400 range of a turret." The page says nothing about an attacker that has left the range by then, or about a turret that remembers one (read again on 2026-12-28). | Tur | verbatim-wiki |
| Reinforced Armor | Tur: "Reduces incoming damage by 80%, including true damage, when no enemy minions or Summoned Rift Herald are nearby." | Tur | verbatim-wiki |
| A patch 26.1 change to all turrets | PN, quoted as returned: "Turret plates take 17% less damage from minions and ranged champions ⇒ Turrets take 20% more damage from melee champions". | PN | verbatim-wiki |
| How turret range is measured | Not found. | | not found |
| Plates | 5 plates, 120 gold each. The thresholds sit at 10, 25, 45, 70 and 100% missing HP. Plates are permanent since patch 26.1 (they fell at 14:00 before). Plate gold falls by 10 per minute from 11:00, by at most 40. | Tur, PN | wiki |
| Destruction gold | 0 local, 50 global, 300 more for the first turret of the game. The raw global gold is 50 outer, 25 inner and inhibitor. | Tur, PN, CD-tur | wiki, verbatim-raw for the global gold |
| Champion basic attacks on turrets | 100% AD plus 60% AP | Tur, BA | wiki |
| Deeper turrets | Invulnerable while a turret in front of them stands | Tur | wiki |

Season-specific turret systems exist that V2 excludes (see design.md §11): Bulwark stacks, Crystalline Overgrowth, and the backdoor reduction.

## Lane geometry

All coordinates are (x, z) on the map, from the translation row of each object's `transform` in CD-geo, chunk `Maps/MapGeometry/Map11/Chunks/SRS_Structures`. The mid lane is `"lane": 1`. Team 100 (Order, blue) is at the bottom left. Confidence: verbatim-raw.

| Object | Record | Order | Chaos |
|---|---|---|---|
| Outer turret | `Characters/Turret/CharacterRecords/SR_Outer` | (5846, 6396) | (8955, 8510) |
| Inner turret | `.../SR_Inner` | (5048, 4812) | (9767, 10113) |
| Inhibitor turret | `.../SR_Inhibitor` | (3651, 3696) | (11134, 11207) |
| Inhibitor | `Characters/Inhibitor/CharacterRecords/SR_Order`, `SR_Chaos` | (3210.6, 3217.5) | (11593.6, 11669.6) |
| Nexus turrets | `.../SR_Nexus` | (1748, 2270), (2177, 1807) | (13052, 12612), (12611, 13084) |
| Nexus | `Characters/Nexus/CharacterRecords/Root` | (1550.7, 1660.3) | (13243, 13235) |
| Mid barracks, where minions spawn | `BarracksGeComponentDef "lane": 1` | (2008, 2079) | (12776, 12784) |
| Fountain turret | `SRUAP_Turret_Order5`, `SRUAP_MageCrystal` | (105, 134) | (14576, 14693) |

The champions' spawn platform was not found as an object. The fountain turrets stand in for the fountain.

`MinionPath_Mid` starts at (2952, 3474) and has 15 waypoints. In map coordinates: (2952, 3474), (3856, 4170), (4874, 5141), (5375, 5589), (5823, 5928), (6270, 6366), (6764, 6864), (7408, 7405), (8079, 8022), (8618, 8647), (9149, 9105), (9625, 9543), (10193, 10035), (10822, 10646), (11808, 11479). Only the Order barracks carry a `LinkedPath`. That Chaos minions walk the same path in reverse is assumed in the record.

Distances (computed):

| Quantity | Value |
|---|---|
| Outer turret to outer turret, straight | 3759.6 |
| Outer turret to inner turret | 1773.7 (Order), 1796.9 (Chaos) |
| Inner turret to inhibitor turret | 1788.0 (Order), 1750.9 (Chaos) |
| Barracks to own inhibitor turret | 2305.2 (Order), 2276.6 (Chaos) |
| Barracks to own outer turret, straight | 5776.4 (Order), 5733.0 (Chaos) |
| Barracks to barracks, straight | 15183.8 |
| Barracks to the midpoint between the outer turrets, (7400.5, 7453), straight | 7613.1 (Order), 7570.7 (Chaos) |
| Nexus to nexus | 16452.5 |
| Length of `MinionPath_Mid` | 11954.1 |
| Barracks to the nearer end of the path | 1684.4 (Order), 1624.8 (Chaos) |
| Barracks to barracks along the path | 15263.3. Half is 7631.6. |
| Outer turrets projected on the path | at 4125.6 and 7852.6, 3727.0 apart |
| Turret distance from the path's line | outer 318 and 324, inner 358 and 338, inhibitor turret 250 and 227 |

| Quantity | Value | Source | Confidence |
|---|---|---|---|
| Mid outer turret to mid outer turret | 3759.6 straight, 3727.0 along the path. Superseded: about 3,760 (recollection), now confirmed. | CD-geo | computed |
| Outer turret to inner turret | 1773.7 and 1796.9. Superseded: about 1,770 (recollection), now confirmed. | CD-geo | computed |
| Lane width | Not found in the second collection. The turrets stand 320 to 360 from the path's centre line, which bounds the half-width on the turret side. The first collection found "about 1000" on a page flagged as outdated. | W`Lanes`, CD-geo | wiki, flagged outdated |
| Fountain to fountain | About 20,500 along the diagonal | W`Summoner%27s_Rift` | wiki |
| Time for the first waves to meet | No source gives a game-clock time. At 350 per second each lead minion covers about 7,630 in 21.8 s, so centres would meet near 0:51.8, and melee minions stop earlier, at acquisition or attack range. The first attacks should start near 0:51. The mid wave's 18 s of ghosting ends at 0:48, before the meeting. Superseded: about 24 to 25 s after spawn (recollection). | CD-geo, Min | computed |

The owner's stopwatch check of the first meeting is still open.

## Experience and gold

| Quantity | Value | Source | Confidence |
|---|---|---|---|
| Minion XP range | 1500 on the wiki and in the barracks configuration (`ExpRadius 1500.0`). Each minion's record has `experienceRadius 1400`. A conflict. | XP, CD-map, CD-min | wiki, verbatim-raw for both raw values |
| XP to the next level | 280 for level 2, then 100 more per level, up to 1880 for level 18 | XP | wiki |
| Champion kill XP | 42 to 990 by victim level. Level 1 gives 42 and level 2 gives 114 (Dot Esports, patch 13.4). Read again on 2026-12-28: the wiki page has no table by level, so V2's values for levels 3 to 17 are recalled. | XP | range wiki, levels 3 to 17 recollection |
| Level difference | 20% less or more per full decimal level beyond the first, "from 0% at 1.0 level of difference". At most 60% less. No cap is stated for more. | XP | wiki |
| Who gets it | Enemy champions within 1600 of the death, executions included. "Scoring a kill or assist on the champion guarantees earning the experience share regardless of range or death status." A champion that died in the last 10 s also counts, which V2 leaves out. | XP | wiki |
| Kill credit | A champion that damaged the victim within the last 15 s. An older revision said 13 s. | W`Kill` | wiki |
| Minion catch-up XP | A champion more than one level below the minion level gains bonus minion XP, up to +240% at six levels below. Active once enemy minions are level 6. | XP | wiki |
| Starting gold | 500 | Gold | wiki |
| Passive gold | 20.4 per 10 s from 1:05 | Gold, PN | wiki |
| Kill gold | 300 at levels 1 to 6, then 10 more per level, 420 at 18 | Bty | wiki |
| First blood | 100 more | Bty, PN | wiki |
| Bounties | Farm and kill leads add a bounty to the leader | Bty | wiki |
| Minion gold | Melee 20, caster 14, siege 49 in the minion records (`goldGivenOnDeath`). Sie: "50 + 1 every upgrade", with `GoldMax 90` in the barracks configuration. | CD-min, CD-map, Sie | verbatim-raw, verbatim-wiki |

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
| Q's rank by level | Ranks at levels 1, 4, 5, 7, 9, our reading of the skill order below with W at 2 and E at 3 | the row below | assumed |
| Skill order | Q first, then W, then E. R at levels 6, 11, 16. | third-party guide | one source |

## Items

The eight items of mechanics version 6 were read again for patch 26.23 on 2026-12-28, through a summarizing tool and not by eye.

Builds change by patch, and the sources we read disagree on the first item.

| Item | Cost | Stats | Confidence |
|---|---|---|---|
| Doran's Ring | 400 | 18 AP, 90 HP, 5 mana per 5 s, more mana after hitting a champion, +5 damage to minions on hit. One per champion. | wiki |
| Amplifying Tome, Sapphire Crystal, Ruby Crystal | 400, 300, 400 | 20 AP, 300 mana, 150 HP | wiki |
| Lost Chapter | 1200 | 40 AP, 10 ability haste, 300 mana, mana at a level-up. From Tome, Sapphire Crystal and Glowing Mote. | wiki |
| Luden's Echo | 2750 | 100 AP, 10 ability haste, 600 mana, a damage proc. From Lost Chapter and Hextech Alternator. | wiki |
| Boots, Sorcerer's Shoes | 300, 1100 | +25 and +45 movement speed, 12 magic penetration | wiki |
| Needlessly Large Rod | 1200 | 65 AP | wiki |
| Shadowflame | 3200 | 110 AP, 15 magic penetration | wiki |
| Health Potion | 50 | 120 HP over 15 s | wiki |
| Places for items | 6 | | wiki |
| Ability haste | Cooldown × 100 / (100 + haste) | | wiki |

## Combat formulas

| Quantity | Value | Source | Confidence |
|---|---|---|---|
| Mitigation | Damage × 100 / (100 + R) for resistance R ≥ 0 | Arm | wiki |
| Attack time | 1 / (base + ratio × bonus) | AS | wiki |
| Windup | Windup share × attack time. A new command cancels a windup. A fired basic attack always lands. The windup share is cast time ÷ total time in the current rule, and 0.3 + the attack offset in the older one (see Turrets). | AS, BA | wiki, verbatim-wiki for the two rules |
| Sight | Champions and turrets 1350, lane minions 1200 | Sight | wiki |

## Open items

1. **Check by eye.** Every value labelled wiki or verbatim-wiki came through a summarizing tool. Check each against the page and record the page's revision date (review H0). The 0.35% of the last-hit grace and the turret shot shares matter most.
2. **Check in the game.** These need the owner in practice mode, with a stopwatch or the HP bar:
   - the first melee minion's HP at 0:30 (465 or 430), which settles whether wave 1 has an upgrade;
   - the time of the first meeting in mid (computed near 0:51);
   - the minion movement-speed step times (10:00 or 11:00 first);
   - the first late-scaling upgrade (7:30 or 8:00);
   - whether the 25 s interval starts with the wave after 14:00 (14:25).
3. **Not found in any source read so far.**
   - The target re-evaluation interval ("every few seconds").
   - How long minions keep attacking a champion after a call for help ("a short time").
   - A leash or chase distance.
   - The targeting score and any spreading rule. The `ai_Target*` constants are the only lead.
   - Which radius unit-to-unit collision uses, the pathfinding radius or the gameplay radius.
   - How attack range is measured, for minions and for turrets.
   - Whether a minion's missile in flight disappears when its target dies.
   - The turret shot share on minions for the current patch, and by turret tier.
   - The turret windup on the current patch.
   - When the minion-on-minion bonus applies relative to other modifiers.
   - The lane width, and the fountain platform's position.
   - The siege base AD of 39 in the patch 26.1 notes.
4. **Champion values.** Syndra's W grab range and E stun-line width are still open.
5. **Patch.** The wiki pages describe 26.23 and the raw data is 26.24. The patch pin is decision D-14, and decision D-60 records how the 26.24 files are used.
