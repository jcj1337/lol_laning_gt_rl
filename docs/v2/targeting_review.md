# V2 minion targeting review

Status: review note, 2026-12-15. It compares the engine's minion target selection at stage S2 with what is publicly
known about League of Legends near patch 26.24. It decides nothing and changes nothing. It ends in research questions
for [decisions.md](decisions.md).

Calibration may rest only on low-level measurements of the reference game ([design.md](design.md) §3). So this page
lists differences, hypotheses and measurements. It does not propose a value or a rule.

## Sources and labels

| Key | Source | How it was read |
|---|---|---|
| R16 | Riot Reinboom, "Minion AI Rules Documentation", Developer Corner board, 2016-08-25. Archive: `https://archive.runeterra.net/na/developer-corner/qRHotV9k`. Mirror of the post body: `https://gist.github.com/LiamKarlMitchell/1274ea5bcf3e634aa31449f1c98b9cfb` | Both downloaded on 2026-12-15 and read as text. The author's replies were taken from the archive page's embedded comment data. |
| Min | `https://wiki.leagueoflegends.com/en-us/Minion?action=raw` | Through a fetch tool that returns short quotes. Direct download is refused (HTTP 403), so nobody read the wikitext by eye. |
| CD | The Community Dragon files of [reference_mechanics.md](reference_mechanics.md) | Not read again. Values are those of `artifacts/v2/s2/reference_research_2026-12-14.md`. |

Not reached or not useful: `https://www.nerfplz.com/2026/10/minions-in-lol-10-rules-wave-plays-by.html` returned
HTTP 403. The LeagueSandbox fan server's `LaneMinion.cs` on GitHub opened, but it holds no targeting logic, and we did
not find its AI script. A Scribd copy of R16 and a Reddit thread appeared in searches and were not opened. Web searches
for the names of the `ai_Target*` and `ar_*` constants returned no page that contains them.

Labels used below:

- **documented**: a source we opened says it. R16 is ten years old, so its rows read "documented (2016)". The wiki
  describes patch 26.23.
- **inferred**: our reading of a source, of a field name, or of two sources together.
- **unknown**: we looked and found nothing.

## What the engine does today

From `v2/engine/core/targeting.cpp`, `movement.cpp` and D-65, D-66, D-68.

| Topic | Engine at S2 |
|---|---|
| Ranks, best first | An enemy minion that has begun an attack on an allied minion. An enemy tower attacking an allied minion. Any enemy minion. An exposed enemy tower. |
| Within a rank | The smallest straight-line distance wins. An exact tie goes to the lower serial. |
| Crowding | Not read. A minion does not know how many allies already attack a target. |
| Search range | 500 between centres for melee and siege minions, 700 for casters. |
| "Attacking an ally" | Read from state: the candidate has begun a windup on a minion that is still alive. No signal is sent and none is heard. The attacked ally may be anywhere. |
| Keeping a target | Until the target dies. Distance and time do not matter: there is no leash and no give-up rule. |
| Looking for a better one | Every 3 s (`retarget_interval`, assumed), only between attacks, and only for a strictly higher rank. |
| After the target dies | A new search in the same tick. A windup in progress is cancelled and its timer is given back. |
| First wave | The same rules as every other wave. |
| Collision | Pushes minions apart. It never changes a target. |
| Randomness | None. |

Each minion picks the nearest enemy from where it stands. Three casters stand close together, so they usually pick the
same enemy. That is the "focused fire" of [wave_results.md](wave_results.md). The rule does not force it: two casters
far apart in y can have different nearest enemies.

## What the reference is documented to do

| # | Statement | Source | Label |
|---|---|---|---|
| 1 | Priority, in order: "Enemy champions attacking an allied champion." Enemy minions attacking an allied champion. "Enemy minions attacking an allied minion." "Enemy turrets attacking an allied minion." "The closest enemy minion." "The closest enemy champion." | Min | documented |
| 2 | "Once a minion has chosen a target, it only switches to a new target if that new target has a higher priority." "The minion cannot acquire a new target that has the same priority as their current target". | Min | documented |
| 3 | "Minions reevaluate their target in between each attack windup every few seconds." No number. | Min | documented |
| 4 | "Every **0.25 seconds**, each minion will go down a checklist of options until it finds a valid one to do." The second item is "Continue attacking (or moving towards) their current target if that target is still valid." A new search comes only after it. | R16 | documented (2016) |
| 5 | Events between sweeps cause an immediate re-evaluation: crowd control, a call for help, a collision ("Minions that end up overlapping other minions will reevaluate their behavior immediately"), and the target's death. | R16 | documented (2016) |
| 6 | Call for help: "Minions 'hear' signals from nearby minions and champions being attacked (even by other minions). This causes them to recalculate their current target and prioritize the attacker that caused the Call for Help." | R16 | documented (2016) |
| 7 | "A unit doesn't hear its own call for help. Only those minions around it do. CFH tends to make things difficult to predict." | R16, author's reply | documented (2016) |
| 8 | "Minions like to reevaluate their current target for potential better targets a lot. This is why their behavior feels erratic. This is primarily caused by Call for Help and Collision." | R16 | documented (2016) |
| 9 | Among several valid targets: "prioritize based on 'how hard is it for me to path there?'" The wiki says "closest". | R16, Min | documented, and the two differ |
| 10 | Giving up: "If they have failed to attack their target for 4 seconds, they temporarily ignore them instead." | R16 | documented (2016) |
| 11 | "When the minion loses sight of its target, the minion switches to a new target or keeps advancing". | Min | documented |
| 12 | No general leash: "there is nothing to actually keep a minion from following an enemy [...] as long as it keeps its target." Since 2016 a lane minion that leaves the lane region (into the jungle, the river or the base perimeter) drops all targets. | R16 | documented (2016) |
| 13 | "In general, valid targets must be within 500 units of the minion in order to be acquired." The caster's data record says 700. | Min, CD | documented, and the two differ |
| 14 | First wave: "The first minion wave prioritizes targets with fewer allies already targeting that enemy." Wiki: "When the waves meet, minions will spread out their attacks on the three enemy melee minions regardless of distance." | R16, Min | documented |
| 15 | First wave, other rules: it ignores caster minions in its first search for 0.25 s. It ignores allied collision before the first turret. After a call for help or a collision it "will refuse to sweep its behavior again", and stays on its target until that target dies. | R16 | documented (2016) |
| 16 | First wave ranges: minions "spawn in an **asleep** state" until an enemy enters the wake-up range, which "is smaller than the acquisition range". On waking they search the first acquisition range, which "is larger than the normal acquisition range". | R16 | documented (2016) |
| 17 | The first-wave rules end for a minion when its target dies, or when a champion is involved. Later waves use "the default acquisition range" always. | R16 | documented (2016) |
| 18 | Why the spreading rule is not used for every wave, in the author's words: "Pushes become slower since distribution of fire is way less optimal a kill method than focusing. This includes setting up slow pushes." Large waves under that rule "lock to a line fire pattern" and form "massive minion walls". | R16, author's reply | documented (2016) |

What follows from these rows:

- **Later waves do not spread their fire on purpose.** Rows 14, 17 and 18 say that counting attackers per target is a
  first-wave rule, and that the developers chose not to apply it to large waves. Inferred, and from 2016.
- **That does not mean later waves focus one minion.** No source says which enemy the three casters of a later wave
  shoot. Rows 5 to 9 describe frequent, event-driven switching that the author calls erratic. Unknown.
- **Two data fields now have a documented meaning.** `wakeUpRange` (melee 450, caster 635) and `firstAcquisitionRange`
  (melee 1000, caster 900) match row 16 by name and by size order. The dossier lists the second as unknown. Inferred.
- **The `ai_Target*` constants of O-29 stay unexplained.** No page we found names them. They may hold the first-wave
  rule of row 14, the path score of row 9, a general crowd score, or nothing in use. Unknown.
- **`ar_stopattackrangemodifier` (100) and `ar_ClosingAttackRangeModifier` (300) stay unexplained.** Unknown.
- **Row 1 and row 6 may be one rule seen twice.** The wiki's "attacking an allied minion" rank may be the state a call
  for help leaves behind. Whether rank 3 exists without a heard signal is unknown.

## Where the two may differ

Every outcome in the last column is a hypothesis about the reference game or about the engine. None is a finding, and
none is a reason to change a value.

| # | Topic | Engine | Reference | Label of the reference side | Laning outcome it could change (hypothesis) |
|---|---|---|---|---|---|
| G1 | Fire of later waves | Nearest enemy, so mostly one target | Not deliberately spread. Actual pattern not stated. | inferred, unknown | Focused fire kills the first minion sooner than spread fire. The side with more minions then gains faster, and waves push faster. H-1b ("a surplus reaches the tower") rests on this. |
| G2 | First wave | Same as later waves | Spreads over the three melee minions, with special ranges and no re-evaluation | documented | The first deaths come later and closer together in the reference. The time and place of the second wave's arrival at the fight could move, and with them the lane state at about 1:30. |
| G3 | When a minion switches | A poll every 3 s between attacks | A 0.25 s sweep that keeps a valid target, plus switches on call for help and on collision | documented (2016) | More frequent switching moves damage off a half-dead minion. Minions die later and less predictably. The sweep in `artifacts/v2/s2/sweep.md` already shows that the interval changes return times in the engine. |
| G4 | What "attacking an ally" means | A state, visible at any distance inside the search range, whoever the victim is | A signal heard by units near the victim. The hearing distance between minions is not stated. | documented (2016), unknown | A minion far from the victim would not switch in the reference. Fire could split between a front group and a rear group. |
| G5 | Tie-break inside a rank | Straight-line distance | "Closest" (wiki) or path difficulty (2016) | documented, and they differ | A blocked melee minion could pick a reachable enemy instead of the nearest one. That changes how many melee minions attack at once in a crowded fight. |
| G6 | Giving up a target | Never | After 4 s without an attack, the target is ignored for a time | documented (2016) | A minion stuck behind allies would take another target instead of waiting. Idle time in large waves would fall. |
| G7 | Leash and chasing | None | None in general. Targets drop on leaving the lane region or on losing sight. | documented | For minion against minion, probably none, since minions do not retreat. With champions (S3) it decides how far a wave can be pulled. |
| G8 | Search range | 500, casters 700 | 500 (wiki), caster record 700, special first-wave ranges | documented, and they differ | Where casters stop and begin to fire, so how far apart the two caster lines stand and which minions they can reach. |
| G9 | Collision and targeting | Separate | An overlap triggers a re-evaluation | documented (2016) | In dense waves minions switch more often in the reference. Same direction as G3. |
| G10 | Jitter | None | The author calls the result "very unpredictable" and the first-wave rules exist to make deaths "almost mirrored" | documented (2016) | The engine's exact mirror in `neutral` may be rarer in the reference after the first wave. This is the determinism caveat of the wave results. |
| G11 | Interleaving fronts | Fronts cross by 600 to 770 units (audit M-5) | Not described | unknown | If the reference fronts stay apart, the engine's fights have more minions in range of each other than the reference does. |

Points where the two agree, as far as the sources go: the order of the four ranks that S2 has, the rule that a minion
switches only to a strictly higher rank, a new search when the target dies, and the absence of a distance leash.

## Measurements that would settle each uncertainty

All in the practice tool, mid lane, patch noted. Keep the champion out of the fight and at least 1,000 units from every
minion, with no attack and no ability used. Record the screen and step through the recording. Repeat each count on at
least five waves, because the reference is not deterministic.

| # | Settles | What to set up | What to count |
|---|---|---|---|
| T1 | G1 | Let waves 2, 4 and 5 meet untouched (no siege minion). | For each of the first ten caster volleys of one team: how many different enemy minions the three missiles hit (1, 2 or 3). Also the kind and time of each death in the first 15 s. |
| T2 | G1 | The same on waves 3 and 6, which carry a siege minion. | The same counts, and which enemy the siege minion shoots. |
| T3 | G2 | Let wave 1 meet untouched. | Which enemy each melee minion attacks first. The times of the three melee deaths on each side. Whether the two sides lose minions in the same order. |
| T4 | G3, G9 | Follow one melee minion and one caster through a fight of wave 2 or later. | Each change of target while the old target is still alive: the time, the time since that minion's last attack, and whether the minion overlapped an ally just before. Zero changes over five waves is also an answer. |
| T5 | G4 | In the same recordings, mark the first hit of the fight. | Which minions change target within 0.5 s of that hit, and their distance from the minion that was hit. Use the caster's attack range (550) as the ruler. |
| T6 | G5, G6 | Find a fight where two waves of one side have joined, so that melee minions queue behind others. Untouched lanes produce these once one side gains a surplus. | For each melee minion that cannot reach its target: how long it waits, and whether it changes target near 4 s. |
| T7 | G8 | Wave 2 or later, at the first contact. | The distance between a caster and the nearest enemy at the frame where the caster leaves its marching line, and at the frame of its first shot. The same for a melee minion. Rulers: tower range, caster attack range. |
| T8 | G11 | Any untouched fight, at 20 s and 40 s after first contact. | How many minions of each team stand behind the foremost enemy minion, and the largest such overlap in units. |
| T9 | G10 | Ten untouched games to 3:00. | The number of minions alive on each side when wave 2 reaches the fight, and which side's tower is reached first, if any. |
| T10 | G7 | For S3, not S2: a second champion or a bot in a custom game. Draw minion aggro, then walk away along the lane. | The distance and time at which each minion turns back. Whether stepping out of the lane region ends it at once. |

T1 is the measurement O-29 asks for. T3 and T9 need no judgement by eye beyond counting deaths.

## Research questions for decisions.md

Suggested ids, to be added by the owner or in a later session. O-35 refines O-29 and does not replace it.

| Id | Question | Measurement | Who decides, when |
|---|---|---|---|
| O-35 | In waves after the first, how many different enemy minions do the three casters of one wave hit per volley on the current patch? | T1, T2 | Owner, H2 |
| O-36 | Does the first wave still follow its documented special rules (attacks spread over the three melee minions, the wake-up and first acquisition ranges, no re-evaluation), and does V2 need a first-wave rule set to reproduce the first deaths? | T3 | Owner, H2 |
| O-37 | What do `ai_TargetMaxNumAttackers`, `ai_TargetDistanceFactorPerAttacker`, `ai_TargetDistanceFactorPerNeightbor` and `ai_TargetRangeFactor` do: the first-wave rule, a path or crowd score for all waves, or nothing in use? No source explains them. | T1 against T3 gives indirect evidence only | Owner, H2 |
| O-38 | When does a minion with a live target change it: on a timer, on a heard call for help, on a collision, or never? How often per fight? | T4 | Owner, H2 |
| O-39 | Does a minion attacking a minion still raise a call for help on the current patch, and from how far is it heard? Patch 26.10 removed one trigger, so the 2016 text may be out of date. | T5 | Owner, H2 |
| O-40 | Among enemies of equal rank, does a minion take the nearest in a straight line or the easiest to walk to? | T6 | Owner, H2 |
| O-41 | Does a minion give up a target it has not attacked for about 4 s? | T6 | Owner, H2 |
| O-42 | What is the search range of later waves for each minion kind: 500 for all, or 700 for casters? | T7 | Owner, H2 |
| O-43 | Do the two fronts of an untouched fight cross each other, and by how much? | T8 | Owner, H2 |
| O-44 | How often does an untouched reference lane stay even through the second and third waves? | T9 | Owner, H2 |
| O-45 | With champions: how far and how long do minions follow a champion, and what ends it (distance, time, lost sight, leaving the lane region)? What are `ar_stopattackrangemodifier` and `ar_ClosingAttackRangeModifier`? | T10 | Owner, S3 |

## Limits of this review

- R16 is from 2016. Riot has changed minions since, for example the call-for-help trigger removed in patch 26.10. A
  2016 rule is a lead for a measurement, not a value.
- The wiki was read through a tool that can misquote. Its sentences match the 2026-12-14 collection where both have
  them.
- We ran no engine code and read no game file for this page.
- Nothing here has been checked against the reference game by eye. Every measurement above is still to be taken.
