# S3 closeout: what we checked before building on it

Status: written 2026-12-27, before any learning ran on the S3 engine. It changes no rule and no ruleset value. Every decision it lists stays with the owner.

The owner asked for five things before the learning interface is built on stage S3: fix the Windows failure in continuous integration, bring the documents in line with the repository, investigate the caster rule of O-53, find out why hypothesis H-2 failed, and look for other rules a learning agent could exploit. This page reports each. The scripts that print every number are in `v2/studies/s3_closeout/`. Run one from the repository root with `source v2/env.sh` and then `"$LANESIM_PY" v2/studies/s3_closeout/<name>.py`. Each takes under a minute.

How to read the labels: **measured** means a script in that folder prints the number. **Read from code** means a file and line show it. **Inferred** means we reasoned to it and did not run it. Nothing here has been compared with the reference game.

## 1. Continuous integration on Windows

The third run of the V2 workflow, on the commit that holds S3, passed its Linux job and the Microsoft compiler on Windows. It failed in the step that unpacks the pinned Clang:

```text
tar: Cannot connect to D: resolve failed
```

`RUNNER_TEMP` is a Windows path such as `D:\a\_temp`. GNU `tar` in Git Bash reads a colon in a file name as "host:file", so it tried to reach a host named `D`. We reproduced this on the reference machine with a small archive (exit code 128, the same message). `tar --force-local` is not enough, because the `-C` folder is then misread too. The step now converts the path with `cygpath -u` before it calls `curl` and `tar`, which extracts correctly in the same reproduction.

The Clang build and the cross-system replay check after that step have still never run in continuous integration. The first push of this branch is their first run.

## 2. Documents that no longer matched the repository

| Document said | The repository shows |
|---|---|
| S3 is uncommitted on the local branch `v2/s3` (handoff, roadmap, CLAUDE.md) | S3 is committed and pushed on `main` in the two commits named "s2 closeout" (`c11e0282`, `8af87edf`). The branches `v2/s3` and `main` point at the same commit. |
| "Continuous integration has not run on any of this" | It ran on 2026-12-15 on that commit. Linux passed. Windows failed as in §1. |
| "The GCC fix has not run in continuous integration" | It ran and passed in the same run. |
| "The order of prediction and measurement rests on hashes in an uncommitted tree" | The tree is committed, but S3's predictions and results entered `main` in one commit. The order still rests on `artifacts/v2/s3/predictions_hash.txt` and cannot be shown from the history. |
| The tags `v1-final`, `v2-s1`, `v2-s2` are waiting | No tag exists yet. They are still with the owner. |

The roadmap, the handoff and CLAUDE.md are corrected. The dated records in decisions.md keep their wording, because they describe what was true on their date.

## 3. O-53: minions that cannot hit a walking champion

### What the engine does (read from code)

- A minion's target is "gone" when a champion target is farther than the minion's acquisition range, measured between centres (`v2/engine/core/targeting.cpp:60-65`).
- That check runs on every tick, in the middle of a windup too. A windup in progress is then cancelled and the attack timer is put back (`targeting.cpp:148-149`, `164-172`). The rule "never switch in the middle of an attack" covers only a switch to a better target.
- A windup starts only inside attack range. One that reaches its end hits or launches with no further range check, and a launched missile follows its target until it lands (`v2/engine/core/combat.cpp:150-178`, `316-337`).

So a champion escapes an attack when it can leave the acquisition range before the windup ends.

| Kind | Reach on a champion | Acquisition range | Margin | Windup | Can a walking champion escape? |
|---|---|---|---|---|---|
| Melee | 223 | 500 | 277, 26 ticks of walking | 12 ticks | Never |
| Caster | 663 | 700 | 37, 4 ticks | 15 ticks | From within about 150 of the edge |
| Siege | 430 | 500 | 70, 7 ticks | 9 ticks | From within about 30 of the edge |

### What it costs and what it gives (measured)

`o53_lone_minion.py`, one minion against one champion at level 1:

| Champion's behaviour | Melee hits | Caster hits | Siege hits |
|---|---|---|---|
| Stands for 10 s | 13 | 7 | 10 |
| Walks away for 20 s from the edge of reach | 3 | 0, with 9 windups cancelled | 0, with 5 cancelled |
| Walks away for 20 s from 100 units inside | 4 | 1 | 1 |
| Steps in and out on a fixed rhythm for 20 s | 25 | 13 to 14 | 19 to 20 |
| Steps away only while the minion winds up, 20 s | 25 | 0, with 84 to 86 cancelled | 0 from the edge, 20 from 100 inside |

A blind rhythm does not dodge anything. A champion that reacts to the windup takes no caster damage for 20 s, and it leads the caster 2,800 units down the lane while doing so.

`o53_wave_trade.py`, two mirrored waves of three melee and three caster minions, one attack on the enemy champion beside its wave, read after 10 s:

| Policy | Damage dealt | Damage taken | Enemy minion attacks on our minions |
|---|---|---|---|
| No attack | 0 | 0 | 54 |
| One attack, then stand | 43.2 | 114.3 | 36 |
| One attack, then walk away | 43.2 | 15.8, none from casters | 34 |
| Begin an attack, cancel it, walk away | 0 | 5.3 | 44 |

Two consequences matter for learning.

- **Harass is cheap, not free.** Walking away after one attack cuts the price from 114.3 HP to 15.8.
- **A cancelled attack moves the wave.** It costs 5.3 HP and no attack timer, and it takes 10 of 54 enemy minion attacks off our wave in 10 s. Repeating "attack, walk, return when dropped" for 20 s left our side with 6 minions against 1 for 128 HP. Standing and trading reached the same wave for 503 HP. The swing comes from the call for help. O-53 sets its price.

A second effect appeared in one geometry and belongs to O-49, not O-53: with the champions 450 units to the side of the waves, only one enemy melee minion had the attacker inside its own acquisition range, and 20 s of trading dealt 561 damage for 21.1 taken.

These are single positions at level 1 against an opponent that does not fight back. Read the sizes as examples.

### What the reference does

Only what our documents already hold: the 2016 developer post describes no leash and a minion that gives up after 4 s without an attack (targeting_review.md rows 10 and 12). The wiki lists a windup as interrupted when the attacker or the target dies, and says a fired basic attack always lands (reference_mechanics.md). The game data has `ar_stopattackrangemodifier` 100, which we recorded as the extra distance before an attacker gives up. Measurement T10 has not been taken.

### Candidate rules (none built, effects inferred)

| | Rule | Change in the engine | Expected effect |
|---|---|---|---|
| A | A windup that has begun completes. The range check applies only between attacks. | One condition in `select_for_minion`. No new value, no new state. | Every caster or siege windup on a walking champion lands. The reactive dodge stops working. |
| B | A leash: drop the target at the acquisition range plus a margin, 100 from the game data. | One new ruleset value, `assumed`. | A siege minion can no longer be escaped. A caster can, just, from the edge. |
| C | The 2016 rule: no distance leash, give up after 4 s without an attack. | A timer per minion in the state, and an "ignore" time nobody documents. | Minions follow anywhere. Walking no longer avoids damage, and leading minions away gets longer. |

Each one changes the mechanics version, two tests of `test_champions.cpp`, the golden digest, and the lane book. C also changes the state's size and every digest.

Rule A is the cheapest provisional default: it is what minions already do against minion targets, and it matches the one interruption rule our sources document. **We have not applied it.** Which rule the reference follows is a question about the real game, and it is the owner's.

## 4. H-2: why the last-hitter did not hold the wave

H-2 said a controller that only last-hits and positions itself holds the fight outside its own tower's range for at least 90 s. It failed at 14 s and 11 s. The question was whether the mechanics, the controller or the scenario caused that.

**The mechanics allow a hold. The controller, the scenario and the measure together caused the recorded failure.**

### Reproduction (measured, `h2_reproduce.py`)

The four numbers on record come back: 14 s and 11 s with the last-hitter, 46 s and 10 s with no champion.

### Other controllers on the same starts (measured, `h2_experiments.py`, 300 s)

Two measures are shown, because they disagree. **Entered** is the lane book's measure, the one H-2 was recorded with: the first second at which the enemy front is inside the tower's reach. **Left** is our addition: the first second at which the enemy front is pushed out past x = −400 or the enemy has no minion on our half. A wave that is pushed away has not been held either, so **held** is the earlier of the two.

| Start | Controller | Entered | Left | Held | HP lost in 90 s |
|---|---|---|---|---|---|
| One extra enemy caster | No champion | 46 s | 73 s | 46 s | 0 |
| | The built-in last-hitter | 14 s | 27 s | 14 s | 45 |
| | Stand at x = −1,280 and last-hit | 217 s | 58 s | 58 s | 136 |
| | Stand, last-hit, and thin the enemy to our count | 218 s | 76 s | 76 s | 0 |
| Three extra enemy casters | No champion | 10 s | 57 s | 10 s | 0 |
| | The built-in last-hitter | 11 s | 72 s | 11 s | 0 |
| | Stand at x = −1,280 and last-hit only | 65 s | 146 s | 65 s | 733 |
| | Stand at x = −1,280, last-hit and thin | 165 s | 232 s | 165 s | 481 |
| | The same at x = −1,300 | **221 s** | 280 s | **221 s** | 121 |

The controller that held for 221 s stands still about 170 units inside its own tower's reach, last-hits, and attacks enemy minions at any HP while they outnumber ours. It issues only Move, Attack and Stop. When our melee minions die, the enemy melee minions take the champion as their target and stop 223 units short of it, which is outside the tower's reach. In that run the enemy count cycled between 3 and 9 with the 30 s wave period.

### The three causes

1. **The controller.** The built-in last-hitter stands 250 behind its leading minion (`v2/engine/bots/bots.cpp:48-60`). When the melee line dies, its leading minion is a caster at x = −1,600, so it walks back to −1,850 and the minions that had taken it follow it in. It has no rule for thinning. A last-hitter that stands at a fixed spot does better on every start.
2. **The scenario.** With one extra caster the wave does not come in. It goes out: with no champion it is pushed out at 73 s, and a last-hitter that stands still keeps it out of the tower's reach for 217 s while it leaves at 58 s. Our wave reaches the hold position 6.2 s before the enemy's in each 30 s cycle (read from the ruleset), and a champion adds damage only to our side, so the front drifts out.
3. **The measure.** The book tested one side only. By its measure the standing last-hitter on the one-caster start passes H-2's 90 s, and the pushing controller "holds" for 300 s by clearing the wave. Neither is a hold in the sense the hypothesis meant. By the two-sided measure nothing we tried passes 90 s on the one-caster start, and the best was 76 s.

### Limits

- The hold is narrow. Moving the standing spot 40 units changes 221 s to 76 s. With 5 extra casters the champion dies within 90 s at two of three spots, and with 6 at all three. Each cell is one deterministic run.
- No opponent was present.
- The hold exists because a targeted champion pins the minions that target it. That is the behaviour O-52 asks about, and the price of taking those hits depends on O-53. If the reference drops or leashes differently, this result changes.
- "Only last-hits and positions itself", with no thinning, held 65 s at most by the two-sided measure, on one positioning rule. That narrower claim is unproven in both directions.

H-2 keeps its recorded result, "not supported", which was reached with the built-in controller. Whether a fixed-spot last-hitter that passes the book's one-sided measure counts, and whether to restate H-2 with a two-sided band, a named starting surplus and thinning allowed, are changes to a hypothesis. The owner decides them (O-61).

## 5. Other rules a learning agent could exploit

Ranked by how much each could distort learned play. "Remedy" names who can act: an engine rule is the owner's modelling decision, an interface limit is ours, and reward or evaluation design is agreed with the owner before training.

| # | Rule | What an agent could do | Evidence | Severity | Remedy |
|---|---|---|---|---|---|
| 1 | A tower turns to a champion that damages the enemy champion only if the attacker is inside the tower's reach on the tick the damage lands (`targeting.cpp:210`, `combat.cpp:375`). | Launch an attack at a champion under its tower, step out while the missile flies, step back in. The tower never turns. | Measured, `exploit_tower.py`: over 25 s the attacker loses 0 HP and the victim dies, where an attacker that stays dies. Works up to 105 units inside the reach. | High | Engine rule |
| 2 | A death costs time only. Kill gold and kill experience wait for the economy stage, and a respawn is a full heal. | Use death as a faster recall. Nothing rewards a kill. | Measured, `exploit_death_vs_recall.py`: from 38% HP, full HP at the fountain takes 15.7 s by recall and 11.2 s by dying. From the ruleset, dying is faster below 84% HP at level 1 and below 36% at level 6. | High | Reward and evaluation, or kill gold brought forward |
| 3 | An order on every tick | Rule 1 at depth needs single-tick timing, and kiting gains from it. | Measured: at 105 units inside the reach the dodge works deciding every tick and fails at every 4 or 8 ticks. Killing one chasing melee minion costs 10.5 HP at every tick, 15.7 at every 4, 21.0 at every 8, 26.2 standing. | Medium | Interface: the decision interval and the delay |
| 4 | The lane's side wall is outside both enemy towers' reach. | Walk behind the enemy towers at no cost. | Measured: x from 500 to 5,000 along y = 600, 0 HP lost. | Medium | Engine geometry. The half-width is `assumed`. |
| 5 | Minions stop at x = ±7,632, champions walk to ±9,800, and a caster acquires at 700 but reaches 663. | Stand 680 behind the enemy spawn point. Five or six casters target the champion, stop at their wall and never hit it. | Measured, `exploit_spawn_pin.py`: 30 minutes, no HP lost after arrival. The effect on the wave fight was not isolated. | Medium | Engine rule |
| 6 | A tower's windup is cancelled when its champion target leaves the reach. | Dip into an idle tower's reach for under 5 ticks for free. | Measured: 3 ticks in, 0 HP. 5 ticks, one shot. | Low | Engine rule, with O-51 |
| 7 | Melee minions with no other target follow a champion with no leash. | Lead enemy melee minions off the wave. | Measured as a rule: 1,900 units in 5.7 s for 21 HP. Whether it pays was not tested. | Medium | Already open: O-45, O-52 |
| 8 | Gold comes from last hits only. A fallen tower pays nothing. | Pushing and kills have no value of their own. | Measured, 60 minutes: the pusher against a still champion earns 3,062, the last-hitter 4,983. | Medium | Reward and evaluation |
| 9 | A game that runs out of minion slots fails (O-55). | End a game on purpose, if an interface treated that as a normal ending. | Not triggered in 60 minutes under seven controller pairs. | Low | Interface: done. A failed game is reported as failed and pays nothing. |
| 10 | A champion's windup completes whatever the target's distance, and the missile follows without limit. | An attack begun in range cannot be escaped. | Read from code. | Low | Owner decision |

### Checked and found sound

- **Attack rate (measured).** The smallest gap between two launches is exactly one attack period under an attack order on every tick, stop and attack again, and random orders. A cancelled windup returns the timer and gives nothing else.
- **The two teams (measured).** Under 1,161 mirrored random orders over 18,000 ticks, attacks on each other included, the champions stay mirror images in position, HP, gold, experience, level, creep score and attack timer.
- **Stalling (measured, with an inferred conclusion).** Two champions that avoid each other score 0 to 0, the same difference as two that farm equally. One that farms alone scores 4,983 to 0, so mutual avoidance is not stable.
- **Read from code, not scripted:** a dead champion gains no experience, the enemy fountain kills on entry, any damage interrupts a recall, gold and experience saturate without overflow, and an order outside the field is refused.

### What this means for training on S3

- Findings 1, 2 and 8 mean that **trading, diving and killing learned on the S3 engine cannot be read as laning behaviour**. The first learning stage is therefore scoped to farming, spacing and wave contact (roadmap.md, stage F0).
- Finding 3 is why the learning interface fixes a decision interval and a delay before training, on grounds that ignore what agents do with them (learning_interface.md §4).
- Every learned result at this stage is checked against this list first: if one of these rules carries the result, we report it as an artifact of the simulator.

## 6. Decisions that stay with the owner

None of these was resolved here. Each needs knowledge of the real game or a choice about the model.

| Decision | Why it matters now |
|---|---|
| O-53: which drop rule minions follow (candidates A, B, C in §3) | It prices harass and wave manipulation. It should be settled before any result about trading. |
| O-49, O-45, O-52: when a basic attack draws minions, how far they follow, and whether a champion is taken as a last target | The hold of §4 and the side-on trade of §3 rest on them. |
| Finding 1 and O-51: when a tower turns to a champion and what happens to its windup | Dives are free in the engine as it stands. |
| Finding 2: whether kill gold and kill experience move ahead of the economy stage | Without them a death is a fast recall. We recommend bringing them forward to stage F1 (O-58). |
| Findings 4 and 5: the lane's half-width and what a minion does with a target it cannot reach | Both open positions that cost nothing. |
| Restating H-2 | A hypothesis changes only with the owner. |
| Review H3 in the viewer, O-35 to O-55, and the practice-mode measurements | Unchanged from the handoff. No value has been measured in the reference game. |
| The tags and the comparison with real play for S2 | Unchanged. |
