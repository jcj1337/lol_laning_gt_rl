# F0 pilots: metrics, diagnostics and the learning ladder

Status: proposed on 2026-12-28, at F0 Checkpoint A.1. The budgets and stopping rules of section 10 were revised the same day at Checkpoint B1, for the owner's rules of minimum necessary compute (D-120), and section 10.8 recommends the first three experiments. The start books, the saved games, the counters and the timed controllers named here were built at the same checkpoint. Two smoke runs of P1a with one seed exist (section 10.2). At Checkpoint B2 the same day P1a missed with a known cause (section 10.9). After the owner approved the repair, P1a and P1b passed, and the agent of P1b met the line of P1c without further training (section 10.10).

This page does two jobs. It repairs the behaviour metrics that were on record as H-8 to H-10, and it plans the first learning runs so that a failure tells us what broke. [learning_interface.md](learning_interface.md) defines the interface and the criteria B1 to C4. [research_framework.md](research_framework.md) holds the questions we ask at every stage and the rules for stopping a stage.

How to read the labels:

- **`assumed`** marks a threshold that we chose. The owner may change it before the run that uses it.
- **Read from code** means that a named file shows it.
- **Script check** means a small script in `v2/studies/f0_pilots` that runs scripted controllers, or a random policy, against the engine. Its numbers are from 2026-12-28 and belong to its own set of starts. None comes from a trained agent.

## 1. In short

- **H-8 is withdrawn.** It compared two numbers that are equal by definition. H-9 and H-10 can each come out positive without the behaviour they name. H-11 to H-14 replace the three (section 6).
- **A correlation is not enough to show spacing.** Both champions walk up to the same minions at the same time. A scripted last-hitter that never looks at the enemy champion therefore appears to tether. We compare two branches of one game instead, one with the enemy's attack and one without it.
- **We expect the trading hypotheses to come out null at F0.** A kill pays nothing, and none of the scripted controllers ever attacks a champion.
- **The trace decay of GAE is now fixed in game seconds.** With a fixed λ per decision, a comparison of decision intervals would also have compared different estimators.
- **The ladder has five rungs, and not all of them must run.** P1a always runs, because it checks the trainer in minutes. P1b is needed only if learning from 0:00 does not start by itself, which we think is likely.

## 2. The numbers behind this page

Range is measured between edges, so a reach between centres adds both radii. A level changes HP, damage and attack speed. It never changes range or walking speed.

| Quantity | Value | Source |
|---|---|---|
| Reach of a champion's attack on a champion | R = 680 units between centres (550 + 65 + 65) | `champion_attacks` in `combat.cpp`, `ruleset.toml` |
| The same on a melee or caster minion, on a siege minion | 663, 680 | the same |
| Attack period, level 1 and level 18 | 45.6 ticks (1.52 s), 34.5 ticks | `champion_level_stats` in `ruleset.cpp` |
| Windup, level 1 and level 18 | 8.55 ticks, 6.46 ticks | the same |
| Missile flight at full reach | About 11 ticks, at 60 units per tick | `ruleset.toml` |
| Walking | 11 units per tick, 44 per decision at k = 4 | `ruleset.toml` |
| Our earliest answer to an enemy action | 6 to 9 ticks after it, at d = 5 and k = 4 | learning_interface.md §3.3 |
| Call for help | Lasts 2.5 s (75 ticks) from the start of the windup | `ruleset.toml`, `champion_attacks` |
| Search range of a melee, caster and siege minion | 500, 700, 500 | `ruleset.toml` |

Ten scripts in `v2/studies/f0_pilots` reproduce the script checks that later sections cite. Each runs in under half a minute unless the table says otherwise. `learning_curves.py` draws the figure of a run.

| Script | What it checks | Cited in |
|---|---|---|
| `tether_index_control.py` | The tether index and its shifted null, for scripted controllers | 3.3, 6 |
| `spent_attack_branches.py` | The test with two branches, on the last-hitter and on a script that tethers | 3.4 |
| `call_for_help.py` | How many of the minions that a call reaches turn on the attacker | 5 |
| `pilot_floors.py` | The random policy from 0:00, the windups it completes, and when a lone minion can be won | 8.4, 10.2, 10.4 |
| `p1b_baselines.py` | The scripted controllers on the books of P1b, over 12 seeds of the phases, and with `--pilot p1c` on those of P1c | 10.3, 10.10 |
| `p1c_baselines.py` | The scripted controllers alone on the lane for ten minutes from 0:00 | 10.4 |
| `p1a_cut_value.py` | Why P1a unlearned its task: two arms that differ in the value at a cut. It trains for about two minutes on the GPU. | 10.9 |
| `p1a_behaviour.py` | What the saved agents of P1a did | 10.9, 10.10 |
| `attack_timing.py` | Whether an agent times its attacks: every attack of the agent of P1b and of the scripts, followed from launch to landing. About a minute with `--history`. | 10.10 |
| `p1c_transfer.py` | The agent of P1b on the whole lane beside the scripts, paired over 8 seeds of the phases. About a minute. | 10.10 |

## 3. Spacing: why H-8 is withdrawn, and what replaces it

### 3.1 The defect

H-8 said that a self-play agent spends more time than the scripted last-hitter "between its own attack range and the enemy's attack range plus one decision of walking". Write p₀ and p₁ for the two positions:

    d(t) = |p₀(t) − p₁(t)|                   one distance, shared by both champions
    R    = 680                               the same for both, at every level
    band = { t : R ≤ d(t) ≤ R + 44 }         no part of this depends on which champion we ask about

    share of champion 0 − share of champion 1 = 0, for any two policies

Within one game the comparison is zero whatever the champions do. Comparing across games, the agent against the last-hitter with one last-hitter against another, does not rescue it. The opponent then behaves differently, the wave stands elsewhere, and either change moves d on its own.

### 3.2 Who moves the distance

The distance is shared, but each champion's velocity is its own. Let uᵢ be the unit vector from champion i to the other one, and vᵢ its velocity:

    cᵢ = vᵢ · uᵢ             the closing speed of champion i, positive when it walks toward the other
    d′ = −(c₀ + c₁)          the rate of change of the distance

We report the mean of cᵢ in three bands of distance: inside R, from R to R + 44, and beyond.

The two closing speeds are not equal, but they are not independent either. Over any stretch in which d returns to where it started, they add up to zero. Each band therefore gives one signed number, which says who approaches and who gives way. When a policy plays its own copy, that number is zero on average by symmetry. It becomes informative against a different opponent, or when it is split by the state of the enemy's attack.

Deaths, recalls and respawns move a champion at once. Those ticks are left out.

### 3.3 Exposure and the enemy's attack timer

Tethering means standing inside the enemy's reach while its attack is down, and outside while it is up. The two champions have separate timers, so a measure that conditions on the other champion's timer can differ between them.

    E_ready = share of the time with d ≤ R, among ticks when the enemy could begin an attack
    E_busy  = share of the time with d ≤ R, among ticks when the enemy is winding up on a minion,
              or its timer still runs from that attack

    tether index = E_busy − E_ready

Three limits apply.

**Leave out timers that started with an attack on us.** Such an attack can begin only inside R, so it puts us inside R during the busy time by rule.

**The index is not evidence on its own.** The enemy attacks minions when it is at the wave, and we are near the enemy when we are at the wave. In a script check, two scripted last-hitters gave an index of 0.29 and 0.30. The last-hitter's code never reads the enemy champion ([bots.cpp](../../v2/engine/bots/bots.cpp)), so none of that was tethering.

**A positive index does not prove memory.** The enemy's timer is not in the observation, but its windup is, and so is its missile. At level 1 the timer runs for at least 26 more ticks after the missile lands, and nothing in the view shows it. An agent could still walk in when it sees the windup and let the Move order carry on, with no memory at all. To ask what the recurrent state is for, run the feed-forward policy of pilot A2 on the same test.

We keep the index as a description. It is cheap to compute, and it shows where to look.

### 3.4 The main test: one game, two branches

The engine is deterministic, so we can ask directly what the agent does because of the enemy's attack.

1. Pick a moment in a game between the agent and its own frozen copy. The enemy's attack is available and it is about to begin one on a minion. Both champions are alive, and d is between 680 and 1,000 units (`assumed`).
2. In branch A, the enemy carries the attack out and then stands still.
3. In branch B, the enemy is told to stop on that tick and stands still.
4. In both branches the agent plays on with the same hidden state, the same phases and the same random stream.
5. Measure d when the enemy's attack would be available again, 45 ticks later at level 1.

    response = d in branch B − d in branch A

The enemy stands in the same place in both branches, so any difference in d comes from the agent's own movement. A positive response means that the agent came closer in the branch in which the enemy spent its attack. The two branches have the same past, so nothing that happened before the branch point can produce a difference. The branches still differ in more than the spent attack, as the leak below shows.

No new environment feature is needed. Two copies of a batch with the same seed play the same games until seat 1 receives different orders from Python. The test runs on the CPU, where the same inputs give the same actions.

One leak remains. The enemy's attack may kill our minion, and the agent may answer the minion's death and not the spent attack. We report the cases with and without a death apart.

In a script check this test told two scripts apart. For a script that we wrote to tether, the median response was 109 units over 122 events, and the mean 102 with a standard error of 3. For the last-hitter the median was 0.3 units over 44 events, and the mean −8 with a standard error of 9. That mean does not differ from zero, and with 44 events the test would miss a mean response below about 17 units, two standard errors.

**The positive control has it easier than an agent.** The script that tethers reads the enemy's attack timer from the present state and gives an order on every tick. An agent decides every 4 ticks from a view that is 5 ticks old, and the timer is not in its view. The check therefore shows that the test detects an undelayed response. It does not yet show that the test detects the response of a delayed agent.

### 3.5 Position relative to the wave

For each tick we take the agent's position along the lane, relative to its leading allied minion, and its distance to the nearest enemy minion. We compare two kinds of time:

- **Present.** The enemy champion is alive, is not recalling, and is within 1,500 units. That is the experience range (`assumed` as a threshold here).
- **Absent.** It is dead, recalling or farther away.

The agent is its own control, in the same games. The comparison is still confounded. An absent enemy means an unattended enemy wave, and often a won fight. We therefore compare ticks with a similar front position, minion count and HP share. The agents of pilot P1c, which never met an enemy at the wave, give a second baseline.

## 4. H-9: attacking while the enemy takes a last hit

H-9 said that an agent attacks the enemy champion more often per second while the enemy winds up on a minion than while the enemy is idle. Seven problems make a raw comparison of those rates unreadable.

| Problem | Repair |
|---|---|
| **Proximity.** The enemy winds up on minions when it is at the wave, which is when it is near us. | The denominator is the time in which our own attack was available and d ≤ 680. |
| **"Idle" is several states.** | Split the enemy into ready and uncommitted, winding up on a minion, and waiting for its timer. |
| **The windup is the wrong window.** The enemy cannot attack us until its timer runs out. | The window runs from the start of the windup until the enemy's attack is available again. If the enemy cancels, its timer goes back and the window closes. |
| **Reaction time.** | See below the table. |
| **Cancelled attacks.** An attack on a champion calls its minions as soon as the windup begins, even if it is then cancelled. In [s3_closeout.md](s3_closeout.md) §3 a cancelled attack took 10 of 54 enemy minion attacks off our wave. It is a tool for moving the wave, and it can look like a trade. | Count only attacks whose missile was launched. Report cancelled ones apart. |
| **Phases of the game.** Rates pooled over levels and minutes can reverse the sign that holds within each. | Stratify by level and by minute. |
| **Few events.** | Report counts beside every rate, and apply the minimum exposure of section 6. |

**Reaction time.** At level 1 the enemy's missile leaves on the ninth tick after the windup begins. Our earliest answer takes effect on tick 6 to 9. An answering attack can therefore begin inside the windup, but only in its last three ticks. At level 18 the missile leaves on the seventh tick, and only the fastest answer comes before it. Our own windup and missile come after that, so no reaction can land before the enemy has fired. We report our attack starts by their delay since the enemy's windup began:

| Delay | What an attack start there means |
|---|---|
| 0 to 5 ticks | It was not a reaction to this windup. The agent predicted it, or attacked for another reason. |
| 6 ticks to the end of the enemy's timer | It may be a reaction. This is the window for a trade. |

**The incentive is thin.** A kill pays nothing at F0, and attacking the champion draws its minions. Harassing pays only through gold that the enemy then fails to earn, because the reward is a difference. A null result is what we expect. It would say nothing about trading in the reference game.

The two branches of section 3.4 answer this question as well. We count how often the agent launches an attack on the enemy champion within the window in branch A and in branch B. The proximity problem disappears, because both branches start from the same state.

## 5. H-10: managing minion aggro

H-10 said that HP lost to minions per attack on the enemy champion falls during training. That ratio fails in four ways:

- It has no value when the agent stops attacking champions, and it jumps when such attacks are rare.
- It falls without any skill if the agent attacks only when no minions are near, or if the waves are smaller.
- Minions also hit a champion that attacked nobody. A champion is a minion's last choice when no other target is in its search range.
- "During training" compares agents whose opponents changed as well, because training is self-play.

**The rate at which an attack draws minions does not measure the agent.** This looked like the natural repair, and the engine rules it out. A call for help outranks every other target, so each minion that hears it turns as soon as its current windup ends, unless the attacker has left its search range by then (`select_for_minion` in `targeting.cpp`). In a script check all 38 minions that the calls reached turned, whether the attacker stood still or walked away. The agent controls three other things: when it attacks, how long it stays, and what that costs.

We define m as the number of enemy minions that an attack started now would call. A minion counts when all three conditions hold:

- the attacker is inside its search range;
- the attacked champion is within 1,000 units of it;
- it is not attacking a tower.

| Measure | Definition |
|---|---|
| **Choice of moment** | Mean m over launched attacks on the enemy champion, minus mean m over all ticks when such an attack was possible (our attack available, d ≤ 680). Below zero, the agent waits for moments with fewer minions. An agent that attacks at random moments scores zero. |
| **Price** | HP lost to the minions that turned, from the attack until the last of them lets go. Reported by m. |
| **Time to leave** | Ticks from the launch until the agent is outside the search range of every minion that turned |

Melee minions are counted apart from casters and siege minions. A caster drops a champion that walks out of its search range, and its windup is then cancelled (O-53). In the closeout, one attack followed by walking away cost 15.8 HP, none of it from casters, and standing cost 114.3. As long as that rule stands, low HP loss may show the rule and not the agent. Read every aggro number beside the exploit list of s3_closeout.md §5.

To follow the measure through training, we take saved snapshots of the agent and play each one against the same fixed opponents from the same held-out starts.

## 6. Rules for every behaviour statistic

1. **Check the metric before the agents (D-110).** Each statistic first runs on a control that cannot have the behaviour. The last-hitter is one for spacing, because it ignores the enemy champion. It then runs on a script written to have the behaviour. A metric that cannot tell the two apart is dropped. This needs no training.
2. **Give the exposure and the count.** Every rate comes with its seconds of exposure and its number of events. Below 60 s of exposure, or with fewer than 10 games that contribute, the entry reads "not estimable" (`assumed`).
3. **Resample games, never ticks.** Neighbouring ticks are nearly copies of each other. The interval is a bootstrap over games, and a result must hold on 3 of 3 training seeds.
4. **Compare with a shifted null.** We pair one champion's path with the other's from 3 to 10 s earlier or later in the same game (`assumed`), and recompute the statistic. That keeps each champion's own habits and breaks their timing. It does not remove the wave as a shared cause. In the script check of section 3.3 the shifted index of the last-hitters averaged 0.22, and the true one was 0.29. Beating this null is therefore necessary and not sufficient.
5. **Choose opponents that can punish.** None of the four scripted controllers ever attacks a champion, and `Still` and `Passive` never attack at all. Against them there is no threat to respect, and against the last two the tether index has no busy time. The main reading uses games against a frozen copy of the agent and its past snapshots. The scripted panel comes second.
6. **Check the exploit list first** (s3_closeout.md §5).

The hypotheses on record, written before any agent exists. All four are tested at F0 Checkpoint C and need 3 of 3 seeds.

| Id | Replaces | Hypothesis | What we expect at F0 |
|---|---|---|---|
| H-11 | H-8 | **Response to a spent attack.** In the branches of section 3.4, the mean response of a self-play agent is above zero, its interval excludes zero, and it is larger than the scripted last-hitter's in the same states. | Uncertain, leaning null. The enemy is a threat only if self-play teaches it to attack. |
| H-12 | | **Standing back.** With the enemy champion present, a self-play agent stands farther behind its leading minion than with the enemy absent, at a matched front position, minion count and HP share. | Uncertain, for the same reason |
| H-13 | H-9 | **Answering a last hit.** In the same branches, the agent launches an attack on the enemy champion within the window more often when the enemy attacked a minion than when it did not. | Null |
| H-14 | H-10 | **Choosing the moment.** The mean number of melee minions called is lower at the agent's launched attacks on the enemy champion than over the ticks when it could have attacked. | Not estimable if attacks on the champion are rare |

These statistics need the true state on every tick, with timers and minion targets. `VecEnv` gives observations and counters, not states. A recorder for evaluation games has to be built before Checkpoint C. It does not exist yet.

## 7. Diagnostics for the pilots

The environment counts these per seat and per episode. No policy sees them, and none is rewarded.

    opportunity rate    = enemy_minion_deaths_in_range / (ticks / 1800)            per minute
    opportunity share   = enemy_minion_deaths_in_range / enemy_minion_deaths
    capture             = creep_score / enemy_minion_deaths_in_range
    missed in range     = enemy_minion_deaths_in_range − creep_score
    reward_rate         = share of the seat's agent transitions with a non-zero reward
    own_gold_rate       = share of the seat's environment steps in which its own gold changed
    empty episodes      = share of episodes in which the seat earned no gold
    overflow            = views_with_dropped_minions / views, and the same for projectiles
    orders issued       = orders_accepted + masked_orders + stale_orders
    masked rate         = masked_orders / orders issued
    stale rate          = stale_orders / orders issued

A seat has one view per environment step, plus the first one of the episode. Continue is not an order and is in none of the counts.

`lanesim.rl.diagnostics` computes these from the environment's counters, with the names above written with underscores. Each line of the trainer's metrics reports `reward_rate` and `own_gold_rate`, by seat and by kind of game. The two differ in self-play, where the reward also moves when the enemy earns gold. Read sparsity there from `own_gold_rate`. An evaluation reports `own_gold_rate` alone.

**Do not compare the order counts of an untimed controller with an agent's.** An untimed controller can give an order on every tick, and an agent one per environment step.

**Where the counters are approximate.** A death counts as in range when the minion stood inside our reach on the tick before it died.

- That makes the count an upper bound on what could be taken. An attack from full reach lands about 20 ticks after it begins, and a minion that enters our reach just before it dies was never available.
- Two minions that die less than one attack period apart cannot both be taken with one attack each. The best possible capture is below 1, and we do not know it.
- A missile can land after the champion has walked out of reach or died, and it still pays. Capture can therefore exceed 1 over a short episode.
- The number of deaths depends on the champion's own play, so one policy's count is no ceiling for another. The audit of S3 corrected us on this point ([lane_results.md](lane_results.md)).

For these reasons we never read capture against 1. We read it against the scripted last-hitter's, from the same starts.

**The two-way diagnosis.** "Low" and "high" are relative to that last-hitter.

| Opportunity share | Capture | Reading | Next check |
|---|---|---|---|
| Low | Any | A positioning failure. The champion is not where minions die. | Mean distance to the front, deaths, time spent recalling |
| High | Low, with many attacks | A timing failure. It is there and hits too early or too late. | Minion HP when the attack lands |
| High | Low, with few attacks | It does not try, or it cancels its own attacks. | Verb frequencies, the share of windups that end in a launch |
| High | High | Farming works. | Go to the next rung. |

## 8. Three clocks in the advantage estimate

A policy that decides every tick and one that decides every 4 ticks can be compared only if everything that should be equal is equal in game seconds. Three settings of the trainer each have their own clock, and they are easy to confuse.

### 8.1 The discount defines what we want

The discount γ says how much a reward τ seconds away is worth now. It is part of the objective. Change it and you ask the agent for something else. We fix it by a half-life h in game seconds, with k ticks per decision:

    γ_k = 2^(−(k/30) / h)

A reward τ seconds away is 30τ/k decisions away, so its weight is

    γ_k^(30τ/k) = 2^(−τ/h)

The interval k has cancelled. At h = 60 s the weight reaches 1/e after 87 s, at every k.

### 8.2 The trace decay says how far to trust the critic

PPO needs to know whether an action turned out better than expected. That number is the advantage. It is built from one-step surprises:

    δ_t = r_t + γ V(o_{t+1}) − V(o_t)              what the step paid, plus the change in the critic's opinion

    A_t = δ_t + (γλ) δ_{t+1} + (γλ)² δ_{t+2} + …   generalized advantage estimation, GAE

With λ = 0 only the first surprise counts. The estimate is steady, but it is as wrong as the critic is. With λ = 1 the critic's opinions cancel along the way and real rewards take their place. The estimate is then right on average, but it is noisy, because it includes the luck of everything that happened later. So λ trades the critic's bias against that noise. It is a property of the estimator. An ideal learner would want the same behaviour at every λ.

A fixed λ per decision means a different amount of game time at each k. The average reaches about 1 / (1 − λ) decisions ahead, 20 of them at λ = 0.95. That is 2.67 s at k = 4 and 0.67 s at k = 1. An attack takes 0.3 to 0.8 s to pay (learning_interface.md §5.2). The k = 1 arm would lean on its critic for a last hit, where the k = 4 arm still gives weight to the gold itself.

We therefore hold the trace constant in seconds:

    λ_k = λ_ref^(k / k_ref),   with λ_ref = 0.95 and k_ref = 4

The trainer's `gae_lambda` is the value at the reference interval, and the trainer converts it (D-111). The same substitution as before shows that this works. The weight on a surprise τ seconds ahead is

    (γ_k λ_k)^(30τ/k) = 2^(−τ/h) · 0.95^(7.5 τ)

and k has cancelled again.

| k | γ_k | λ_k | γ_k λ_k | Time until the weight falls to 1/e | The same if λ stayed 0.95 |
|---|---|---|---|---|---|
| 1 | 0.99961 | 0.98726 | 0.98688 | 2.52 s | 0.65 s |
| 2 | 0.99923 | 0.97468 | 0.97393 | 2.52 s | 1.28 s |
| 4 | 0.99846 | 0.95000 | 0.94854 | 2.52 s | 2.52 s |

The other common formula, (k/30) / (1 − γλ), gives 2.54, 2.56 and 2.59 s. It differs a little because it counts whole steps.

### 8.3 The rollout says how much we saw

A rollout is the stretch of play that one update learns from, `steps × k / 30` seconds. At the defaults that is 64 × 4 / 30 = 8.5 s. After it, the critic's value stands in for everything that would have followed. The rollout also bounds how far backpropagation through time reaches. The hidden state is carried from one rollout to the next, but no gradient crosses the boundary.

Compare 8.5 s with the 87 s of the discount. For a steady income, the share of the discounted value that lies inside a whole rollout is

    1 − 2^(−8.53/60) = 9.4%

The trace shortens that further. The share that real rewards contribute is (1 − γ) / (1 − γλ) = 3.0%. **Most of every value target is the critic's own estimate.** This has two consequences. The critic's explained variance is one of the first numbers to look at when learning stalls. And a behaviour that pays after a minute can be learned only through the critic.

To compare intervals, the rollout keeps its game seconds as well: 64 steps at k = 4, 128 at k = 2 and 256 at k = 1.

### 8.4 What cannot be matched

- **Data per game second.** At k = 1 a seat gives four times the transitions for the same play. The update costs about four times as much per game second, and neighbouring transitions are more alike.
- **Randomness per game second.** The entropy bonus and the PPO clip act per decision. A smaller k makes more random choices in each second, and it allows the policy to change more per second in one update.
- **The starting point.** A windup is cancelled by most new orders. During a level-1 windup a seat gives 2 orders at k = 4, 4 at k = 2 and 9 at k = 1. A uniform random policy with three units to choose from keeps its attack at one order with probability 1/5 + 1/15. By that arithmetic a windup survives to its launch with a chance of about 7%, 0.5% and 0.0007%. A script check measured 6.9% at k = 4 (69 of 1,007), 0.28% at k = 2 (6 of 2,140) and none of 4,300 at k = 1. At k = 2 the arithmetic is too high, and we have not looked for the reason.

The last point matters most for the interval comparison A1. At k = 1 an untrained agent almost never completes an attack, so it almost never sees a reward. If the k = 1 arm fails, the first explanation is exploration, not the interval. **Measure the random policy at each k before running A1.** From 0:00 it was never paid at k = 2 or at k = 1 (section 10.4). Unless the arms start beside the wave and are paid there, start those two from a policy that already farms, and say so in the report.

For the same reasons, A1 is judged per agent transition, per game hour and per hour of wall-clock time. One of the three alone would favour one side.

## 9. A fair comparison with the scripted controllers

What each side knows and can do, read from `bots.cpp`, `lane_env.cpp` and `observation.cpp`:

| | Scripted controller, untimed | Agent |
|---|---|---|
| Decides | Before every tick | Every k ticks |
| Sees | The present state | A state d ticks old. Its own order and timers are at most k − 1 ticks old. |
| Minions | All of them | The 16 nearest of each team |
| Damage | Its exact damage to each minion, armor included | Its own attack damage and the minion's HP. Armor is not shown, but it is zero for every wave before 9:30. |
| Towers | Whether a tower is aiming at a minion | Only whether it is aiming at a champion |
| Lane geometry | Tower range and positions as constants | Tower positions. It must learn the range. |
| Move | Any point | 16 directions and 4 distances |
| Memory | None, and it needs none | A recurrent state, which it needs to bridge the delay |
| Enemy champion | **Never read** | Position, HP, level, windup, recall |
| Projectiles, its own attack timer | Never read | Shown |
| Stop, Recall, attack a champion | Never issued | Available |
| Looks ahead | No. The last-hitter starts an attack only when one hit already kills. | Whatever it learns |

Two points differ from what one might assume. No controller reads the enemy champion's timers, or which unit a minion targets. Of the two hidden fields that they do read, armor hardly matters in a ten-minute episode. Whether a tower aims at a minion does matter, because it tells them when standing in its reach is safe. An agent has to infer that. The largest advantage is the present state on every tick.

The timed mode, `set_opponent(game, kind, timed=True)`, takes that advantage away. The controller then decides once per environment step, at its seat's phase, from the delayed state. Three differences remain:

- It still sees every unit and may walk to any point.
- It sees its own order and windup late too, which an agent does not. This works against it.
- It was written for the present state, and nobody has retuned it for the delay.

**The rule (D-112).** Every comparison with a scripted controller reports both. The untimed one is an upper reference with the advantages above. The timed one matches the agent in decision interval and delay, not in information.

**Criterion B3 means the timed last-hitter,** by the owner's answer to O-70 on 2026-12-28 (D-125), with the untimed score always printed beside it. B3 asks whether an agent can learn to farm through this interface. A controller without the interface's delay measures something else. The timed bar may be lower, and then the report says so.

A controller can sit only at seat 1. For the baseline of B3, seat 0 plays Continue throughout, which is what `Still` does, and the last-hitter farms from seat 1. From 0:00 the lane is an exact mirror, so the setting is the same. **A saved start is not symmetric.** On a start book the controller has to play the mirrored book, in which the two teams have changed places. `build_books.py` writes `<name>_mirror.book` beside every book and checks that seat 1 is shown there what seat 0 is shown in the book itself. `lanesim.rl.evaluate --mirror-book` reads it. Without it, an evaluation on a book prints no score for the controller.

## 10. The pilot ladder

These are proposed diagnostics and not commitments. The reward is the same on every rung, the earned-gold difference divided by 100. On P1a to P1d the `Still` controller plays seat 1, so the reward is the agent's own gold.

| Rung | Question | Start and episode | Pass line | Ceiling for one seed |
|---|---|---|---|---|
| P1a | Does the trainer work from end to end? | One damaged minion in or near reach, 5 s | Greedy play takes the gold in 95% of held-out starts (`assumed`) | 5 minutes |
| P1b | Can it time a last hit among other damage? | A wave already fighting, 40 s | Creep score of the timed last-hitter from the same held-out starts | 30 minutes |
| P1c | Can it farm the whole lane alone? | 0:00, 10 minutes | Criterion B3, on one seed | 60 minutes |
| P1d | Does P1c repeat? | The same, two more seeds | B3 on 3 of 3 seeds | The ceiling of P1c. Deferred until P1c has learned and a decision needs the replication. |
| P2 | Does self-play give competence? | 0:00 and varied starts, 10 minutes | Criteria C1 to C3 | 2 hours, one seed first. Not planned in detail before P1c has been read. |

**The ceilings are `assumed`, and none is a target.** Section 10.8 gives them in agent transitions. A run above two hours per seed needs a written justification as well ([research_framework.md](research_framework.md) §1.1).

**Any run above 200,000 agent transitions needs `--confirm-long-run`, which only the owner approves.** The periodic evaluations count toward that size, and `lanesim.rl.evaluate` has the same limit for its own games. That covers every rung at its ceiling.

On P1a to P1d a game gives one agent transition per environment step, where self-play gives two. The environment then does twice the work per transition, and short episodes slow the update. The speed of benchmark P0's default sweep therefore does not carry over. Checkpoint B1 measured each rung with its own starts and episode length (section 10.8).

### 10.1 The same procedure on every rung

1. **Random policy first.** Reward rate, opportunity and entropy per head, from the rung's own starts, before any training. This is the floor. If the reward rate is zero, learning has nothing to start from, and the run waits.
2. **Baselines from the same starts.** The random policy, the controllers of the rung in both timings (on the mirrored book, section 9), and the counters of section 7.
3. **Two held-out books (D-113).** Neither shares a start with the training book. The first is used during training to decide when to stop. The second stays unread during the exploratory runs and is used once, for formal validation (D-120). An exploratory score therefore comes from the book that stopped the run, so it is slightly optimistic, and the report says so. Two passing evaluations in a row limit the luck.
4. **Learning curves on three axes.** Agent transitions, wall-clock time and game time. The random policy and the controllers are drawn as horizontal lines.
5. **Evaluations at a fixed interval,** given for each rung in section 10.8, with sampled and with greedy actions. The interval is short enough to stop early and long enough that evaluation stays a small share of the time.
6. **Early stopping.** The trainer stops a run when the greedy score meets the pass line at two evaluations in a row. We record the training time and the agent transitions at the first of the two. Nothing else stops a run before its ceiling, which already bounds it. An earlier version also stopped on a plateau: past the middle of the budget, a quarter of the budget that improved the greedy score by less than 5% of the pass line. Fed the greedy scores of the smoke run of section 10.2 with a budget of 80,000 agent transitions, that rule stopped at 40,960, one evaluation before the score went from 0 to 1.00. The plateau is therefore a reading that the reader applies, and no longer a rule. Each line of `evaluation.jsonl` carries it as `plateau`, computed as before (`assumed`). Look at the sampled score before calling a run stuck: in that smoke run it rose for 40,000 agent transitions while the greedy score stayed at zero.
7. **A miss is a result.** We write down which of the four causes of research_framework.md §1.1 it was: a defect, a failure to learn, learning too slowly for the ceiling, or an expensive simulation. A plateau is diagnosed with the tables below before anyone asks for an extension. We do not change the reward, a rule or the pass line in response.

### 10.2 P1a: one damaged minion

The scene is built with the sandbox commands before the first wave spawns at 0:30, so nothing else is on the lane. The champion is at level 1, where one attack deals 54 HP to a minion without armor.

| The book varies | Training | Held out |
|---|---|---|
| Minion HP | One attack kills (up to 54), or two do (55 to 108) | HP values between those used in training |
| Kind | Melee, caster, siege | All three, in combinations not trained on |
| Distance | Inside reach, and up to about 200 units outside it | Other distances in the same range |
| Direction | Across the lane and toward the enemy | Other angles |

**Verify that each start can be won.** The obvious assumption is that the best score is always the minion's gold. That is wrong for some starts. A minion on our own side of the champion that does not notice it walks on to our tower, at 350 units per second against the champion's 330, and the tower kills it. `build_books.py` therefore plays every start through the learning environment, with the default interval, delay and phases. The agent there gives one Attack order at its first decision and then only Continue. The builder keeps a start if that pays the minion's gold in an episode 12 ticks shorter than the pilot's. The best score is then the minion's gold in every episode, by construction. The slowest winnable scene takes about 3 s: the reaction, 200 units of walking, two attacks and a missile's flight. An episode of 5 s leaves room.

The builder dropped 40 starts from the one-minion books, 20 from each held-out book. All 40 have a melee or siege minion behind the champion, at 135 degrees to either side. In 32 of them the minion stands beyond reach. In the other 8 it stands inside reach and needs two attacks. The one-minion training book lost none, because it holds no such direction.

**The scenes with two minions are a separate set of books.** With a single minion on the lane, the right choice of the unit head is always row 0. An agent could pass by learning that constant, and the test would not show that the head reads its rows. The second set adds a healthy minion. The rows of the unit head are ordered by distance. The healthy minion stands nearer in half of the scenes, where the damaged one is row 1, and farther in the other half, where the damaged one is row 0. An earlier version always put the healthy minion nearer, and an agent that always attacked row 1 won every scene.

The builder checks this by play. It gives one Attack order on each row through the environment, and keeps a scene when the order on the damaged minion pays and the order on the healthy one pays nothing. The second condition fails behind the champion. There the healthy minion walks into our tower's reach, the tower wounds it, and the champion's attack finishes it. The builder then drops scenes of the more frequent kind until each row is the damaged one equally often. It refuses to write a book in which an agent that always attacks the same row takes the gold in more than 55% of the starts (`assumed`). In the three books written, either fixed row takes it in exactly half.

The one-minion books are `p1a_one_*` and the two-minion books `p1a_two_*`. The one-minion set has 324 training starts and two held-out books of 124. The two-minion set has 288 and two of 112, after 36 and twice 32 scenes were dropped. A two-minion book holds both row positions, so a run that trains on it alone meets both, and no merged book is needed.

**What the smoke run showed.** This is smoke evidence from one seed, with 64 games on the GPU, trained on `p1a_one_training`. It is a test of the trainer and no result about learning. The run was planned at 22 iterations, which are 90,112 agent transitions of training and 103,664 in its 11 evaluations, 193,776 together. It is the second run with these settings. The first one gave the same curve and stopped at the same point. Its plan of 48 iterations counted the training alone, and with the evaluations it is 422,784, which the trainer now refuses without the owner's flag.

| Policy | Starts | Share of starts in which it took the gold |
|---|---|---|
| Trained, greedy | One minion, stopping book | 0.00 at every evaluation up to 40,960 agent transitions, then 1.00 at 49,152 and at 57,344, where the run stopped as passed |
| Trained, greedy | One minion, final book | 1.00 |
| Trained, sampled | One minion, final book | 0.968 ± 0.016 |
| Uniform random | One minion, the three books | 0.056 to 0.065 |
| Trained, greedy | Two minions, final book, never trained on | 0.411 ± 0.047 |
| Trained, sampled | Two minions, final book, never trained on | 0.312 ± 0.044 |
| Always the same row | Two minions, final book | 0.50 for either row, by construction |
| Uniform random | Two minions, the three books | 0.038 to 0.054 |

Training took 9.2 s. The trainer, the start books, the evaluation and the stopping rule therefore work together at this size. On the two-minion book the agent scored below an agent that always attacks row 0. That fits the shortcut described above and gives no sign that the unit head reads its rows. We have not looked at the unit head itself, and we do not know why the score is 0.41 and not 0.50. P1a counts as passed only when an agent takes the gold in the two-minion scenes as well.

**Both smoke runs read final books.** The first run read the one-minion final book and the two-minion final book of that time, in which the damaged minion was always row 1. It scored 0.065 greedy and 0.137 sampled there. The second run read the one-minion final book again and the rebuilt two-minion one. The run that counts therefore needs new final books, or its report has to say that they were read before.

A failure on P1a is a defect in the trainer or the interface. It is not a research result, and nothing else runs until it is found.

| Symptom | Likely cause | Check |
|---|---|---|
| Random and trained agents never earn gold | The reward, the mask or the start book is broken | Give the Attack order from a script in the same scene |
| The verb head learns Attack, the unit head stays uniform | The unit head's gradient or its mask | The head-use rule in `policy.py`, unit entropy over time |
| One-hit scenes pass, two-hit scenes fail | The agent cancels its own second attack | Share of windups that end in a launch |
| Training starts pass, held-out starts fail | It memorized the book | More starts in the book |
| Sampled play fails, greedy play passes | Too much entropy for a task this short | The entropy coefficient |

### 10.3 P1b: a wave that is already fighting

The starts are saved from a game without champions in the lane, at fixed moments after a wave first loses HP, with and without a siege minion. Every book draws from waves 1 to 9, so all three cover game times from 0:54 to 5:06. The books differ by the moment and by the placement. The training book saves each wave 2, 6, 10 and 14 s after contact, the stopping book 4 and 12 s after it, and the final book 5 and 13 s after it. With three placements per saved moment, that gives 108 training starts and 54 in each held-out book. An earlier version gave each book its own three waves, so the stopping and the final book lay later in the game than anything trained on.

The champion is placed at a random point, from 700 units behind the leading allied minion to 150 ahead of it, and up to 450 to either side. An episode lasts 40 s. The placement is random on purpose. A book that always put it at a good spot would choose the position for the agent. The champion is at level 1 in every start of every book, because no champion stood in the lane before the save.

Timing now matters, because allied minions do most of the damage. The baselines are the random policy, `Pusher` (which attacks the nearest minion without pause) and the last-hitter, the last two in both timings. Two counts put the scores in context, all enemy minion deaths and those in range. Both come from the agent's own games.

**The pass line of this rung is weak. The owner kept it on 2026-12-28 (D-125), with the timed `Pusher` as a second comparison.** A timed controller decides on the tick of its phase, and the phases come from the batch's seed. One seed is therefore one draw, and the single-seed numbers that stood here before, 3.35 for the timed last-hitter against 3.88 for the timed `Pusher`, had the order of the two wrong. `p1b_baselines.py` plays every start under 12 seeds. The table gives minions taken per episode. The unit of each standard error is the saved moment, because the three placements of a moment share its wave.

| Book | Last-hitter, untimed | Last-hitter, timed | `Pusher`, untimed | `Pusher`, timed | Timed last-hitter minus timed `Pusher`, paired |
|---|---|---|---|---|---|
| Training, 36 moments | 5.32 ± 0.22 | 4.14 ± 0.17 | 3.59 ± 0.20 | 3.85 ± 0.19 | +0.28 ± 0.24 |
| Stopping, 18 moments | 5.69 ± 0.27 | 4.45 ± 0.26 | 3.46 ± 0.27 | 4.06 ± 0.25 | +0.39 ± 0.26 |
| Final, 18 moments | 5.63 ± 0.33 | 4.26 ± 0.27 | 3.94 ± 0.21 | 3.53 ± 0.23 | +0.73 ± 0.22 |

The uniform random policy took 0.05 ± 0.01 on each book. The timed last-hitter is ahead of the timed `Pusher` on all three books, by 0.3 to 0.7 of about 4 minions. Only on the final book is the difference clear of zero. On the stopping book, which decides when a run stops, an agent that attacks without pause would miss the line by 0.39 ± 0.26 minions, and that is within the noise of meeting it. **The pass line therefore does not yet separate timing a last hit from attacking without pause.** The report therefore compares the agent's score and its capture with `Pusher`'s as well. The delay costs the last-hitter 1.2 to 1.4 minions on every book.

| Symptom | Likely cause | Check |
|---|---|---|
| Capture stays at the level of `Pusher` | It learned to attack always, not to wait | Minion HP when its attack lands |
| Opportunity falls during training | It backs off after losing HP to minions | HP lost, deaths, distance to the front |
| The curve is flat and the explained variance is near zero | The critic learns nothing from rare rewards | Reward rate, rollout length, more games per batch |
| The stale rate is high | It orders attacks on minions that have died during the delay | Stale rate by minion HP at the decision |

### 10.4 P1c and P1d: the whole lane, alone

This is criterion B3. Every game starts at 0:00 at the fountain. The champion has to walk to the lane, farm for ten minutes, and handle its own HP.

**Expect exploration to be the obstacle.** In a script check, a uniform random policy played 48 games from this start at each k. At k = 4 it was paid in 8 of 216,000 agent transitions, and at k = 2 and k = 1 never. The first step is therefore the one learning_interface.md §6.1 names. A share of the training games starts beside the wave, and the reward stays as it is. Those starts are the book of P1b. The trainer reads one book for all episodes, so the share is the share of the book's entries that are not the 0:00 state. `build_books.py` builds that mixed book as `p1c_training`. No run has used it yet (section 10.10).

| Symptom | Likely cause | Check |
|---|---|---|
| No gold for the first tenth of the budget | It never reaches the wave | `xp` stays at 0, which means that no enemy minion died within 1,500 units of it. Then a share of P1b starts. |
| It farms well for some minutes and then stops | Low HP without recalling, or deaths | HP and creep score by minute, recall counts |
| Creep score falls while the return rises | The critic drifts | Explained variance by game minute |
| It beats the timed last-hitter and not the untimed one | The interface has a cost | Report both. This passes B3 (D-125). |
| Results differ between seeds | An unstable optimum | Finish P1d before reading any single seed |

P1d repeats P1c on two more seeds. It runs only after the first seed has shown learning.

**The scripts' own scores.** `p1c_baselines.py` plays each controller alone from 0:00 for ten minutes. An untimed controller has one possible game. A timed one has four, one per phase, and the table gives their plain mean and their range.

| Controller | Creep score, untimed | Creep score, timed | Deaths |
|---|---|---|---|
| Last-hitter | 56 | 50.8 (42 to 61) | 0 |
| `Pusher` | 41 | 43.0 (38 to 50) | 1 or 2 |

About 115 enemy minions died in each game. The timed last-hitter leads the timed `Pusher` by about 8 minions, so this pass line separates the two better than the line of P1b does. The four phases differ by up to 19 minions, so a comparison has to average over phases.

### 10.5 P2: competitive self-play

P2 trains one shared policy in both seats and reads criteria C1 to C3. It also saves snapshots at regular intervals, for the measures of section 5. The hypotheses of section 6 are read here, after the exploit list and after C1.

Evaluation uses varied starts. From 0:00 a greedy agent plays at most four different games against a controller (learning_interface.md, "Known limits"). The held-out starts include uneven waves, uneven levels and uneven HP, half of them in the agent's favour and half against it.

| Symptom | Likely cause | Check |
|---|---|---|
| The lead over a controller rises, then falls | Cycling | Play the snapshots against each other |
| It beats its past self and loses to `Pusher` | Too narrow a set of opponents | The share of games against controllers |
| Both seats stand back and nobody farms | Mutual avoidance. Two champions that avoid each other score 0 to 0, the same difference as two that farm equally. | Creep score of both seats, a fresh attacker |
| The lead disappears without the games that use one rule | An exploit of the engine | s3_closeout.md §5. Report it as an artifact (C3). |

### 10.6 Which rungs can be skipped

```mermaid
flowchart TD
    A["P1a: one damaged minion"]
    FIX["Find the defect"]
    R{"Random policy from 0:00:<br/>does it earn gold?"}
    B["P1b: a fighting wave"]
    C["P1c: the whole lane,<br/>one seed"]
    D["P1d: two more seeds"]
    P["P2: self-play"]

    A -->|"fails"| FIX --> A
    A -->|"passes"| R
    R -->|"almost never"| B
    R -->|"often enough"| C
    B -->|"its starts join the<br/>training book if needed"| C
    C -->|"fails"| B
    C -->|"learns"| P
    C -->|"before any claim"| D
```

- **P1a always runs.** It costs minutes, and it separates a broken trainer from a hard problem.
- **P1b can be skipped if the random policy already earns gold from 0:00 often enough for P1c to start learning.** P1b then becomes a diagnostic for a failure of P1c. The script check of section 10.4 says that it does not: the policy earned nothing in 41 of 48 games.
- **P1d can wait.** One seed of P1c is enough to decide what to build next, and never enough for a claim.
- **P2 does not need P1d.** It needs a trainer that has learned to farm once.

### 10.7 Kill gold and kill experience: designed here, not built

The owner asked to isolate kill gold and kill experience before abilities arrive. We propose it as the first controlled comparison at the boundary between F0 and F1:

| Arm | Kill gold | Kill experience | Abilities |
|---|---|---|---|
| F0 game | 0 | 0 | None |
| F0 game with paid kills | The reference value, 300 at levels 1 to 6 and up to 420 (design.md §10) | The reference table, which nobody has sourced yet | None |

Without this step, F1 would add an ability and a new reason to fight at the same time, and we could not tell which one changed the play.

- **It is a ruleset and mechanics change, so it waits for the owner (O-58).** The S3 engine has no kill gold.
- **Both arms run on the same new engine version, with the amounts as data** (D-92). The arm with zeros must reproduce the F0 games. Positions, HP and gold are compared tick by tick. The state digests cannot be compared, because the state contains the mechanics version and the ruleset hash.
- **The reward formula stays.** Kill gold is earned gold, so it enters the same difference. It adds no shaping term.
- **The size matters.** One kill pays 3.0 in reward, and a full early wave pays 1.02. A single kill is worth about three waves, so we expect play to change a lot.
- **H-11 to H-14 are read again in both arms.** This is where a tether or a trade first has a reason to appear.

### 10.8 The minimal experiments, recommended at Checkpoint B1

Status: approved by the owner on 2026-12-28 with these pass lines and limits (D-125). P1a missed at first (section 10.9). On the second round P1a and P1b passed, and P1c needed no training (section 10.10). Every ceiling, interval and threshold is `assumed`. One seed each, in this order, and each starts only after the one before it has been read.

| | P1a | P1b | P1c |
|---|---|---|---|
| Question | Does the trainer work, and does the unit head read its rows? | Can last hits be learned among other damage? | Can one agent farm the lane for ten minutes? |
| Training starts | `p1a_two_training` | `p1b_training` | `p1c_training`: 0:00 in half of the entries, `p1b_training` in the other half |
| Validation starts | `p1a_two_held_out_stopping`, 112 starts | `p1b_held_out_stopping`, 54 starts | `p1c_held_out_stopping`, 32 starts: 0:05, 0:20, 0:35 and 0:50, all before first contact, with the champion at 8 random points of its own half for each |
| Competency, greedy, twice in a row | Takes the gold in 95% of the starts. Always attacking one row gives 50%. | Creep score of 4.45 per 40 s, the timed last-hitter's on this book | Creep score of 52.45 per ten minutes, the timed last-hitter's on this book over 8 seeds of the phases. From 0:00 alone it is 50.8. |
| Printed beside it | The random policy, 4% to 5% | Timed `Pusher` 4.06, untimed last-hitter 5.69, and capture against both | Timed `Pusher` 44.5 and untimed last-hitter 60.3 |
| Batch | 256 games, rollout 64, width 128 | 1,024 games, rollout 128, width 128 | 1,024 games, rollout 128, width 128 |
| Measured training speed, everyday | 15,000 per second (11,500 to 16,900), at rollout 128 | 70,500 per second (67,000 to 71,800) | 58,800 per second (57,200 to 65,600) |
| Measured training speed, dedicated | 17,700 per second (17,100 to 18,200), at rollout 128 | 75,800 per second (74,600 to 77,200) | 96,600 per second (92,300 to 97,400) |
| Ceiling, agent transitions | 3 million | 100 million | 150 million |
| Ceiling, training time, everyday and dedicated | 3.3 and 2.8 minutes | 24 and 22 minutes | 43 and 26 minutes |
| Evaluation interval | Every 8 iterations: 131,000 transitions, about 9 s | Every 19 iterations: 2.5 million, about 35 s | Every 76 iterations: 10 million, about 3 minutes |
| Limit with evaluations | 5 minutes | 30 minutes | 60 minutes |

**All three together take at most 95 minutes for one seed,** so none comes near the limit of two hours per seed. We expect them to stop earlier, and we have no basis for saying how much earlier.

The time limits are set for a machine in everyday use, so the pilots do not need a freed one.

**Why these sizes.**

- P1a uses the smaller batch because the smoke run needed 14 updates to learn the easier version of this task, not many games. Small batches reach the same number of updates sooner.
- P1b and P1c use 1,024 games, the fastest batch measured for their settings: 2.1 to 2.5 times the transitions per second of 256 games.
- The ceilings are generous guesses. P1a's is about 50 times what the smoke run used. 100 million transitions are 333,000 episodes of P1b, and 150 million are 33,000 ten-minute games. Nothing measured says how much is needed.

**Cheaper checks come first.** Before P1c trains, the agent of P1b plays P1c's validation starts once, with no further training. If it already farms the lane, P1c is answered for the price of one evaluation. If it does not, the score says where P1c starts from.

**When to stop, and what comes next.**

| What happens | What we do |
|---|---|
| Two evaluations in a row meet the line | Stop. Record the time and the transitions at the first. Go to the next rung. |
| The scores are flat past half of the ceiling | Let the run reach its ceiling, then read the rung's table of symptoms. No extension before the cause is named. |
| P1b takes last hits at the level of `Pusher` and no better | Competency is not shown. Compare capture and the minions' HP when attacks land. Ablation A3 then tells a missing comparison of HP and damage apart from missing timing. |
| P1a misses | It is a defect of the trainer or the interface. Nothing else runs. |
| P1b or P1c misses, no defect is found and the scores are flat | Do not train longer. Build the scripted last-hit executor as a named variant, and let a policy choose around it (research_framework.md §7.4). |
| P1c still improves at its ceiling | Estimate the remaining transitions from the slope and ask the owner. |
| The run is slower than the measured speed by more than a third | Read the wall-time split before anything else. This is a question about cost and not about learning. |

**What the final books are for.** No exploratory run reads `p1a_two_held_out_final`, `p1b_held_out_final` or `p1c_held_out_final`. The smoke runs did read the final books of P1a, so formal validation of P1a needs new ones. No agent has read the final books of P1b and P1c.

### 10.9 Checkpoint B2, first round: P1a missed, and why

This section stands as it was written after the first round. The owner accepted its recommendation the same day, and section 10.10 has what followed.

**P1a did not pass, so P1b and P1c did not run.** The owner authorized the three in sequence on 2026-12-28, each on the condition that the one before it showed competency. The cause is known. It lies in how the pilot meets the trainer's rule for episode cuts, and the repair changes the method, so it waits for the owner (O-74).

![P1a, greedy and sampled score against agent transitions and against wall-clock time](../../artifacts/v2/f0/b2_pilots/p1a_learning_curve.svg)

One seed, the settings of section 10.8, the stopping book of 112 starts.

| Agent transitions | Minutes | Greedy | Sampled | What the greedy agent did |
|---|---|---|---|---|
| 131,000 | 0.2 | 0.00 | 0.72 | Always Continue |
| 262,000 | 0.5 | **0.81** | 0.78 | Always Attack. 0.73 with the damaged minion in row 0, 0.89 in row 1 |
| 393,000 | 0.7 | 0.00 | 0.37 | 99% Move, 1% Attack |
| 524,000 | 0.9 | 0.00 | 0.02 | Always Move |
| 655,000 to 1,573,000 | 1.1 to 2.7 | 0.00 | 0.00 | Always Move, until the run paused itself at the plateau |

| Baseline on the same starts | Share that took the gold |
|---|---|
| Uniform random | 0.045 |
| Always attacking one row | 0.50 for either row, by construction |
| One Attack order on the damaged minion | 1.00, by construction |

**What the diagnostics said.** The share of transitions with a reward rose from 0.1% to 2.2% by update 12 and fell to zero by update 40, so the reward was found and then given up. That is no failure of exploration. The critic's explained variance went from 0.11 at update 8 to 0.82 at update 15 and 0.97 at update 32. It rose while the gold fell. The entropy of the verb went to 0.01, on Move.

**The cause.** An episode lasts 5 s, and a reward loses half its weight in 60 s. At a cut the trainer credits the critic's value of the view there, because the game goes on (D-22). A minion left alive at the cut is therefore credited with the gold it still promises, and waiting 5 s costs only about 6% of it. Nothing after the cut is ever played, so no reward ever corrects that value. The critic learned it, and the advantage of attacking vanished.

**The test.** `p1a_cut_value.py` repeats the run from the same seed in two arms. The only difference is the value credited at a cut.

| Arm | Critic's value at the cut with the minion alive, at updates 10 / 20 / 30 | Greedy score at updates 15 / 20 / 25 / 30 |
|---|---|---|
| As it ran | 28 / 54 / 77 gold | 0.81 / 0.86 / 0.00 / 0.00 |
| The cut pays nothing | not used in the target | 0.81 / **0.99 / 0.98 / 1.00** |

In the first arm the critic also promised 54 gold at update 30 after the agent had taken the damaged minion, when only a healthy one was left. An episode in which the agent takes the gold pays about 29 on average.

**Reading.**

- **Which cause of research_framework.md §1.1.** A defect, in the pilot's design. The trainer computes what D-22 asks for. A task of 5 s that ends at its cut does not fit that rule. It is neither an exploration failure nor a lack of compute, and more training made it worse.
- **The trainer can learn the task.** In the second arm the agent met the line at three evaluations in a row, the first after 328,000 agent transitions. It took the gold in every start of a book that a fixed row wins half of, so the unit head reads its rows. This is a diagnosis on one seed. It does not count as a pass, because its target differs from the one that was authorized.
- **The smoke run did not see this.** It stopped after 14 updates, before the critic had learned to value the cut.
- **P1b should be less exposed, which is inferred and not tested.** A last hit that is missed there is gone, because the allied minions kill the minion, so waiting has a price. The views at its cut also resemble views that occur earlier in other episodes, where rewards do correct the critic. But its episodes last 40 s, so a cut still carries 63% of its weight back to the first step. **P1c and self-play should hardly notice** except near the cut: over ten minutes the weight is 0.1%.

**Compute spent.**

| | Authorized | Spent |
|---|---|---|
| P1a, the run | 5 minutes | 2.8 minutes, 1.57 million agent transitions of training. Paused at its first plateau. |
| P1a, the diagnosis | the same 5 minutes | 1.8 minutes, 0.98 million |
| P1b | 30 minutes | 0 |
| P1c | 60 minutes | 0 |

The run trained at about 10,000 agent transitions per second. Benchmark P0 gave 15,000 on a busy machine with a rollout twice as long.

**What we recommend.** Repeat P1a with one change: the value at a cut is zero, for this pilot only. The rule of D-22 stays for P1b, P1c and self-play. The ceiling is 5 minutes again, and we expect about one minute from the arm above. If it passes, P1b and P1c go on as authorized. For P1b we would print the critic's value at the cut beside each evaluation and stop if it grows while the gold does not.

### 10.10 Checkpoint B2, second round: P1a and P1b passed, and P1c needed no training

The owner approved the repair of section 10.9 on 2026-12-28 (O-74, D-128). The trainer now tells two kinds of time limit apart. By default a time limit is a truncation and is credited with the critic's value. With `--time-limit-is-terminal` it is a real end and is credited with nothing. Only P1a uses the option.

| | P1a, repeated | P1b | P1c |
|---|---|---|---|
| Result | **Passed** | **Passed** | **Met by the agent of P1b, with no training** |
| Greedy score | 0.98, then 1.00 of the starts | 4.74, then 5.52 creep score per 40 s | 52.9 ± 0.7 creep score per ten minutes |
| Pass line | 0.95 | 4.45 | 52.45 |
| First evaluation at the line | 393,000 agent transitions, 0.8 minutes | 32.4 million, 12.5 minutes | 0 |
| Stopped at | 524,000 agent transitions, 1.2 minutes | 34.9 million, 13.4 minutes | 0 |
| Ceiling | 5 minutes | 30 minutes | 60 minutes |

One seed each. **These results show that the tasks can be learned. They support no claim about how reliably,** which would take more seeds.

**P1a.** The first two evaluations match those of the first round, 0.00 and 0.81. Then the first round fell to zero and this one rose to 0.98 and 1.00. The critic's value at the end of an episode stayed between −2 and 2 gold, where it had reached 77.

![P1a repeated, greedy and sampled score](../../artifacts/v2/f0/b2_pilots/p1a_terminal_learning_curve.svg)

**P1b.** The curve is not smooth.

![P1b, greedy and sampled score against agent transitions and against wall-clock time](../../artifacts/v2/f0/b2_pilots/p1b_learning_curve.svg)

- **The greedy score moves by up to 1.7 minions between neighbouring evaluations,** with a standard error of about 0.24 each. It also met the line once at update 171 and fell back below it. Two passes in a row could therefore still be a lucky draw. They were not, for this agent: under the 12 phase seeds of section 10.3 it takes 5.38 ± 0.31, and it was above the line in each of them. Paired by saved moment, that is 0.94 ± 0.27 more than the timed last-hitter and 1.33 ± 0.35 more than the timed `Pusher`. Another training seed could still stop at a weaker agent.
- **Sampled play is behind greedy play at the end,** 4.98 against 5.52. The policy is still fairly random, and the entropy bonus is constant.
- **It trained at 45,600 agent transitions per second,** 35% below the 70,500 measured in everyday use. Environment, inference and update all slowed together. Other programs were running, and for part of the time so were our own measurements.

**The critic's end value in P1b.** It rose from 12 to 44 gold while the greedy score fell from 3.37 to 1.06, so it looked like P1a again. It was not. A policy that earns 50 gold per episode, for ever, is worth 108 gold at this discount, and one that earns 100 is worth 217. The critic stayed below that value at every evaluation and climbed towards it. The gold of sampled play rose too, and from update 133 the end value stayed between 108 and 117 while the gold went on rising. In P1a the value had no income behind it. A rising end value alone is therefore no alarm. It has to be read beside the income.

**Does the agent time its attacks?** `attack_timing.py` follows each attack on a minion from its launch to its landing, in the 54 starts of the stopping book. HP is given in attacks of the champion, so a minion at 1.0 or less dies to one attack.

| Player | Creep score | Capture | Attacks landed | Of which last hits | Median HP at launch | Holds fire, nothing killable in reach | Holds fire, something killable in reach |
|---|---|---|---|---|---|---|---|
| Agent at update 19, greedy | 3.33 | 30% | 22.0 | 15% | 3.99 | 30% | 57% |
| Agent at update 95, greedy | 2.63 | 43% | 6.6 | 40% | 1.25 | 53% | 11% |
| **Agent at the end, greedy** | **5.46** | **57%** | **10.4** | **53%** | **1.31** | **81%** | **45%** |
| Agent at the end, sampled | 5.00 | 56% | 9.4 | 53% | 1.05 | 83% | 42% |
| Last-hitter, timed | 4.61 | 52% | 6.3 | 72% | 0.50 | 100% | 42% |
| `Pusher`, timed | 3.96 | 35% | 24.2 | 16% | 3.85 | 13% | 11% |

"Holds fire" is the share of ticks in which the attack is ready, an enemy minion is in reach, and the champion does not begin an attack.

- **Yes, it learned timing, and it began without it.** At update 19 it played like `Pusher`: 22 attacks, 15% of them last hits. After that it attacked less and closer to the kill. This is the strongest evidence that the task teaches timing, because the pass line lies close to what attacking without pause gives (section 10.3).
- **It often attacks before one attack would kill.** Only 32% of its launches are at a killable minion, and still 53% become last hits. In at least a fifth of its attacks something else therefore did the rest while the missile was on its way, most likely the allied minions. We infer that the agent has learned to expect their damage. The scripted last-hitter takes no such chances.
- **It also misjudges.** About half of its attacks are not last hits, against 28% for the script.

One start as an example, a wave 4 s after contact. The last-hitter took 6 minions with 6 attacks, all below one attack from death. The agent took 5 minions with 9 attacks. Three of those five were launched at 1.3, 1.4 and 2.0 attacks from death and still killed. Three others, at 1.1 to 1.5 attacks from death, came too early, and one went into a minion at 54% HP. The record has the full list, with `Pusher` beside it.

**P1c, without training.** The pass line was fixed first, from 8 seeds of the phases. The first two evaluations of the agent gave 53.7 and 52.3, one on each side of the line. We then set the rule before looking further: the agent plays under the same 8 seeds as the line, and it is competent if its mean reaches the line.

| Player, ten minutes from the stopping book | Creep score | Range by seed | Gold | Capture | Games with a death |
|---|---|---|---|---|---|
| **Agent of P1b, greedy** | **52.9 ± 0.7** | 51.5 to 53.9 | 1,004 | 52% | 23% |
| Agent of P1b, sampled | 45.5 ± 0.4 | 43.7 to 46.9 | 868 | 47% | 54% |
| Last-hitter, timed | 52.5 ± 0.6 | 50.8 to 53.9 | 1,019 | 47% | 0% |
| `Pusher`, timed | 44.5 ± 0.4 | 43.9 to 46.1 | 779 | 42% | 100% |
| Agent of P1b, greedy, from 0:00 at the fountain | 53.3 | 52.4 to 54.1 | 1,027 | 54% | 0% |

Paired by start, the agent is 0.5 ± 0.9 minions ahead of the timed last-hitter and 8.4 ± 0.7 ahead of `Pusher`. **It is level with the last-hitter, not better.** The untimed last-hitter takes 60.3, so a gap to what the lane offers remains. It keeps its rate up to the tenth minute, although its training episodes last 40 s.

**The deaths have one cause.** They come from the starts saved at 0:05, before any minion exists. In 7 of those 8 the agent walks forward looking for a wave, passes the middle and dies to the enemy tower. In a check of three seeds no other start led to a death in the first minute. P1b never showed it an empty lane. This is a gap in what it practised, and the start book of the next experiment has to close it.

**Compute spent in the second round.**

| | Authorized | Spent on training |
|---|---|---|
| P1a | 5 minutes | 1.2 minutes, 0.52 million agent transitions |
| P1b | 30 minutes | 13.4 minutes, 34.9 million |
| P1c | 60 minutes | 0. The evaluations took about 3 minutes. |

Both rounds together trained for 19.2 minutes, the diagnosis of section 10.9 included.

**Is learned mechanical execution still worth it for the macro objective?** Yes, at F0.

- **It is cheap here.** 13 minutes on a busy machine gave last-hitting at the level of the scripted controller. The limit is two hours per seed.
- **It carried over.** Practice on 40 s of one wave was enough for ten minutes of lane, without training on it. The macro experiments can start from short, dense episodes.
- **The scripted last-hit executor is not needed now.** It stays the fallback of research_framework.md §7.4.
- **What this does not show.** No opponent was present, so farming under threat is untested. There is one seed. Nothing has been learned yet about a macro decision, which is what the project is for. Abilities will make execution dearer, and the question returns at F1.

### 10.11 A minimal self-play experiment for Checkpoint C, recommended

Status: waits for the owner (O-75). Nothing here has run. Every number is `assumed` unless it says measured.

| | Proposal |
|---|---|
| Question | Does one shared policy in both seats become competent at the basic-attack lane against an opponent that acts? |
| Step 0, no training | The agent of P1b plays the four timed controllers on the new stopping book. It takes about a minute and says what farming alone is worth against an opponent. |
| Run | One seed, from scratch, 1,024 games, rollout 128, width 128, half-life 60 s, time limits as truncations. A quarter of the games against the last-hitter and `Pusher`, as the trainer does by default. |
| Training starts | A third at 0:00, a third from the empty lane before first contact, a third at a fighting wave with both champions near it. **Not built.** |
| Stopping starts | 32 to 48 starts with uneven waves, levels and HP, half in favour of each side (section 10.5), and a final book that stays unread. **Not built.** |
| Success | C1 at two evaluations in a row: a positive earned-gold lead against each of the four timed controllers, with intervals that exclude zero. Beside it, the creep score of both seats, so that mutual avoidance is seen. |
| After success | C2, a fresh attacker on a tenth of the budget, and C3, the exploit list |
| Ceiling | **30 minutes of training:** 170 million agent transitions at the measured everyday speed of 94,000 per second, and 240 million on a free machine. That is about five times what P1b needed. With evaluations 40 minutes, and 4 more for the attacker. |
| Evaluation | Every 20 million agent transitions, greedy, all four controllers. We estimate 30 to 45 s each from today's evaluations of ten-minute games. |
| Stop | At success, at the first plateau past half of the ceiling for a diagnosis, or at the ceiling. No extension without the owner. |

**Why from scratch and not from the agent of P1b.** P1b's 35 million agent transitions are about 6 minutes at the speed of self-play. A warm start would save little, needs new code in the trainer, and would leave open whether a behaviour came from self-play or from farming alone.

**To build first.**

1. The two start books.
2. Evaluation against four controllers in one run. The trainer evaluates against one today.
3. The recorder of the true state per tick, for H-11 to H-14. `attack_timing.py` already rebuilds every tick from `VecEnv.snapshot()`, and it can be the basis.

**Mechanical issues to settle or to state in the report** ([s3_closeout.md](s3_closeout.md) §6).

| Issue | Why it matters for self-play | Recommendation |
|---|---|---|
| O-53, how minions drop a champion that walks away | It sets the price of every trade | Settle it before C is read |
| O-56 and O-51, the towers' targeting rule | Dives are free as it stands | Settle it before C is read, or report dives as an artifact under C3 |
| O-58, kill gold and kill experience | A death is now a fast recall, so agents may seek it | Keep the rule for C, state it, and compare at the boundary to F1 (section 10.7) |

## 11. What we expect from the GPU

| Part | Expectation | Basis |
|---|---|---|
| The environment | Bit-identical on every platform that we build for, and at every thread count | Tested (golden digests on Windows, on Linux and in the browser build, and the thread test) |
| The trainer on the CPU | Bit-identical for a seed, on one machine with one PyTorch build | Tested |
| The trainer on the GPU, same machine and driver | Bit-identical for a seed at the one size we measured. Not known at any other: some GPU kernels add numbers in an order that can vary, and a sum of floats depends on its order. | Measured, and tested at that size |
| The trainer across machines or driver versions | Not expected, and never relied on | |

**Measured on 2026-12-28** on the RTX 3060, with PyTorch 2.14.1 and CUDA 13.0, at 64 games, a rollout of 32, width 128 and 2 iterations. Two runs with the same seed gave bit-identical parameters. So did a resumed run and the unbroken one. Both held in 6 of 6 repeats, over two processes. Two tests in `test_rl.py` pin this at the same size, and they skip on a machine without CUDA.

We do not rely on it at sizes, on machines or under drivers that we have not tested. The method therefore does not depend on it:

- **A result is a distribution over training seeds.** It is never one run. A difference in the last bit grows over thousands of updates into a different agent, much as a different seed would.
- **Outside the tested size, a resumed GPU run is the same run only in the statistical sense.** The saved games, hidden states and generators make the resumed run start from the same point. They cannot make the GPU repeat its arithmetic.
- **Exact comparisons stay on the CPU.** "Train N" equals "train k, save, load, train N − k" is guaranteed by test only there.

## 12. Nothing here tells the agent what to do

The project's rule is that no strategy enters a reward or an action. We checked each proposal against it:

| Proposal | Does it touch reward or actions? |
|---|---|
| Behaviour metrics and counters | No. They are read after the fact, never rewarded, and not in the observation. |
| Start books | No, but they choose where practice happens. We state the share of varied starts in every report, and P1b places the champion at random. |
| Scripted controllers as opponents | No. They are opponents and baselines, never teachers. No agent is trained to copy one. |
| The conversion of λ and the rollout length | No. They change the estimator, not the objective. |
| Kill gold | It changes what the game pays, by a rule of the reference game. That is why it is the owner's decision. |

## 13. Waiting on the owner

- **O-75.** The self-play experiment of section 10.11: its budget, its starts and its pass lines.
- **O-71.** Whether H-8 to H-10 are replaced by H-11 to H-14 as written.
- **O-72.** The thresholds marked `assumed`, other than those of section 10.8, which the owner approved.
- **O-58.** Kill gold and kill experience at the boundary to F1, with the variant of section 10.7 as the first comparison.
