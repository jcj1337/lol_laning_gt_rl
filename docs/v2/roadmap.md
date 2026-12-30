# V2 roadmap

Status: revised 2026-12-28. The owner changed the direction of V2 on 2026-12-27: learning moves forward and runs at every level of mechanical fidelity, in place of waiting for the complete simulator. On 2026-12-28 the owner set the research priority below. Stages S0 to S3 are built and committed on `main`. The first stage of the new sequence, F0, reached its Checkpoint A on 2026-12-27: the learning interface, a small trainer and the benchmark program are built. Checkpoint A.1 was built on 2026-12-28, and the owner approved it for progression the same day. At Checkpoint B1 the benchmark was measured in both profiles, and criteria B1 and B2 passed. At Checkpoint B2 one agent learned to farm the lane alone at the level of the timed scripted last-hitter, in 13 minutes of training. Checkpoint C added minimal self-play and Checkpoint D a first decision evaluation, both on 2026-12-28. The owner accepted F0 the same day and authorized F1 and F1.5 together. Both are finished and accepted for exploratory feasibility. On the evening of 2026-12-28 the owner asked for the whole map at once (D-146). It was built on the branch `v2/full-map` in one session. The owner accepted it for exploratory progression on 2026-12-29, and it was merged into `main` with F0, F1 and F1.5 as the milestone `full-map`.

This page orders the work. [design.md](design.md) says what is built and why. [decisions.md](decisions.md) holds the decisions this page refers to by id. [handoff.md](handoff.md) says where the work stands today. [learning_interface.md](learning_interface.md) holds the F0 design, its success criteria and the benchmark protocol. [research_framework.md](research_framework.md) holds the questions every stage answers, the rules for comparisons, and the criteria to continue, simplify or abandon a stage. [f0_pilots.md](f0_pilots.md) holds the F0 pilots.

Stages named S built the simulator up to the basic-attack lane. Stages named F are the fidelity stages that follow: each adds mechanics and then learns on them. The stages named R and X of the first plan are kept below for their content and are mapped onto the F stages. (V1 used M1 to M6, so V2 avoids the letter M.)

## The research priority, set on 2026-12-28

This is the owner's direction and is agreed (D-102). **The primary long-term objective is macro decision evaluation and counterfactual post-game analysis.** The progressive-fidelity investigation determines how much micro we can reasonably keep while pursuing it.

Mechanical emergence is independently interesting. We do not become attached to detailed mechanical simulation or mechanical RL if their computational or engineering costs become disproportionate to their strategic contribution. Scripted mechanical execution, hierarchical RL, configurable abstractions and other cheaper alternatives stay open at every stage. Explicit criteria say when to continue, simplify or abandon a fidelity level. They are proposed in [research_framework.md](research_framework.md) §7 and wait for the owner.

**Every learning experiment uses the minimum necessary compute.** The owner agreed this on 2026-12-28 as well (D-120). A budget is a ceiling, competency is defined before training, a run stops as soon as it shows it, and exploratory work begins with one seed. An experiment above two hours per seed needs a written justification and the owner's approval. Mechanical RL is an exploratory feasibility investigation, and a scripted executor is the alternative when it costs too much. The rules are in research_framework.md §1.1.

The section below records the change of the day before. The priority sharpens it and does not replace it: the fidelity stages stay, and each is now judged first by whether it changes a macro decision.

## Two dimensions, set on 2026-12-28

This is the owner's direction and is agreed (D-138). The destination is a simulator of several lanes and the whole map, for counterfactual decision analysis and the review of games after they are played. The way there has two dimensions, and **a step on one does not wait for a step on the other.**

- **Mechanical fidelity** is how a fight is carried out: abilities, projectiles, crowd control, champions that differ.
- **Strategic environment** is what there is to decide about: what gold buys, where a champion can go, what is worth contesting, who else may arrive.

| Level | Mechanical fidelity | State | | Level | Strategic environment | State |
|---|---|---|---|---|---|---|
| F0 | Movement, basic attacks, towers | done | | E0 | One lane, gold as a score | done |
| F1 | Mana, a cooldown, one delayed area | done | | E1 | Gold buys items at home | done |
| F2 | Skillshots, dodging | proposed | | E2 | A way out of the lane: river access, sight, leaving and what it costs | built as part of E5 |
| F3 | A full kit, crowd control | proposed | | E3 | Something to leave for: an external objective, an enemy who may arrive | built as part of E5 |
| F4 | Several champions | proposed | | E4 | Several lanes, more than one champion on a side | built as part of E5 |
| | | | | E5 | The whole map: objectives, towers and gold that connect the lanes | built and accepted for exploratory progression 2026-12-29 |

**The order after F1.5.** E2 to E5 were built together (D-146), with one kit for all ten champions. [full_map.md](full_map.md) says what is there and what is simpler than the reference game. A deeper champion is added when a decision under study depends on it.

**Learning inside the map has an order of its own.** The macro curriculum MC0 to MC7 goes from one champion who allocates its time to the whole game ([macro_curriculum.md](macro_curriculum.md)). MC0 is built. MC1 and MC2 were run with learners on 2026-12-29 and missed their pass lines, with a part of conditional timing found in MC2 ([mc1_mc2.md](mc1_mc2.md)). First scripted values exist for MC3, MC4 and MC6 ([macro_results.md](macro_results.md)). 54 more minutes of training and a study of plans that are chosen by playing them out followed the same day ([mc1_mc2_more.md](mc1_mc2_more.md)). The owner then asked for a validation of the environment without training, SEV1 (D-177). It valued five decisions of a strong player's list by playing them out ([sev1.md](sev1.md)). Work has stopped there for the owner's review. Before the next learner we propose to deal with the first deficiencies that SEV1 found (O-94).

**What this changes below.** The stage called F3 held the kit and the economy, and F5 held the jungle, vision and roaming. The economy is now E1, except plates, tower gold, the pushing advantage and Homeguard. F5 is now E2 to E5. The older text of those sections stays as the list of their contents.

**What the lane's engine assumes,** as listed before the full map was built. The full map answers every row of this table in a second state and leaves the lane as it is (D-147):

| Assumption | Where | What a later level needs |
|---|---|---|
| Two teams with one champion each | `State::champions`, one row per team. Commands name a team. | E4: a champion number in commands, and rows per champion |
| One lane along x, and a position is its distance on it | `Tuning`, spawner, the scripts | E2: ground beside the lane with its own bounds. E4: a path per lane and a lane number on waves and towers. |
| Two towers per team | `TOWERS_PER_TEAM` | E4: a table of towers in the ruleset |
| Everything is seen | `observation.cpp` | E2: sight, which the interface applies and the core supplies |
| One area per team | `State::areas` | F2: a list |

Items, waves and constants are rows of the ruleset already. Units, damage, gold and purchases do not ask where a lane is.

## What changed on 2026-12-27, and why

The first plan built the whole simulator (S4 abilities, S5 economy), froze the ruleset, and only then ran self-play (R2, R3). It put learning last because a claim about rediscovered strategies needs a frozen and validated game (design rule 6, decision D-35).

The owner's new direction keeps that rule for claims and drops it for learning:

- **The long-run aim is wider.** We want a simulator that can evaluate strategic decisions by counterfactual simulation, and in time support a post-game macro advisor. We are also interested in whether agents discover mechanical behaviour: spacing, tethering, trading on a last hit, dodging, ability sequencing and punishing cooldowns.
- **Fidelity is not given up on an assumption.** Design.md §4.1 assumed that compute decides how much mechanical detail can be learned. That was a guess. We now measure it: at each level of fidelity we find out what this machine (an RTX 3060 with 12 GB, nights of 6 to 8 hours) can simulate and learn.
- **Learning comes forward.** Each fidelity stage ends with benchmarks and training on that stage's game, so a problem with the trainer or the compute shows up at the cheapest stage and not after the last.

What stays the same: the engine has no concept of a strategy, every constant has a provenance, validation outcomes never set a value, each ruleset is hash-frozen before the first self-play run that uses it, and nothing enters `docs/findings.md` without a pre-registration and an independent audit. Results from the fidelity stages are feasibility results about the simulator and the method. They are labelled exploratory.

Decision D-90 records the change and supersedes D-35. D-91 to D-101 hold the choices that follow from it.

## Status

| Stage | Name | Status |
|---|---|---|
| S0 | Foundations and feasibility gates | Engineering done. All three gates passed on 2026-12-12. Left with the owner: the dossier review H0 (D-14 is kept provisionally, unverified) and the `v1-final` tag. |
| S1 | Walking skeleton | Built 2026-12-14, committed to `main`. The owner accepted review H1 for progression. Not yet done: the tag. See [walkthroughs/s1.md](walkthroughs/s1.md). |
| S2 | Waves and towers | Built 2026-12-14, committed to `main`, closed out 2026-12-15. The owner approved review H2 provisionally. Not yet done, all with the owner: the comparison with real play, the tag. See [walkthroughs/s2.md](walkthroughs/s2.md) and [wave_results.md](wave_results.md). |
| S3 | Champion basics and farming | Built 2026-12-15, committed to `main`. `v2/tools/accept_s3.sh` passes on Windows and in a Linux container. Continuous integration ran on it once: Linux passed, Windows failed while unpacking Clang. That is fixed on the F0 branch, where both jobs pass. The closeout investigation of 2026-12-27 is in [s3_closeout.md](s3_closeout.md). Not yet done, all with the owner: review H3, the decisions of s3_closeout.md §6, the tag. See [walkthroughs/s3.md](walkthroughs/s3.md) and [lane_results.md](lane_results.md). |
| F0 | Learning on the basic-attack lane | **Checkpoint A reached 2026-12-27** on the branch `v2/f0-checkpoint-a`: learning interface, trainer, benchmark program, tests. **Checkpoint A.1 built on 2026-12-28**: start books, saved games, diagnostics, controllers with an agent's timing, the full benchmark suite, the pilot plan. **Checkpoint B1, 2026-12-28**: the benchmark is measured in both profiles. **Checkpoint B2, 2026-12-28**: pilots P1a and P1b passed, and the agent of P1b met the line of P1c without training. **Checkpoint C, 2026-12-28**: self-play from that agent met C1 on one seed. **Checkpoint D, 2026-12-28**: ten decisions valued, and F0 closed out for review. See [walkthroughs/f0.md](walkthroughs/f0.md). |
| F1 | Resources and a first area ability | **Done on 2026-12-28.** The Orb moves five of eight decisions, and one self-play pilot learned to use it. See [f1_orb.md](f1_orb.md) and [walkthroughs/f1.md](walkthroughs/f1.md). |
| F1.5 | A minimal economy (environment level E1) | **Done on 2026-12-28.** Eight items. A full purse raises the value of going home, a shop moves few other decisions, and nothing was trained because the gate was not met. See [f1_5_economy.md](f1_5_economy.md) and [walkthroughs/f1_5.md](walkthroughs/f1_5.md). |
| F2 | Skillshots and dodging | proposed |
| F3 | The full kit | proposed |
| F4 | Champion archetypes and asymmetric matchups | proposed |
| E2 to E5 | River access, objectives, jungle, more lanes, the whole map (F5 of the first version) | Built on 2026-12-29, accepted by the owner for exploratory progression the same day, on `main` since the tag `milestone/full-map` |
| SEV1 | Strategic Environment Validation: do macro decisions matter, change with the scene and pay with what a player can see? | **Done on 2026-12-29** on the branch `v2/mc1-mc2`, waiting for the owner's review. Five experiments, 63 claims, no training. [sev1.md](sev1.md) has the report, the list of deficiencies and the choice of scenarios for a learner, [walkthroughs/sev1.md](walkthroughs/sev1.md) the code and the statistics. |
| C | Pre-registered campaigns | proposed. One may follow any F stage whose game the owner declares frozen. |
| A | Counterfactual evaluation of decisions | The primary long-term objective. Proposed. A first small experiment is done, F0 Checkpoint D. SEV1 built a tool that branches any scripted game of the full map (`v2/studies/sev1/playout.py`). |
| X2, X3 | Human vs Agent, Human vs Human | not started |

## The revised sequence

```mermaid
flowchart TD
    S3["S0 to S3, built<br/>waves, towers, a champion<br/>with basic attacks"]
    F0["F0 Learning on the<br/>basic-attack lane"]
    F1["F1 Mana, a cooldown,<br/>a first area ability"]
    E1["F1.5 (E1) Items<br/>bought at home"]
    E2["E2 River access,<br/>sight, leaving the lane<br/>(built with E5)"]
    E3["E3 External objectives,<br/>jungle arrivals<br/>(built with E5)"]
    E4["E4 and E5 Several lanes,<br/>the whole map, built,<br/>then MC0 to MC7 inside it"]
    F2["F2 Skillshots, projectile<br/>blocking, dodging"]
    F3["F3 The full kit,<br/>crowd control"]
    F4["F4 Champion archetypes,<br/>asymmetric matchups"]
    CAMP["C Pre-registered campaign<br/>on a frozen game"]
    ADV["A Counterfactual evaluation<br/>of decisions, toward a<br/>post-game advisor"]
    X2["X2 Human vs Agent"]

    S3 --> F0 --> F1 --> E1 --> E2 --> E3 --> E4
    F1 -.->|"when a decision needs it"| F2 --> F3 --> F4
    F0 -. "the trainer, the benchmarks and<br/>the policies carry forward" .-> F1
    F3 --> CAMP
    E3 --> CAMP
    F0 -. "small tests of the method,<br/>from Checkpoint D" .-> ADV
    E1 --> ADV
    E4 --> ADV
    F3 --> X2

    G{{"After every stage: the owner's review.<br/>Continue, simplify or abandon."}}
    F0 -.- G
    E1 -.- G
    E2 -.- G
    E3 -.- G
```

These are proposed stages. The boundaries below are our engineering judgment and the owner may move them.

### The fidelity loop: what every F stage does

```mermaid
flowchart LR
    B["1 Build the mechanics<br/>as data-driven parts,<br/>with tests and a walkthrough"]
    R["2 Owner's review in the viewer.<br/>Exploit audit of the new rules."]
    Z["3 Freeze the stage's ruleset<br/>by hash"]
    M["4 Benchmarks:<br/>ticks, steps and transitions<br/>per second, memory"]
    T["5 Small tasks with known optima,<br/>then self-play pilots. Each stops<br/>at competency or at its ceiling"]
    Q["6 Answer the persistent questions<br/>PQ-1 to PQ-7<br/>and the stage's own questions"]
    D{"7 Checkpoint with the owner"}

    B --> R --> Z --> M --> T --> Q --> D
    D -->|"continue"| NEXT["Next stage,<br/>at full fidelity"]
    D -->|"simplify"| ABS["Give the mechanic to a script,<br/>a hierarchy or an abstraction,<br/>as a named variant,<br/>and measure what is lost"]
    D -->|"abandon"| DROP["Next stage,<br/>without the mechanic"]
    D -->|"an exploit carries the result"| FIX["Owner's decision on the rule,<br/>with reference evidence"]
    ABS --> M
    FIX --> B
```

**The questions.** Every stage answers the same persistent questions in writing, PQ-1 to PQ-7: decision relevance, cost, learnability, behaviour, transfer, substitutability and evaluation validity. [research_framework.md](research_framework.md) §2 defines them, and its §2.3 maps the six questions that stood here. The answers go into the longitudinal matrix of its §6. Each stage also answers questions of its own, listed under "What becomes testable" in its section below. Behaviours are stated as hypotheses in advance and checked first against the stage's exploit list.

**The outcome.** The checkpoint ends in continue, simplify or abandon, by the proposed criteria of research_framework.md §7. The owner decides.

**Approaches we may try at any stage, none of them a commitment.** Scripted mechanical execution, hierarchical policies and configurable abstractions are standing alternatives. The criteria can select them at any checkpoint, and none is a last resort after learning has failed. PQ-6 tests whether they give the same decision values as learned play.

| Approach | The question it answers | When it would be tried |
|---|---|---|
| Curriculum: starts beside the wave, a single task before the lane, a weaker opponent first | Is exploration, not capacity, the obstacle? | When a random policy never earns the first reward |
| Parameter sharing: one network for both seats, and from F4 one network for every champion with the champion as an input | Does shared experience speed learning, and does it blur matchups? | From F0 (seats) and F4 (champions) |
| Transfer between stages: warm starts with new inputs and outputs initialized to do nothing | PQ-5 | At every stage from F1 |
| Hierarchical policies: a slow policy that picks an intent and a fast one that executes | PQ-6. Does credit over minutes need a slower clock? | A standing alternative: when a checkpoint selects simplify, or when wave-level behaviour pays in scripted studies and does not appear in training |
| Scripted mechanical execution under a learned policy, for example a scripted last-hit executor | PQ-6. Can macro decisions be learned and evaluated without learned mechanics? It removes mechanical discovery, so it says nothing about PQ-4 for that mechanic. | A standing alternative: when a checkpoint selects simplify, or earlier if the test is cheap. Always a named variant outside the base interface (D-97). |
| Configurable abstractions: a mechanic replaced by a simpler rule, chosen in data | PQ-6. Which decisions survive the simpler rule? | A standing alternative, on the same terms. An abstraction may remove computation and may not remove a decision (design rule 8). |
| Opponent sampling from past snapshots, and methods that aim at an equilibrium | Does self-play cycle? | When exploitability is high |

### Modularity and controlled comparisons

PQ-1 needs mechanics that can be switched off without a second code path. Research_framework.md §4 holds the rules for a comparison and the short list we foresee. Decision D-92 sets the rule for the engine:

- A mechanic is switched by data, never by a flag in the tick. An ability that is not in a champion's kit does not exist for that game. A resource with a cost of zero is inert.
- Each stage has its own ruleset file with its own hash. A stage's comparison variant is a ruleset file too, labelled `intervention` (design rule 3).
- Earlier stages stay runnable from the current engine only where that falls out of the data. We do not keep old code paths alive for them. Reproducing an old stage exactly means checking out its tag (design.md §4.9).

### Champions as data, abilities as reusable parts

The first plan had one champion with four hand-written abilities. From F1 an ability is a row of data built from a small set of parts (decision D-93):

| Part | Choices |
|---|---|
| Cast | Target: a point, a direction, a unit, or none. Range, cast time, mana cost, cooldown, whether a windup can be cancelled. |
| Delivery | At once. After a delay at a marked area. A projectile that follows its target. A projectile that flies in a line and stops at the first unit it meets. A cone. |
| Shape | Circle, line with a width, cone. |
| Effect | Damage, slow, stun, knockback, a dash of the caster, an object left on the ground. |

A champion is a set of base statistics and a kit of such rows. Identical mages are the first controlled setting, and nothing in the engine assumes them. The parts are physical: none of them names a tactic. The engine code for a part is written when the first ability needs it, not before.

### F0: learning on the basic-attack lane

**Objective.** Find out what it costs to simulate and learn the S3 game, and whether farming, spacing and wave contact are learned from the gold difference alone.

**Scope.** The S3 engine, unchanged. The learning interface, the trainer, the benchmark program, scripted opponents through the interface, the measures of competence.

**Exclusions.** No new mechanic. No claim about trading, diving or kills: a death costs only time at S3 and a tower can be dodged for free ([s3_closeout.md](s3_closeout.md) §5).

**Checkpoints.** The criteria are in learning_interface.md §8. The pilots of B and C are in [f0_pilots.md](f0_pilots.md), and the experiments of D are in research_framework.md §3.

| Checkpoint | Content | State |
|---|---|---|
| A | Design, interface, trainer, benchmark program, tests | Reached 2026-12-27 |
| A.1 | Review items that come before any long run: running games saved in checkpoints (O-63), larger benchmark batches, a separate measurement of the interface's overhead, start variation and held-out evaluation scenarios, diagnostics, fair comparisons with the scripted controllers, the F0 walkthrough ([walkthroughs/f0.md](walkthroughs/f0.md)) | Built on 2026-12-28. Approved for progression by the owner the same day. |
| B1 | Benchmarks in both profiles, the rules of minimum necessary compute, and a recommendation for the first three pilots (f0_pilots.md §10.8) | Measured on 2026-12-28 in both profiles. Approved by the owner the same day. |
| B2 | Farming alone against the scripted last-hitter's score: pilots P1a, P1b and P1c, one seed each | Done on 2026-12-28, waiting for the owner's review. P1a missed, was repaired and passed. P1b passed. P1c was met by the agent of P1b without training (f0_pilots.md §10.9 and §10.10). |
| C | Self-play pilots: competence against the scripted controllers, exploitability, the artifact check, the cost estimate for F1 | Done on 2026-12-28, one seed. Accepted by the owner for exploratory feasibility ([f0_selfplay.md](f0_selfplay.md)). C1 met from the agent of B2, and not from scratch. C2 not run. C3: no exploit carries the result. |
| D | Small exploratory counterfactual decision experiments on a handful of saved states. They test the evaluation method (PQ-7) and give the reference values for F1. They make no claim about the game. | Done on 2026-12-28, waiting for the owner's review ([f0_decisions.md](f0_decisions.md)). The method works. Its weak part is the policy that plays on. |

**Owner decisions it depends on.** The ones of s3_closeout.md §6. The owner settled O-53, O-56 and O-58 before Checkpoint C (D-131).

### F1: resources and a first area ability

**Built smaller than the scope below** ([f0_decisions.md](f0_decisions.md) §14, D-136 and D-138): the Orb, mana and a cooldown, valued with scripts before anything was trained. The buffered command and general spell entities were not needed. Results are in [f1_orb.md](f1_orb.md).

**Scope.** Mana and its regeneration, cooldowns, ability ranks on a fixed order, the ability parts for a delayed area (the Orb of design.md §9.3), the one buffered command (D-87), spell entities in the state.

**Kill gold and kill experience are built.** The owner moved them ahead of self-play and of any ability (D-131), so F1 begins from a game that has them.

**What becomes testable.** Spending a resource on the wave or on the enemy, aiming at where a target will be, mana held back for a threat.

**Comparisons.** F1 with the ability on and off, which answers PQ-1 for the ability. F1 with mana free runs only if the ability changes a decision. Details and costs are in research_framework.md §4.

**Contains from the first plan.** S4a.

### F1.5: a minimal economy (E1)

**Built.** Starting and passive gold, eight items at the fountain, components that count toward the finished item, six places in the bag ([walkthroughs/f1_5.md](walkthroughs/f1_5.md), D-142). A recall has no reward of its own.

**What became testable.** Recall timing around a purchase, and whether being ahead in gold turns into being ahead in fights. Results are in [f1_5_economy.md](f1_5_economy.md).

**Left for later.** Plates, tower gold, the pushing advantage, Homeguard, selling, potions.

### F2: skillshots and dodging

**Scope.** A projectile that flies in a line, hits the first unit in its path and can be blocked by minions. Champion movement during enemy cast times. This is where the observation delay and the aim resolution matter most, so the comparison of a finer grid, a continuous angle and "a unit plus an offset" runs here (O-10).

**What becomes testable.** Dodging by reaction and by prediction, standing behind minions, casting when the target is committed to a windup.

**Not in the first plan.** The mage's kit had no line skillshot. It enters as a general part because most champions of the reference game have one.

### F3: the full kit

**Scope, first half.** Several abilities on one champion: a cone with knockback, a stun through an object, a slow, a unit-targeted burst gated by level. Crowd control as states of a champion.

**Scope, second half.** Items from a fixed list bought at the fountain, plates, tower gold, the minion pushing advantage, homeguard. The viewer's scenario editor and replay branching.

**What becomes testable.** Ability sequences, punishing a cooldown seen earlier (hypothesis H-7), burst thresholds, recall timing around purchases.

**Contains from the first plan.** S4b to S4d and S5, with S5's studies of which strategies a script can perform and whether they pay (levels L1 and L2 of design.md §15.1). The owner moved the economy to directly after F1 (O-59, D-138). The research priority adds a second reason, because we expect recall decisions to change most when gold buys items (research_framework.md §2.2).

### F4: champion archetypes and asymmetric matchups

**Scope.** Two or three further champions built from the same parts, chosen to differ in range, mobility and damage pattern. One policy with the champion as an input, against one policy per champion.

**What becomes testable.** Whether learned spacing and trading change with the matchup, whether a policy trained in one matchup transfers to another.

**A future research link.** Our separate drafting project learns champion representations and matchup associations from game data. They may later serve here in two ways: as an input that tells a shared policy which champion it plays and faces, and as a guide to which archetypes are worth building. That is recorded as an opportunity (O-60). V2 takes no dependency on that project, and a predictive association from match data never becomes a rule or a value of the simulator: the provenance classes of design rule 3 do not include it.

### E2 to E5: river access, objectives, jungle, more lanes (F5 of the first version)

**Scope.** Ganks as simulated arrivals, wards and sight, leaving the lane and what it costs, per design.md §17. This stage changes what an observation hides, so memory begins to matter beyond cooldowns.

**Contains from the first plan.** X1.

**Built on 2026-12-29** as one step ([full_map.md](full_map.md)). Ganks are real arrivals of the other nine champions. What is left out, such as sweepers, control wards and crowd control, is listed there in §5.

### C: pre-registered campaigns

A campaign is how a result becomes a finding. It needs a game the owner has declared frozen, the scripted studies of that game, detectors fixed in advance, a hashed pre-registration and an independent audit. The content of the first plan's R2 and R3 applies unchanged. A campaign can follow F3 (the mirror lane, complete) or a later stage.

### A: counterfactual evaluation of decisions

The primary long-term objective. A snapshot of a game is branched, one side follows an alternative plan for a set time, and the paired difference in outcome values the decision (architecture.md §3.4). With trained agents as the players of both branches, this is the core of a post-game advisor: "from this state, recalling was worth this much more than staying". It needs a game faithful enough that the answer means something, which is what the fidelity stages measure. The application is not scheduled. SEV1 says what one moment of a game costs: luck spreads a plan's lead by 510 to 930 gold, so 100 to 330 futures of each plan are needed to know it to 100 gold, five to twenty seconds of computing for each plan ([sev1.md](sev1.md) §8.4). Its method is tested in small from F0 Checkpoint D, and the same decision set is repeated at each later stage (research_framework.md §3).

## How the first plan maps onto the new one

| First plan | Now |
|---|---|
| S4a Orb | F1 |
| S4b to S4d | F3, first half |
| S5 economy, the L1 and L2 studies, the ruleset freeze | F3, second half. A freeze now happens at every stage, for that stage's ruleset. |
| R0 learning interface | F0, Checkpoint A. Built. |
| R1 trainer and feasibility gate | F0, Checkpoints A and B. The gate G1 is criterion B1 to B4 of learning_interface.md. |
| R2 pilots and pre-registration | The pilots run at every F stage. The pre-registration belongs to a campaign, C. |
| R3 baseline campaign | C |
| R4 robustness and architectures | Within each F stage (PQ-1, PQ-5 and PQ-6) and within a campaign |
| X1 jungle and vision | E2 and E3 |
| X2, X3 | Unchanged, after F3 |

The first plan's dependency graph, for the record:

```mermaid
flowchart TD
    S0["S0 Foundations<br/>and feasibility gates"]
    S1["S1 Walking skeleton"]
    S2["S2 Waves and towers"]
    S3["S3 Champion basics<br/>and farming"]
    S4["S4 Abilities"]
    S5["S5 Economy and full lane<br/>ruleset frozen here"]
    R0["R0 Learning interface"]
    R1["R1 Trainer on single-agent tasks<br/>feasibility gate"]
    R2["R2 Pilots and<br/>pre-registration"]
    R3["R3 Baseline campaign"]
    R4["R4 Robustness and<br/>architectures"]
    X1["X1 Jungle and vision"]
    X2["X2 Human vs Agent"]
    X3["X3 Human vs Human"]

    S0 --> S1 --> S2 --> S3 --> S4 --> S5
    S3 --> R0
    R0 --> R1
    S5 --> R2
    R1 --> R2 --> R3 --> R4
    R3 --> X1
    R3 --> X2
    X2 --> X3

    G0{{"Gates: GPU training speed,<br/>engine speed, native and browser replay"}}
    G1{{"Gate: small tasks solved,<br/>measured training speed"}}
    A1(["Audit"])
    A2(["Audit"])
    A3(["Audit"])
    A4(["Audit"])
    S0 -.- G0
    R1 -.- G1
    S2 -.- A1
    S5 -.- A2
    R1 -.- A3
    R3 -.- A4
```

The sections of the first plan follow, unchanged except for corrections of fact, because their scopes, validation lists and risks still describe the work each F stage contains.

## Rules for every stage

- A stage ends with all its acceptance criteria met, the owner's review done, a walkthrough written (see [workflow.md](workflow.md)), and a tag.
- Each stage starts by writing its tests and its acceptance script. The script is what a reviewer reruns.
- A stage that changes a ruleset value or a mechanic records the change in decisions.md under the classification of design.md §3.
- Performance is measured at every stage on the same benchmark scene, and the numbers go in the walkthrough with their run count, their spread and what limits them.
- The native-against-browser digest comparison runs in continuous integration from S1 on.
- Scripted controllers grow with the simulator. Each stage from S3 on adds what its mechanics need, and each controller has a measured quality.

## S0: foundations and feasibility gates

**Objective.** Settle the facts the rest of the plan assumes: this GPU can train a recurrent policy fast enough, a compiled engine keeps clear of that limit, replays agree between the native and browser builds, and the reference values are good enough to start.

**Scope.** The development environment, four throwaway spikes, the mechanics dossier, continuous integration. No game rules beyond what a spike needs.

**Exclusions.** No real minion AI, no champion, no viewer beyond dots on a canvas.

**Dependencies.** None. The owner's answers to D-13, D-14 and D-15 help but do not block the spikes.

**Deliverables.**

1. The environment, written into handoff.md as it is set up:
   - The Visual Studio build tools (Microsoft compiler, CMake, Ninja), a pinned Clang, a pinned Emscripten SDK.
   - A separate virtual environment for V2 with a CUDA build of PyTorch and pybind11.
   - The build directories set outside the OneDrive-synced tree. `git config core.longpaths true`.
   - For the first round of spikes only: rustup with a pinned toolchain and maturin. The Rust toy stays under `v2/spikes/rust` as the comparison baseline.
   - `.gitattributes` that pins line endings and marks binary fixtures. `.gitignore` entries for build output, compiled extensions and `v2/viewer/node_modules`.
2. The `v2/` workspace: the CMake project with its presets, a Python build that runs it (scikit-build-core, D-42), a `lanesim` package that imports, a Vite app that loads the WebAssembly module.
3. **GPU spike.** PPO with a GRU policy and a separate value network on synthetic observations of the planned shape and batch size, on the RTX 3060. It reports samples per second for inference and for the update, and what limits each.
4. **Engine spike.** A toy scene of 60 entities that move, pick the nearest enemy within a range, separate when they overlap, and exchange projectiles, stepped at fixed capacity with no allocation. It uses every class of arithmetic the engine will use: division, square root, normalization, comparisons, the fractional timers.
5. **Determinism spike.** The toy scene run for 30,000 ticks natively and in the browser build, with a state digest every 100 ticks. The lint that bans non-reproducible float functions is in place.
6. **Batching spike.** N copies of the toy scene stepped from Python on engine-owned threads, with observations written into shared arrays and the final observation of a finished game returned separately.
7. The mechanics dossier: every "wiki" value in [reference_mechanics.md](reference_mechanics.md) checked by eye, unknowns sourced, lane distances measured, and a list of the low-level measurements the owner will take in practice mode.
8. Continuous integration: the C++ tests on two compilers, the same tests under AddressSanitizer and UndefinedBehaviorSanitizer, the threaded tests under ThreadSanitizer on Linux, the lint, the browser-build test run under Node, the V2 Python tests, and the V1 suite. V1 tests that pin trained weights are marked as bound to the reference machine.
9. **The C++ repeat of the spikes** (added 2026-12-12, done). The engine, determinism and batching spikes ported to C++20 in `v2/spikes/cpp`, measured against the Rust toy in alternating runs, with sanitizer runs and a walkthrough for the owner ([walkthroughs/s0_cpp.md](walkthroughs/s0_cpp.md)).
10. The tag `v1-final` on the last V1 commit, when the owner says the V1 tree is committed.

**Validation.** Each benchmark follows a fixed procedure: release build, warm-up, at least five runs, median and spread reported, and a profile that names what limits the number.

**Acceptance criteria.**

- Gate G0a (GPU): the spike reaches at least 30,000 samples per second end to end. Between 10,000 and 30,000 the plan continues with the budget in design.md §4.1 scaled down and recorded. Below 10,000 the owner and the agent revisit the network size and the research staging before S1.
- Gate G0b (engine): at least 100,000 ticks per second on one core for the toy scene (hypothesis H-3). The real engine will be several times slower than the toy, and it needs 40,000 to stay clear of the GPU limit. Below 40,000 on the toy, decision D-15 reopens.
- Gate G0c (replay): native and browser digests agree at every checkpoint (O-16). If they do not, the fallback of design.md §5.5 is chosen and recorded.
- The batching spike steps at least 256 games from Python with no per-step Python loop over games.
- The owner has reviewed the dossier, decided D-14, and answered O-17.

**Performance.** G0a is the real compute gate. The engine gates are ceiling checks.

**Human review H0.** The owner reads the dossier and corrects it from experience, decides the patch pin and the excluded systems, says which strategies a 1v1 mid lane without a jungle really shows, and reads the C++ spike with its walkthrough as a first exposure to the engine's layout. The walkthrough has exercises.

**Risks and open decisions.** D-13, D-14, D-35, D-41 to D-45, O-13, O-17, O-20, O-21. The main risk is spending too long on spikes. Each spike is throwaway code with a budget of one session.

## S1: walking skeleton

**Objective.** A thin slice through every layer: the engine advances a lane where minions spawn and walk, Python can step it, the browser can show it, and a replay reproduces it in both.

**Scope.**

- The state layout of design.md §5.3 and the tick pipeline of §5.4, with empty phases where rules are missing.
- Ruleset loading from TOML with provenance fields, the canonical hash, the mechanics version.
- Lane geometry. Minion spawning on the reference schedule, with fractional timers. Marching.
- Snapshot, restore with validation, state digest.
- The replay format: versioned, with the ruleset embedded. Record and playback.
- Python bindings for one game. WebAssembly bindings for one game.
- Viewer v0: draws the lane and the minions, with pause, single step, speed control, and interpolation between ticks for drawing.

**Exclusions.** Combat, towers, champions, gold.

**Dependencies.** S0.

**Deliverables.** The engine libraries under `v2/engine` with their CMake project, the `lanesim` package with `reset`, `step`, `snapshot`, `restore` and `digest`, the viewer app, and the first tests.

**Validation.**

- Determinism: two runs give equal digests at every tick. A restore at tick n continues to the same digests.
- Replay: a recorded game plays back to the same digests in Python and in the browser, and a session recorded in the browser replays in Python.
- Symmetry: the mirrored state of side A equals the state of side B at every tick, bit for bit.
- Timing: the first waves reach x = 0 at the time the dossier gives.
- Property test: random capacities and spawn schedules never crash, and exceeding capacity is reported.
- Layout: compile-time size and padding assertions pass on both targets.
- Safety: the whole C++ test suite passes under AddressSanitizer and UndefinedBehaviorSanitizer, natively and as WebAssembly, and the canary test shows the sanitizers catch deliberate errors. The lint reports no banned float function.

**Acceptance criteria.** All tests above pass in continuous integration. The viewer shows two waves meeting at the midpoint. A replay made in Python loads in the viewer.

**Performance.** Record ticks per second for a lane with marching minions as the baseline for later stages.

**Human review H1.** The owner runs the viewer, steps through ticks, and reads the state layout. The walkthrough explains the layout and the tick pipeline.

**Risks.** The state layout is the decision that is most expensive to change later. The walkthrough for this stage must explain it fully, and the owner should challenge it here.

**Result (2026-12-14).** Built as specified, with these differences, each recorded in decisions.md.

- The state names its entities by a serial that is never reused, in place of a generation counter per slot (D-47), and each team fills its own slots (D-48).
- With no champions, the one command is a sandbox tool that places a minion (D-52). Replays record it.
- A minion that walks the whole lane is removed at the far end, as a placeholder until S2 (D-53).
- The property test varies wave sizes and spawn schedules against the fixed capacity of 48 minions per team. The capacity itself is a compile-time constant and is not varied.
- "All tests pass in continuous integration" is not met yet. The workflows are written and have not run, because nothing has been pushed. The same checks pass when run by hand, on Windows and in a Linux container.
- The viewer shows two waves meeting at the midpoint, and loads replays made in Python.
- The timing check passes, but it is circular: the spawn distance is an assumed value chosen so that the first waves meet 24 s after spawning, and the 24 s is a recollection. The check becomes evidence only when the lane is measured.
- "A session recorded in the browser replays in Python" was shown with the browser module driven under Node.

The validation table and the measured speed are in [walkthroughs/s1.md](walkthroughs/s1.md) §10.

## S2: waves and towers

**Objective.** Minion waves that fight, die and push by the reference rules, with towers, and no champions. This stage tests hypotheses H-1a to H-1c.

**Scope.**

- Three minion types with stats, upgrades over time, and the siege cadence.
- Target selection by the reference priority list, the acquisition range, re-evaluation.
- Basic attacks with windup, melee hits and ranged projectiles. Damage, mitigation, the minion-on-minion bonus, the last-hit grace, death.
- Soft separation between minions (O-4).
- Towers: targeting priority, fixed-share damage to minions, HP. The inner tower as an indestructible backstop.
- Viewer v1: entity inspection, overlays for ranges and target lines, a wave-position plot over time, a tool that removes or damages chosen minions by hand.

**Exclusions.** Champions, gold, experience, plates, the pushing advantage.

**Dependencies.** S1.

**Deliverables.**

1. The combat, targeting and tower modules, and viewer v1.
2. **The wave model note.** A short worked model of surplus, fight position, arrival offset and the tower, with numeric predictions for H-1a to H-1c. It is written before the scenarios run.
3. **The calibration list and the validation list,** written before any value is tuned (design rule 5).
   - Calibration targets are low-level: shots to kill, time for waves to meet, attack timings and missile speeds measured in the reference game's practice mode.
   - Validation targets are wave-level: how large a wave can be held near a tower, how long a stack takes to crash, where the fight restarts after a crash. The owner supplies these from experience.
4. **The wave validation book.** Scripted scenarios, each with its expectation written first.
5. **The sensitivity sweep.** The validation book run across a range of each undocumented value (re-evaluation interval, separation strength, windups, missile speeds), with a table of which outcomes change.

**Validation.**

- Every calibration target is met.
- Symmetric waves stay near the midpoint for many waves (H-1a).
- The wave-position plot after a one-time surplus is compared with the model note's prediction (H-1b, H-1c).
- Each validation target is reported as met or missed. A miss gets an investigation with a written conclusion. It never gets a tuned value.
- Invariants and conservation checks from design.md §15.3 run in every scenario.

**Acceptance criteria.**

- Every calibration target passes.
- Every validation target has a recorded result.
- Each changed value has a classification in decisions.md, and none was set from a validation target.
- The sweep table exists, and the walkthrough says which wave outcomes depend on a guessed value.
- The independent audit has run, and its findings are answered.

**Performance.** Measure the benchmark scene at realistic entity counts (about 40 minions, 20 projectiles). Target: above 40,000 ticks per second per core, with the measured number recorded.

**Human review H2.** This is the most important review of the simulator. The owner watches waves for an extended session, uses the hand tool to thin waves and see what follows, takes the practice-mode measurements, and states what looks wrong.

**Audit A1.** An independent agent checks the wave mechanics against the dossier and looks for values tuned toward outcomes.

**Risks.** The reference does not document the re-evaluation interval or spreading. If the validation targets cannot be met by any value in the plausible range, that is a finding to record, and possibly a missing mechanic to look for in the reference. It is not a reason to add a rule.

**Result (2026-12-14).** Built as specified, with these differences, each recorded in decisions.md (D-59 to D-72).

- The reference values came mostly from the game's own data files, which the roadmap did not foresee. Several dossier values were wrong.
- The model note is [wave_model.md](wave_model.md), with the calibration and validation lists in its §4 and §5. Its predictions were written before the engine ran a scenario. The book, the results and the sweep are in [wave_results.md](wave_results.md).
- "Every calibration target is met" holds in this sense: each has a test that computes the expected number from the ruleset. No target has been measured in the reference game yet. That is for the owner in practice mode.
- "Every validation target has a recorded result" is not met. The owner has not yet supplied the validation targets. The page lists the questions and what the engine does.
- No value was set from a wave outcome, which the audit confirmed. Five of seventeen predictions were missed and stand as missed.
- Viewer v1 has everything the scope lists, and a scenario library on top, which the owner asked for.
- The benchmark scene has 43 minions and 15 projectiles and steps at about 177,000 ticks per second on one core, measured on a machine in use.
- The audit A1 ran. Its report is `artifacts/v2/s2/audit_a1_2026-12-14.md`. It found no critical defect and no tuned value, and it corrected how the wave study was reported. The walkthrough lists each finding with its answer. Three are open.
- The Linux checks and continuous integration did not run on S2 at the time. Continuous integration first passed its Linux job on 2026-12-15, on the commit that holds S3.

**Closed out (2026-12-15).** The owner approved H2 provisionally after looking at the viewer, so that S3 could start. What that approval does not cover is recorded here so that it is not lost: nothing in the ruleset has been measured in the reference game, the owner's wave-level validation targets have not been supplied, and the practice-mode checks of handoff.md are open.

- Continuous integration failed on the S2 commit because GCC rejects an int added to a size_t in two tests. Both are fixed. The three GCC presets, ThreadSanitizer and the Python module under AddressSanitizer pass in a `gcc:14` container. It passed there on the commit that holds S3.
- The three open findings of audit A1 are closed: tests for the two rules that survived mutation, the wave book inside the acceptance script in a mode that writes nothing, and a decision entry for the small constants in code (D-73, D-74).
- [targeting_review.md](targeting_review.md) compares the engine's target selection with what is documented about the reference, including a 2016 developer post the first collection did not have. It changes no rule. It adds ten open questions (O-35 to O-44) and a measurement for each. The main one: no source says which enemy the three casters of a later wave shoot, and the wave results rest on focused fire.

## S3: champion basics and farming

**Objective.** A champion that moves, attacks and farms under human or scripted control, with gold, experience, death and recall. The first playable lane.

**Scope.**

- The command model of design.md §9.2: move, attack, stop, continue, recall, with persistence and the single buffer.
- Champion basic attacks with windup, cancel, projectile, and the attack timer as a separate field.
- Gold for the killing hit, with the credit rule of design.md §5.4. Experience by range. Levels and base stat growth.
- Minions and towers targeting champions: the call for help with its exact triggers, the tower switch rule, the tower damage ramp.
- Death, respawn timers, the fountain and its defence, regeneration, homeguard, recall with interruption, walking back.
- Decision on champion-minion collision (O-3).
- Visibility and the observation delay buffer in `engine/obs`, compiled for the browser, so the viewer can show a human what an agent sees.
- `engine/bots`: a last-hitter, a pusher, a passive player that stays at its tower, a player that stands still. A search-based last-hit oracle for measuring them.
- Viewer v2: human control with mouse and keyboard, the heads-up display (HP, gold, experience, creep score), a scripted opponent, an option that applies the agents' decision interval and observation delay to the human.

**Exclusions.** Abilities, mana, items, plates.

**Dependencies.** S2.

**Validation.**

- Reference scenarios: the level-1 last-hit window on each minion type, kill credit on a shared tick (O-18), the tower shots a champion can take at level 1, respawn and recall times.
- A test that no command sequence attacks faster than attack speed.
- The scripted last-hitter's creep score, as a fraction of the oracle's, is a regression value.
- Hypothesis H-2, with its 90 s threshold.
- Symmetry and determinism with two scripted champions.

**Acceptance criteria.** The tests above pass. The owner has played ten minutes against a scripted opponent, and every mechanic the owner found unlike the reference in a way that matters to laning has a recorded decision.

**Performance.** The benchmark scene now includes two scripted champions and observation building.

**Human review H3.** The owner plays. Things to judge by feel: last-hit timing, attack cancelling, how minions respond to being attacked near them, tower aggro. The owner also checks the kill-credit rule against the reference in practice mode.

**Risks.** Feel is subjective. The review produces a written list, and each item ends as a correction, a calibration, a simplification or "matches the reference".

**Result (2026-12-15).** Built with these differences from the scope above, each recorded in decisions.md (D-75 to D-89). Committed to `main` on the same day. The closeout investigation of 2026-12-27 is in [s3_closeout.md](s3_closeout.md).

- Built: the four orders, champion basic attacks with windup, cancel and missile, kill credit and gold, experience and levels, minions and towers that target champions with the call for help, the tower switch and the damage ramp, death, respawn, the fountain, regeneration and recall, four scripted controllers in `engine/bots`, viewer v2 with manual control, a heads-up display and a scripted opponent, and thirteen scenarios with champions.
- Moved to later stages (D-87): the observation module with visibility and the delay buffer (R0), the single command buffer (S4a), homeguard (S5), the search-based last-hit oracle (R1). The viewer has its own "agent timing" option, which is an approximation and says so.
- Champions do not collide with minions (D-84), which answers O-3 provisionally.
- "The level-1 last-hit window on each minion type" has no scenario of its own. The attack timings it would rest on are pinned by tests. "Kill credit on a shared tick" has three tests and has not been checked against the reference (O-18). "The tower shots a champion can take at level 1" is three, by test. Respawn and recall times are tested.
- "No command sequence attacks faster than attack speed" is checked on random order streams, as a bound on each gap between two launches. Drift over many attacks is pinned separately for a champion that attacks without pause.
- The last-hitter's creep score is a regression value in the acceptance script. It is not a fraction of an oracle's, because the oracle is not built.
- Hypothesis H-2 is not supported: in the two scenarios that test it the fight entered the tower's reach after 14 s and 11 s. The closeout found the cause in the scripted controller and the scenario, not in the mechanics: another controller held the same start for 221 s (s3_closeout.md §4).
- Symmetry and determinism with two scripted champions hold, by test, on every build. The native and browser builds replay each other's games with champions.
- An independent audit ran, on a different model from the builder. It found one defect in the engine that matters to the research question, of which one half is corrected (champions now move before minions, so a faster minion can hit a champion that walks away) and the other half waits for the owner (O-53: a caster's attack is cancelled when its target leaves the search range, so drawing casters costs a moving champion nothing). It also corrected how the results were reported. D-89 lists every answer and what was not done.
- The acceptance criterion "the owner has played ten minutes against a scripted opponent" is review H3 and is open. The scripted opponents are weak: neither attacking controller looks at its own HP.
- The benchmark scenes now include two scripted champions. They do not include observation building, which is not built. The numbers are in the walkthrough.

## S4: abilities

First plan. Now F1 (S4a) and F3 (S4b to S4d).

**Objective.** The four abilities, introduced one at a time in the order of design.md §9.4.

**Scope.** One substage per ability. Each substage adds the ability's rules, its ruleset values, its rendering, its scripted test scenarios, what the scripted controllers need to use it, and its human review.

| Substage | Ability | New engine concepts |
|---|---|---|
| S4a | Orb | Mana, cooldowns, ability ranks, delayed area damage, visible spell marks, persistent spell entities |
| S4b | Repel | Cones, knockback, stun, spell entities as projectiles |
| S4c | Grasp | A two-verb cast, carrying an entity, slow |
| S4d | Barrage | A unit-targeted multi-hit spell, level gating, the call for help from a targeted ability |

**Exclusions.** The passive (O-6), Grasp on minions (O-5), unless the owner decides otherwise.

**Dependencies.** S3.

**Validation.** For each ability: geometric hit tests at the boundaries of its area, timing tests on cast time and delay, a scripted combo that must connect on a stationary target and must miss a target that moves away in time, and invariants on mana and cooldowns.

**Acceptance criteria.** Each substage passes its scenarios and the owner's review before the next begins.

**Performance.** Spell entities and area tests add work per tick. Measure after each substage.

**Human review H4.** The owner plays with each ability as it lands and compares ranges, delays and the feel of the stun combo with the reference.

**Risks.** Ability details that the dossier marks unclear (the Grasp grab range, the Repel stun-line width).

## S5: economy, full lane, and what the game rewards

First plan. Now the second half of F3.

**Objective.** The complete game of design.md, playable from 0:00 to 20:00, and the first evidence about which strategies it supports. No learning on the lane yet. The ruleset is frozen at the end of this stage.

**Scope.**

- Items from the fixed list, bought at the fountain (O-7). Kill gold and kill experience. Plates, tower gold, outer-tower destruction.
- The minion pushing advantage and catch-up experience.
- Viewer v3: the scenario editor, replay scrubbing, branching from a replay.
- Scripted controllers that can play a whole lane with abilities, each with a measured strength.
- Counterfactual tooling on snapshots, and the plan search (design.md §15.1).
- Behaviour detectors, defined with the owner and validated on labelled clips (D-32).
- The L1 and L2 studies.

**Dependencies.** S4.

**Deliverables.**

1. The complete ruleset, version 1.0, hash-frozen.
2. The strategy feasibility book (level L1): for each studied strategy, a scenario and command script in which a controller or the owner performs it.
3. The economics report (level L2): for each strategy, paired counterfactual results per scripted opponent, undiscounted and under each planned training discount, and the plan-search result.
4. Detectors with precision and recall on labelled clips, and silence on the control policies.
5. The predictions for the first campaign, including the held-out behaviours.

**Validation.** Full-game invariants and conservation of gold. Symmetry over 20-minute games. A long run of random-policy games ends with no capacity failure.

**Acceptance criteria.**

- A 20-minute game between scripted controllers runs with no invariant failure.
- The L1 book covers freezing, slow pushing, crashing, bouncing, zoning, trading, and recall timing, each as "demonstrated" or "not possible, because ...".
- The L2 report gives a number with an interval for each demonstrated strategy.
- The independent audit has run.
- The owner declares ruleset 1.0 frozen.

**Human review H5.** The owner plays full lanes, records demonstrations and labels clips, reviews every detector definition, and reads the L2 report. This review decides whether the simulator is ready to train on.

**Audit A2.** A pre-training audit of the whole simulator, with the question "which results could this simulator hand to an agent?"

**Risks.** Scripted controllers for a full lane with four abilities are a large piece of work, and the L2 evidence is only as good as they are. That is why they are built up from S3, measured against an oracle, and backed by the plan search. L2 may also show that a strategy does not pay in V2. That is a result. The response is to compare with the reference and find the missing cause, under design rule 6.

## R0: learning interface

First plan. Built at F0, Checkpoint A, with the differences listed in learning_interface.md §3.3 and §11. The aiming coverage table and the viewer's display of an agent's view are not built.

**Objective.** Observation encoding, actions and batched stepping, ready for a trainer.

**Scope.** The canonical observation and the flatten adapter. The action heads, masks and the decode to commands. Decision phases. Batched stepping across engine-owned threads with shared arrays, the final observation at a cut, per-game failure handling. The scripted controllers running through this interface. The agent snapshot for branching.

**Dependencies.** S3. The interface gains fields as S4 and S5 land. Each such change raises the observation and action schema version.

**Validation.**

- A test checks every observation field against the table in design.md §12.2, including events, own state and masks.
- A test proves the delay: an enemy action at tick e first appears at the decision the formula predicts, for every pair of phases.
- The aiming coverage calculation (O-10) produces its table.
- A scripted controller driven through the learning interface matches its direct-command version.
- The observation at a truncation is the cut state's, not the next game's.

**Acceptance criteria.** The above, plus a measured stepping rate with observations included.

**Performance.** Target: observation building costs less than the tick itself. Report agent decisions per second from Python with a random policy.

**Human review.** The owner reads the observation field list and the action table, and plays in the viewer with the agents' delay applied.

## R1: trainer and feasibility gate

First plan. Now F0, Checkpoints A and B. The trainer is built. The small tasks with searched optima are replaced at F0 by one farming task measured against the scripted last-hitter, because the search is not built.

**Objective.** A PPO trainer that solves the small tasks of design.md §14.4, and a measured answer to whether this hardware can train the lane.

**Scope.** The trainer in `lanesim` (recurrent policy, factored actions, sequence batches, GPU, per-game random streams for sampling). The ported V1 pieces. The health monitor. The small tasks with their searched optima. A check that the network exports to ONNX. No self-play on the lane.

**Dependencies.** R0.

**Acceptance criteria (gate G1).**

- On each small task, including the memory task, the trainer reaches at least 90% of the searched optimum on at least three of three seeds (H-4).
- Training speed is measured end to end on the real observation, with its limit named by a profile.
- A written feasibility estimate for the full lane, from the measured speed and the small-task learning curves, with a stated pass line: the estimated time to beat the scripted full-lane controllers is under two weeks of training.

If the gate fails, the options are recorded and the owner chooses: a smaller game, a longer decision interval, more compute, or a narrower research question.

**Human review.** The owner watches trained agents on the small tasks in the viewer and reads the feasibility estimate.

**Audit A3.** An independent check of the trainer against reference implementations of GAE and PPO on a standard task, and of the feasibility estimate.

## R2: full-lane pilots and pre-registration

First plan. The pilots now run at every F stage. The pre-registration belongs to a campaign.

**Objective.** Settle the remaining training choices by criteria fixed in advance, and freeze the plan for the baseline campaign.

**Scope.**

- The first self-play runs on the frozen lane.
- Short matched pilots on the decision interval (P-01), start variation (O-14), the critic's inputs (O-11), opponent sampling (O-12) and the equilibrium-seeking method (O-19).
- A measurement of trade frequency (O-2).
- The pre-registration: arms (including the two half-lives of P-03), seeds, budgets, endpoints, evaluation temperature, evaluation start distribution, the opponent panel, the predicted and held-out behaviours with their frozen detectors, equivalence margins, the analysis.

**Selection criteria for pilots.** Explained variance of the critic, learning speed on gold difference against the fixed opponent panel, and exploitability by short attackers. Detector output is not computed on pilot runs.

**Dependencies.** R1 and S5.

**Acceptance criteria.** Each pilot has a recorded outcome, including "inconclusive". The pre-registration is hashed, and the owner has approved it and the compute budget.

## R3: baseline campaign and emergence analysis

First plan. Now a campaign, C.

**Objective.** The first answer to the research question on V2.

**Scope.** The pre-registered campaign on several seeds. Detectors and counterfactuals on the trained agents (level L3). Attackers against the final agents. The argmax-versus-sampled gap. Cross-play against the snapshot pool. The report and the findings.

**Dependencies.** R2.

**Acceptance criteria.** Every pre-registered analysis is reported, whatever its result. Every claimed rediscovery has passed the investigation of design rule 7. The independent scientific audit (A4) has run before any claim enters `docs/findings.md`.

## R4: robustness and architecture experiments

First plan. Now part of each F stage and of a campaign.

**Objective.** Level L4, and the architecture questions the proposal lists.

**Scope.** Retraining under perturbed ruleset values, starting with the values the S2 sweep found influential. Held-out opponents. Entity attention, image encoders and recurrent variants compared on matched budgets, each as its own pre-registered study. Memory for image observations must be budgeted before that study: a 64 by 64 image per sample is about 20 times the flat observation.

**Dependencies.** R3.

## X1: jungle and vision

First plan. Now F5.

**Objective.** Ganks as simulated arrivals and wards as sight, per design.md §17.

**Dependencies.** R3. This stage changes the ruleset, so it starts a new ruleset version and a new baseline.

## X2: Human vs Agent in the browser

**Objective.** A visitor plays against a trained agent, with the policy running in the browser.

**Dependencies.** R3 for the agents. The viewer from S5. The ONNX export checked at R1.

## X3: Human vs Human

**Objective.** Two people play over a network.

**Dependencies.** X2. Deterministic replays make a lockstep design possible.

## Effort

We do not give calendar estimates. The stages differ too much in how many owner reviews they need. In agent work, S0 and S1 are each a few sessions, S2 to S5 are each several sessions plus review rounds, and R1 onward is bounded by compute time more than by coding.
