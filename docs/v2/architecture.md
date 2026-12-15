# V2 architecture in diagrams

Status: each diagram carries its own status line. Stage S1 (2026-12-14) implemented the build pipeline (1.3), four phases of the tick (2.1) and the first part of the state (2.2). Stage S2 (2026-12-14) implemented phases 3 to 8 of the tick for minions and towers (2.1), towers, projectiles and the minion fields for fighting (2.2), the minion state machine (2.3), and lane positions from the game's map data (2.7). Everything else shows the **proposed** design of 2026-12-12. When a stage lands, the session that lands it changes the diagram's status line to "implemented at stage ..." and corrects the diagram to match the code.

This page is the visual companion to [design.md](design.md). Each diagram names the design section that explains it. The diagrams here cover the system, the simulation and the learning loop at a high level. Detailed diagrams for a module are added in the stage that builds it.

## 1. The system

### 1.1 The whole project

Status: partly implemented at stages S1 and S2. The ruleset, the core engine (minion waves that spawn, walk, fight and die, and towers that shoot them), both bindings for one game, the viewer and replays exist. The observation module, the scripted controllers, batched stepping, the trainer and the evaluation are proposed. Explained in design.md §5.1 and, for the implemented part, in [walkthroughs/s1.md](walkthroughs/s1.md) and [walkthroughs/s2.md](walkthroughs/s2.md).

```mermaid
flowchart TD
    RS["Ruleset data<br/>TOML, every constant with provenance"]
    CORE["Core engine, C++20<br/>state, tick function, snapshot"]
    OBS["Observation module, C++<br/>visibility, delay, encoding"]
    BOTS["Scripted controllers, C++<br/>issue commands like any player"]
    PY["Python bindings, pybind11<br/>batched stepping"]
    WASM["WebAssembly bindings, Emscripten<br/>one game"]
    TRAIN["Trainer<br/>PPO self-play, PyTorch on the GPU"]
    EVAL["Evaluation<br/>detectors, counterfactuals, attackers"]
    VIEW["Viewer and sandbox<br/>TypeScript, canvas"]
    REC["Replays, snapshots, checkpoints<br/>runs/v2 and artifacts/v2"]

    RS --> CORE
    CORE --> OBS
    CORE --> BOTS
    OBS --> PY
    BOTS --> PY
    OBS --> WASM
    BOTS --> WASM
    PY --> TRAIN
    PY --> EVAL
    WASM --> VIEW
    TRAIN --> REC
    EVAL --> REC
    REC --> VIEW
    REC --> EVAL
```

The arrows show dependencies. The core depends on nothing but the ruleset. The observation module and the scripted controllers sit outside the core and reach both the Python and the browser builds. The trainer and the viewer never touch each other. They meet only through replays and checkpoints on disk.

### 1.2 V1 beside V2

Status: V1 is implemented. V2 is proposed. Explained in design.md §2.1.

```mermaid
flowchart LR
    subgraph V1["V1, implemented, frozen"]
        direction TB
        A1["GameConfig<br/>159 fields, 17 presets"]
        A2["Turn resolver, Python<br/>9 cells, about 15 s per turn"]
        A3["LaneEnv<br/>61 action codes, full information"]
        A4["PPO, MLP, CPU<br/>about 94 decisions per lane phase"]
        A5["Web demo<br/>server simulates, browser plays back"]
        A1 --> A2 --> A3 --> A4
        A3 --> A5
    end
    subgraph V2["V2, proposed"]
        direction TB
        B1["Ruleset files<br/>data, hashed"]
        B2["Tick engine, C++<br/>continuous plane, 30 ticks per second"]
        B3["Commands and delayed observations<br/>partial information"]
        B4["PPO, recurrent, GPU<br/>about 8,000 decisions per game"]
        B5["Viewer<br/>runs the engine in the browser"]
        B1 --> B2 --> B3 --> B4
        B2 --> B5
    end
```

### 1.3 One source, several builds

Status: implemented at stage S1 for the engine in `v2/`, with the presets in `v2/CMakePresets.json`. Explained in design.md §5.2, §5.5 and §5.7, and for a newcomer in [walkthroughs/s0_cpp.md](walkthroughs/s0_cpp.md).

```mermaid
flowchart LR
    SRC["Engine source, C++20<br/>one copy"]
    CM["CMake presets<br/>compiler, flags, build type"]
    SRC --> CM
    CM -->|"Clang, Windows"| NAT["Native library<br/>tests, benchmarks"]
    CM -->|"Clang, with pybind11"| PYD["Python extension module<br/>batched stepping on C++ threads"]
    CM -->|"Emscripten"| WA["WebAssembly module<br/>viewer and sandbox"]
    CM -->|"Microsoft compiler,<br/>GCC on Linux"| SEC["Second and third native builds<br/>other warnings, same digests"]
    CM -->|"Clang, GCC and Emscripten<br/>with sanitizers"| SAN["Instrumented builds<br/>memory errors, undefined behaviour,<br/>data races on Linux"]
    NAT --> DIG{{"Digest comparison<br/>every build replays the same game<br/>to the same bytes"}}
    PYD --> DIG
    WA --> DIG
    SEC --> DIG
    SAN --> DIG
```

Every build compiles the same files with the same floating-point settings. The digest comparison is the test that they agree. It has two parts: pinned digests that every preset's test run must reproduce, and replay files that each build records and every other build verifies (`v2/tools/accept_s1.sh`). The Python module is built by `pip install ./v2` through scikit-build-core, which runs the same CMake project. The instrumented builds run the same tests and stop at the first memory error or undefined operation, which is how the project replaces the checks a Rust compiler would have made.

### 1.4 Three views of one game

Status: proposed, except a first form of the render view. At stages S1 and S2 the render view is the fixed records of `v2/engine/core/view.hpp` (minions, towers, projectiles), which the viewer and Python read. Explained in design.md §5.3 and §12.2.

```mermaid
flowchart LR
    S["Authoritative state<br/>all entities, exact, current tick"]
    S -->|"visibility filter, delay of d ticks"| OA["Observation, player A"]
    S -->|"visibility filter, delay of d ticks, mirrored"| OB["Observation, player B"]
    S -->|"full, undelayed"| PRIV["Privileged view<br/>critic in training, evaluation tools"]
    S -->|"full, current"| R["Render view<br/>viewer, with overlays"]
```

Only the authoritative state is ever advanced. The other three are read-only projections of it. A policy receives an observation and nothing else.

## 2. The simulation

### 2.1 One tick

Status: steps 1 to 8 are implemented at stage S2 for minions and towers. `advance` in `v2/engine/core/tick.cpp` runs them. Steps 1 and 2 are in `tick.cpp`, step 3 in `targeting.cpp`, step 4 in `movement.cpp`, steps 5 to 8 in `combat.cpp`, and `phases.hpp` declares them. The parts that need champions (casts and channels in step 5, gold, experience and respawn timers in step 8) and steps 9 and 10 are proposed, drawn dashed. Explained in design.md §5.4 and [walkthroughs/s2.md](walkthroughs/s2.md) §1.2.

```mermaid
flowchart TD
    T0["1. Apply commands issued for this tick<br/>S2: place, remove or damage a minion. tick.cpp"]
    T1["2. Spawn minions due this tick<br/>tick.cpp"]
    T2["3. Select targets, minions and towers<br/>targeting.cpp"]
    T3["4. Move, then separate overlapping minions<br/>movement.cpp"]
    T4["5. Advance windups, launch attacks that complete<br/>combat.cpp. Casts and channels: S4"]
    T5["6. Move projectiles, collect hits<br/>combat.cpp"]
    T6["7. Apply all damage of this tick together<br/>combat.cpp, with the last-hit grace"]
    T7["8. Resolve deaths of minions and the outer tower<br/>combat.cpp. Gold, experience, respawn timers: S3 to S5"]
    T8["9. Advance cooldowns, regeneration, passive gold<br/>level-ups, purchases at the fountain"]
    T9["10. Emit the tick's reward and events"]
    T0 --> T1 --> T2 --> T3 --> T4 --> T5 --> T6 --> T7 --> T8 --> T9
    classDef todo stroke-dasharray: 5 5
    class T8,T9 todo
```

The order is fixed and is part of the mechanics version. Each step reads the state as it was when the step began, so no entity sees another's update from the same step. As built, steps 3 and 4 copy the state they read before they write, and steps 5 and 6 read only fields that no code in those steps writes. Damage is collected in steps 5 and 6 into an accumulator that is not part of the state, and applied in step 7. A projectile follows its target and lands when it is within one step of the target's centre, so S2 needs no swept hit test. Credit for a kill by the order in which the attacks began (design.md §5.4) is proposed for S3, when a champion can make a kill.

### 2.2 What the state contains

Status: `State`, `WaveSpawner`, `Minion`, `Tower`, `Projectile` and `EntityRef` are implemented at stage S2 in `v2/engine/core/state.hpp` and `types.hpp`, with the field names shown. `Champion`, `SpellEntity` and the fields marked proposed are proposed. Explained in design.md §5.3, [walkthroughs/s1.md](walkthroughs/s1.md) §2 and [walkthroughs/s2.md](walkthroughs/s2.md) §1.10.

```mermaid
classDiagram
    class State {
        mechanics_version
        tick
        ruleset_hash
        failure
        reserved
        next_serial per team
        rng_counter (proposed)
    }
    class WaveSpawner {
        next_wave_due
        next_minion_due
        waves_started
        waves_since_siege
        wave_size, wave_spawned
        wave_has_siege, wave_melee, wave_upgrades
        reserved
    }
    class Minion {
        pos
        serial
        hp
        target
        attack_ready_at
        windup_ends_at
        retarget_at
        dies_at
        alive, kind, action, engaged, upgrades
        reserved
    }
    class Tower {
        hp
        target
        attack_ready_at
        windup_ends_at
        alive, action, engaged
        reserved
        plates_left (proposed)
        ramp_stacks (proposed)
    }
    class Projectile {
        pos
        target
        attack_damage
        alive, source
        reserved
    }
    class EntityRef {
        serial
        kind
        slot
        reserved
    }
    class Champion {
        <<proposed>>
        position
        hp, mana
        level, xp, gold
        items
        cooldowns
        command
        buffered_command
        action_state
    }
    class SpellEntity {
        <<proposed>>
        owner
        position
        expires_at
        held
    }
    State "1" *-- "1" WaveSpawner
    State "1" *-- "4, outer and inner per team" Tower
    State "1" *-- "0..96, 48 per team" Minion
    State "1" *-- "0..128, 64 per team" Projectile
    State "1" *-- "2" Champion
    State "1" *-- "0..16" SpellEntity
    Minion *-- EntityRef : target
    Tower *-- EntityRef : target
    Projectile *-- EntityRef : target
    EntityRef ..> Minion : names by slot and serial
    EntityRef ..> Tower : names by slot
```

Every collection has a fixed capacity. A reference to another unit is an `EntityRef`, which holds a slot and the unit's serial. A serial is never reused within a game, so a reference to a dead minion whose slot was reused is detectable (decision D-47). A reference always names a unit of the other team, so it holds no team. Towers have no serial, and a tower reference names its slot. Tower positions are in the ruleset, not in the state. The state holds no pointers, so copying its bytes makes a complete snapshot. A game that would exceed a capacity is marked failed in `failure` and stops (decision D-51). References to a champion, from minions, towers and projectiles, are proposed with the `Champion` class.

### 2.3 A minion's behaviour

Status: implemented at stage S2, in `targeting.cpp` (phase 3), `movement.cpp` (phase 4) and `combat.cpp` (phases 5 to 8). The call for help, which needs champions, is proposed for S3. Several values the transitions use are assumed in `v2/data/ruleset.toml` (decisions D-65, D-66, D-68). Explained in design.md §8.1 and [walkthroughs/s2.md](walkthroughs/s2.md) §1.3 to §1.5.

```mermaid
stateDiagram-v2
    state "Free, no target" as Marching
    state "Free, with a target" as Engaged
    state "WindingUp, with a target" as WindingUp

    [*] --> Marching : spawned in phase 2, or placed by a command in phase 1
    Marching --> Engaged : phase 3, an enemy is inside the acquisition range
    Engaged --> WindingUp : phase 5, target inside reach and attack timer ready
    WindingUp --> Engaged : phase 5, windup ends, the hit is collected or the missile leaves
    WindingUp --> Engaged : phase 3, target gone, windup cancelled, a new target found
    WindingUp --> Marching : phase 3, target gone, windup cancelled, nothing in range
    Engaged --> Engaged : phase 3, retarget time while free, a higher rank found
    Engaged --> Marching : phase 3, target gone, nothing in range
    Marching --> [*] : phase 8 at 0 HP, or a command in phase 1
    Engaged --> [*] : phase 8, or a command in phase 1
    WindingUp --> [*] : phase 8, or a command in phase 1
```

The state is two fields of `Minion`, `action` (`Free` or `WindingUp`) and `target`. Whether a free minion with a target walks or stands is decided each tick from the distance. The attack timer `attack_ready_at` is a separate field, so a minion is free as soon as its windup ends. The proposal of 2026-12-12 had a Recovering state after each attack, let a re-evaluation interrupt a windup, and had a transition for a call for help from an allied champion. As built there is no Recovering state, a minion re-evaluates only while it is free, and the call for help waits for champions.

Phase 3 chooses a minion's target as follows (`select_for_minion`).

```mermaid
flowchart TD
    START["Phase 3, each living minion,<br/>reading the copy taken when the phase began"] --> VALID{"Is the current target a living minion,<br/>or a tower that can be attacked?"}
    VALID -->|"yes"| DUE{"Free, and retarget_at reached?"}
    DUE -->|"no"| KEEP["Keep the target"]
    DUE -->|"yes"| LOOK["Look for the best candidate in acquisition range.<br/>Switch only if its rank is higher.<br/>Set retarget_at to now plus the interval."]
    VALID -->|"no"| CANCEL["Cancel a windup in progress<br/>and give its attack timer back"]
    CANCEL --> PICK["Take the best candidate in acquisition range,<br/>or none"]
```

Ranks as built, highest first: an enemy minion attacking an allied minion, an enemy tower attacking an allied minion, any other enemy minion, an enemy tower that can be attacked. Within a rank the closest wins, then the lower serial. "Attacking" means having begun a windup on the current target (the `engaged` flag). A tower keeps its target until that minion dies or leaves its range, then takes the minion in range that ranks first: siege, melee, caster, then the closest, then the lower serial.

Target priority of the reference game, highest first (reference fact): an enemy champion attacking an allied champion, an enemy minion attacking an allied champion, an enemy minion attacking an allied minion, an enemy tower attacking an allied minion, the closest enemy minion, the closest enemy champion. The items that involve champions are proposed for S3.

### 2.4 A champion's command execution

Status: proposed. Explained in design.md §7.1 and §9.2.

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Moving : move, or attack or cast out of range
    Moving --> Idle : arrived, or stop
    Moving --> WindingUp : attack target in range AND attack timer ready
    Idle --> WindingUp : attack target in range AND attack timer ready
    WindingUp --> Idle : cancelled by a new command, no attack, timer not reset
    WindingUp --> Idle : windup ends, projectile launched, attack timer restarts
    Idle --> Casting : cast in range, off cooldown, enough mana
    Moving --> Casting : cast target now in range
    Casting --> Idle : cast time ends, spell takes effect, buffered command runs
    Idle --> Channelling : recall
    Channelling --> Idle : damage, stun, or a new command
    Channelling --> Idle : 8 s complete, champion is now at the fountain
    Idle --> Stunned : hit by a stun
    Moving --> Stunned : hit by a stun
    Stunned --> Idle : stun ends
    Idle --> Dead : hp reaches 0
    Dead --> Idle : respawn timer ends, champion is at the fountain
```

The state above is what the champion is doing. The **attack timer** is a separate field that counts down whatever the champion does. A new attack can begin only when it reaches zero, so moving between attacks never makes attacks faster. After a windup ends the champion is free at once: with an attack command it waits in Idle for the timer, with a move command it walks.

Any living state can go to Stunned or Dead. The diagram draws those arrows from two states only, to stay readable. Where the diagram shows Idle after an interruption, the champion goes straight on to whatever its current command requires. A command issued during Casting waits in the single buffer slot.

The timing of one basic attack, with attack speed AS and windup share w:

    attack time     T = 1 / AS
    windup          w · T              (the champion stands still and can cancel)
    damage lands    w · T + distance / missile speed  after the command
    next attack     T after this one began

For the reference champion at level 1, AS = 0.658 and w = 0.1875, so T = 1.52 s and the windup is 0.285 s.

### 2.5 Commands, persistence and observation delay

Status: proposed, with the starting values k = 4 ticks and d = 5 ticks. In this example the agent's decision phase is 0 and the enemy's is 1, so the agent decides on ticks 100, 104, 108 and the enemy on 101, 105, 109. Explained in design.md §12.1 and §12.2.

```mermaid
sequenceDiagram
    participant E as Enemy champion
    participant S as Engine state
    participant O as Observation of the agent
    participant P as Agent policy

    Note over S: tick 100 is a decision tick
    P->>S: command, cast Orb at a point
    Note over S: ticks 100 to 103, the command executes
    E->>S: tick 101, enemy starts casting Repel
    Note over S: tick 104, decision tick
    S->>O: world as of tick 99, plus own commands since
    O->>P: enemy cast not yet visible
    P->>S: command, cast Repel (planned sequence, no new information needed)
    Note over S: tick 108, decision tick
    S->>O: world as of tick 103, enemy cast now visible
    O->>P: first chance to react
    P->>S: command, move away
```

The enemy's cast began at tick 101. The agent first sees it at tick 108, which is 7 ticks or 233 ms later. With enemy phase φ_e and own phase φ_a, the reaction to an enemy command is

    d + ((φ_a − φ_e − d) mod k)  ticks

which is 5, 6, 7 or 8 ticks for d = 5 and k = 4. Phases are drawn per game, so over many games the reaction time ranges from 167 to 267 ms. The agent's own two-spell sequence took no extra time, because the observation always includes the agent's own recent commands.

### 2.6 Gold, experience, recall and items

Status: proposed. Explained in design.md §10.

```mermaid
flowchart TD
    LH["Killing hit on a minion"] --> G["Unspent gold"]
    K["Killing hit on the enemy champion"] --> G
    PL["Plate or tower destroyed"] --> G
    PASS["Passive gold over time"] --> G
    NEAR["Enemy minion dies within 1,500"] --> XP["Experience"]
    XP --> LV["Level<br/>stats and ability ranks"]
    G --> BASE{"At the fountain?"}
    BASE -->|"no"| G
    BASE -->|"yes, by recall or death"| BUY["Buy the next affordable entries<br/>of the fixed build"]
    BUY --> ST["Item stats"]
    LV --> POW["Combat power"]
    ST --> POW
    POW --> LH
    POW --> K
    REC["Recall, 8 s channel<br/>then walk back"] --> BASE
    DEATH["Death<br/>respawn timer by level"] --> BASE
    REC -. "minions die uncollected meanwhile" .-> COST["Gold and experience missed"]
    DEATH -.-> COST
```

The reward counts only earned gold: killing hits on minions, killing hits on the enemy champion, and plates or towers. It is the difference between the two players. Everything else in the diagram matters to an agent only through its effect on those three sources.

### 2.7 Lane geometry and the aiming grid

Status: the lane geometry is implemented as ruleset values (`v2/data/ruleset.toml`, group `lane`), and the viewer draws it from them. At stage S2 the tower and spawn positions came from the game's map data, with each tower 321 (outer) or 348 (inner) units to the side of the minions' path (decision D-61). The half-width of 600 and the fountain position are still assumed. The lane figure below still shows the S1 positions (towers at ±1,880 and ±3,650 on the centre line, spawns at ±8,400), because `make_figures.py` keeps its own copy of them, so it needs updating. The aiming grid is proposed. Explained in design.md §6.1 and §12.3.

![Lane geometry](figures/lane_geometry.svg)

![Aiming grid](figures/aiming_grid.svg)

`python docs/v2/figures/make_figures.py` regenerates both figures.

## 3. Learning

### 3.1 The interaction loop

Status: proposed. Explained in design.md §12.1 and §14.2.

```mermaid
sequenceDiagram
    participant T as Trainer, Python
    participant N as Policy and value networks, GPU
    participant B as Batched engine, C++ threads

    loop every decision, all N games at once
        B->>T: observations for 2N players, rewards, masks
        T->>N: one forward pass, with recurrent state
        N->>T: action heads, values
        T->>B: 2N commands
        Note over B: every game advances k ticks
    end
    Note over T: after a fixed number of decisions
    T->>T: compute advantages, bootstrap at cuts
    T->>N: PPO update on sequences
```

### 3.2 From state to action

Status: proposed. The network is the first baseline, not a commitment. Explained in design.md §12.2, §12.3 and §14.1.

```mermaid
flowchart LR
    subgraph Canonical["Canonical observation, from the engine"]
        ENT["Entity table<br/>one row per visible unit"]
        SELF["Own private state<br/>cooldowns, gold, commands"]
        EVT["Visible events<br/>since the last decision"]
    end
    subgraph Adapters["Adapters, one per architecture"]
        FLAT["Flatten<br/>nearest N per type"]
        SET["Entity set<br/>for attention, later"]
        IMG["Egocentric image<br/>for a CNN, later"]
    end
    ENT --> FLAT
    SELF --> FLAT
    EVT --> FLAT
    ENT -.-> SET
    ENT -.-> IMG
    FLAT --> GRU["Recurrent core, GRU"]
    GRU --> VERB["Verb head<br/>10 choices, masked"]
    VERB --> DIR["Direction head, 32"]
    VERB --> DIST["Distance head, 8"]
    VERB --> UNIT["Unit head<br/>visible enemy units"]
    PRIVS["Privileged state"] -.-> CRIT["Value network"]
    FLAT --> CRIT
```

The probability of an action is the product over the heads its verb uses. With verb v, direction θ, distance ρ and unit u:

    π(a | o) = π(v | o) · π(θ | o, v)^[v uses θ] · π(ρ | o, v)^[v uses ρ] · π(u | o, v)^[v uses u]

Dotted arrows are options to be tested, not part of the first baseline.

### 3.3 The training pipeline

Status: proposed. Explained in design.md §13 and §14.

```mermaid
flowchart TD
    POOL["Opponent pool<br/>past snapshots"]
    CUR["Current policy"]
    MATCH["Matchmaking<br/>current against current or past<br/>the mix is an open question"]
    ROLL["Rollout<br/>N games, fixed number of decisions"]
    REW["Reward per decision<br/>change in earned-gold difference"]
    BOOT["Value at the end of the segment<br/>and at each truncation"]
    GAE["Advantages by GAE"]
    PPO["PPO update<br/>clipped policy loss, value loss, entropy"]
    SNAP["Snapshot every so many updates"]
    HEALTH["Health monitor<br/>explained variance, KL, entropy"]

    CUR --> MATCH
    POOL --> MATCH
    MATCH --> ROLL
    ROLL --> REW --> GAE
    ROLL --> BOOT --> GAE
    GAE --> PPO --> CUR
    PPO --> HEALTH
    CUR --> SNAP --> POOL
```

The learning signal, with reward r, value estimate V, decision interval kΔ seconds and half-life h seconds:

    γ   = 2^(−kΔ / h)
    δ_t = r_t + γ · V(s_{t+1}) − V(s_t)
    Â_t = Σ_{l ≥ 0} (γλ)^l · δ_{t+l}

At a truncation the sum stops, and V(s_{t+1}) is the critic's value of the state where the game was cut. The game is never treated as over.

### 3.4 Evaluation by counterfactual branch

Status: proposed. V1 implements the same design on its own engine. Explained in design.md §15.1.

```mermaid
flowchart LR
    G["A game between trained agents"] --> SN["Snapshot at a moment of interest"]
    SN --> A["Branch A<br/>the agent plays on as it would"]
    SN --> B["Branch B<br/>one player follows a fixed alternative plan<br/>for a set time, then plays on"]
    A --> GA["Earned-gold difference<br/>over the continuation"]
    B --> GB["Earned-gold difference<br/>over the continuation"]
    GA --> D["Paired difference"]
    GB --> D
    D --> V["Equivalence test with a margin fixed in advance:<br/>no tested alternative beats the agent's own play"]
    V --> C["Counts only if every control policy<br/>fails the same test"]
```

Both branches start from identical bytes, including each agent's delay buffer and recurrent state, and use the same seeds. The difference between them is then caused by the plan alone. A passing result shows that the agent's choice is consistent with best play against the tested alternatives. It does not show why the agent acts.

## 4. Research method

### 4.1 From mechanics to findings

Status: proposed. Explained in design.md §15.

```mermaid
flowchart TD
    REF["Reference facts and<br/>low-level measurements"] -->|"calibration only"| RULES["Ruleset"]
    RULES --> ENG["Engine"]
    ENG --> VAL{"Wave-level validation targets:<br/>met?"}
    VAL -->|"missed"| INV0["Investigate and record.<br/>Look for a bug or a missing reference rule."]
    INV0 -.->|"only with reference evidence"| RULES
    VAL --> L1{"L1: can a script or the owner<br/>perform the strategy?"}
    L1 --> L2{"L2: does it pay against scripted opponents<br/>and in the plan search?"}
    L2 -->|"no"| WHY["Finding about the simulator.<br/>Agents that skip it are right."]
    L2 -->|"yes"| FREEZE["Freeze the ruleset, the detectors<br/>and the predictions"]
    WHY --> FREEZE
    FREEZE --> TRAINS["Train, several seeds"]
    TRAINS --> L3{"L3: detectors and counterfactuals<br/>on trained agents"}
    L3 --> CHK["Investigate every claimed rediscovery:<br/>bug, simplification, excluded system?"]
    CHK --> L4{"L4: attackers, held-out opponents,<br/>perturbed rulesets"}
    L4 --> FIND["Finding, with its limits"]
    L3 -.->|"after the freeze: only as a named variant"| VARIANT["Intervention variant,<br/>a different question"]
```

The dotted arrows are the paths V1 took too freely. Before the freeze, only reference evidence may change the ruleset. After it, a change is a named variant, and results on a variant answer a different question.

### 4.2 Roadmap

The stage dependency graph is in [roadmap.md](roadmap.md).
