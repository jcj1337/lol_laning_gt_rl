# V2 architecture in diagrams

Status: each diagram carries its own status line. Stage S1 (2026-12-14) implemented the build pipeline (1.3), four phases of the tick (2.1) and the first part of the state (2.2). Stage S2 (2026-12-14) implemented phases 3 to 8 of the tick for minions and towers (2.1), towers, projectiles and the minion fields for fighting (2.2), the minion state machine (2.3), and lane positions from the game's map data (2.7). Stage S3 (2026-12-15, decisions D-75 to D-88, and D-89 for the answers to its audit) implemented two champions with basic attacks. It added the scripted controllers (1.1), champion records in the render view (1.4), steps 1 to 9 of the tick with kill credit (2.1), the champion and the new tower and projectile fields of the state (2.2), champions in a minion's choice of target and the call for help (2.3), the champion's orders (2.4), and the gold and experience a champion earns from minions, with levels, death, recall and the fountain (2.6). S3 moved the observation module, the single command buffer, homeguard and the search-based last-hit oracle to later stages (D-87). F0 Checkpoint A (2026-12-27, decisions D-90 to D-100) implemented the learning interface in `v2/engine/env`, batched stepping, a first trainer and the benchmark program: the whole project (1.1), the simulator's layers after the change of direction (1.5), the two observations (1.4), the interaction loop (3.1), the path from state to action (3.2) and the first form of the training pipeline (3.3). It also added the research progression (4.2). F0 Checkpoint A.1 (2026-12-28, decisions D-102 to D-107 and D-110 to D-119) added start books, the snapshot of a whole batch, controllers with an agent's timing, the pilot studies and the native interface benchmark (1.1, 1.5, 3.1, 3.3). It also replaced the questions of the research progression (4.2). The full map (2026-12-29, decisions D-146 to D-156) added the second world beside the lane (1.6), its tick (2.8) and the layers of the reward (3.5). Everything else shows the **proposed** design of 2026-12-12. When a stage lands, the session that lands it changes the diagram's status line to "implemented at stage ..." and corrects the diagram to match the code.

This page is the visual companion to [design.md](design.md). Each diagram names the design section that explains it. The diagrams here cover the system, the simulation and the learning loop at a high level. Detailed diagrams for a module are added in the stage that builds it.

## 1. The system

### 1.1 The whole project

Status: partly implemented at stages S1 to S3. The ruleset, the core engine (minion waves that spawn, walk, fight and die, towers that shoot them, and from S3 two champions that move, attack, earn gold and experience, die and recall), the scripted controllers in `v2/engine/bots` (S3, D-86), both bindings for one game, the viewer and replays exist. The learning interface, which holds the observation module, is the library `lanesim_env` in `v2/engine/env`, built at F0 Checkpoint A (D-94) with batched stepping. A first trainer and a first evaluation against the scripted controllers exist in `lanesim.rl`. Checkpoint A.1 added start books (D-114), the batch's snapshot inside a checkpoint (D-115), the studies that build the books, and the native program `lanesim_env_bench` (D-118). Detectors, counterfactuals and attackers are proposed, and the browser build does not use the observation code yet. Dashed boxes are not built. Explained in design.md §5.1 and, for the implemented part, in [walkthroughs/s1.md](walkthroughs/s1.md), [walkthroughs/s2.md](walkthroughs/s2.md), [walkthroughs/s3.md](walkthroughs/s3.md) and [walkthroughs/f0.md](walkthroughs/f0.md).

```mermaid
flowchart TD
    RS["Ruleset data<br/>TOML, every constant with provenance"]
    CORE["Core engine, C++20<br/>state, tick function, snapshot"]
    OBS["Learning interface, C++<br/>engine/env: observation, delay,<br/>actions, episodes, start book,<br/>batches of games and their snapshot"]
    BOTS["Scripted controllers, C++<br/>engine/bots, issue commands like any player"]
    BENCH["Benchmarks, v2/bench<br/>with the native apps/env_bench.cpp"]
    STUD["Studies, v2/studies<br/>scenario books, the pilots' start books"]
    PY["Python bindings, pybind11<br/>one game, and VecEnv for batches"]
    WASM["WebAssembly bindings, Emscripten<br/>one game"]
    TRAIN["Trainer, lanesim.rl<br/>PPO self-play, PyTorch on the GPU"]
    EVAL["Evaluation<br/>built: against scripted controllers,<br/>counterfactual branches<br/>proposed: detectors, attackers"]
    VIEW["Viewer and sandbox<br/>TypeScript, canvas"]
    REC["Replays, start books, checkpoints<br/>runs/v2 and artifacts/v2"]

    RS --> CORE
    CORE --> OBS
    CORE --> BOTS
    OBS --> PY
    BOTS --> PY
    BOTS --> OBS
    OBS --> BENCH
    OBS -.-> WASM
    BOTS --> WASM
    PY --> TRAIN
    PY --> EVAL
    PY --> STUD
    PY --> BENCH
    TRAIN --> BENCH
    WASM --> VIEW
    TRAIN --> REC
    EVAL --> REC
    STUD --> REC
    REC --> TRAIN
    REC --> VIEW
    REC --> EVAL
    classDef todo stroke-dasharray: 5 5
```

The arrows show dependencies. A dotted arrow is proposed: the browser module does not link the learning interface yet. The core depends on nothing but the ruleset. The observation module and the scripted controllers sit outside the core and reach both the Python and the browser builds. The trainer and the viewer never touch each other. They meet only through replays and checkpoints on disk.

As built at S3 (D-86), the scripted controllers are the library `lanesim_bots` beside `lanesim_core` in `v2/CMakeLists.txt`, and both bindings link it. A controller is a function of the state that returns a command or nothing. Python's `step` takes a controller for each champion, and the browser module's `ls_set_bot` sets one. Either way the controller's command is added before every tick, unless that champion already has an order or a placement for the tick, because a step may not hold both (D-89). The replay records it like any other command.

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

Status: the two observations are built at F0 Checkpoint A, without a visibility filter, because the isolated lane hides nothing by sight until F5 (D-95, D-96). The privileged view for a critic is proposed. At stages S1 to S3 the render view is the fixed records of `v2/engine/core/view.hpp`, which the viewer and Python read. S2 had records for minions, towers and projectiles. S3 added `ChampionView`, one record per champion with dead ones included. It holds the position and Move destination, HP and maximum HP, attack damage, armor, gold, experience and the experience for the next level, creep score, level, order, action, target, the attack timers and period, and the respawn, recall and call-for-help times. S3 also added the ramp count to `TowerView`. The privileged view is drawn dashed. Explained in design.md §5.3 and §12.2.

```mermaid
flowchart LR
    S["Authoritative state<br/>all entities, exact, current tick"]
    S -->|"delay of d ticks"| OA["Observation, player A"]
    S -->|"delay of d ticks, mirrored"| OB["Observation, player B"]
    S -->|"full, undelayed"| PRIV["Privileged view<br/>critic in training, evaluation tools"]
    S -->|"full, current"| R["Render view<br/>viewer, with overlays"]
    classDef todo stroke-dasharray: 5 5
    class PRIV todo
```

Only the authoritative state is ever advanced. The other three are read-only projections of it. A policy receives an observation and nothing else.

### 1.5 The simulator after the change of direction

Status: the left half is built. Of the other parts, one delayed area (F1) and the items (F1.5) are built. Sight, the jungle, plates and tower gold are built as part of the full map, which is a second world beside this one (section 1.6). The rest is proposed (D-91 to D-93). Explained in [roadmap.md](roadmap.md), "The revised sequence".

```mermaid
flowchart TD
    subgraph Data["Data: what a game is made of"]
        RS["Stage ruleset, TOML<br/>one file and hash per stage<br/>comparison variants beside it"]
        KITS["Champion kits, from F1<br/>base statistics and a list of abilities"]
        ABIL["Abilities, from F1<br/>cast, delivery, shape, effects"]
    end
    subgraph Core["Core engine, C++20: physical rules only"]
        TICK["The tick<br/>movement, targeting, attacks,<br/>projectiles, damage, deaths, upkeep"]
        PARTS["Ability parts, from F1<br/>delayed area, line projectile, cone,<br/>stun, slow, knockback, dash"]
        ECON["Economy<br/>built: minion, kill and passive gold,<br/>experience, levels, items<br/>later: plates, tower gold"]
        SIGHT["Sight and the jungle, E2 and E3"]
        STATE["State: one fixed-size value<br/>snapshot, digest, replay"]
    end
    subgraph Outside["Beside the core"]
        ENV["Learning interface, engine/env<br/>observation, delay, actions, episodes,<br/>start book, batches, snapshots"]
        BOTS["Scripted controllers, engine/bots"]
    end
    RS --> TICK
    KITS --> PARTS
    ABIL --> PARTS
    TICK --> STATE
    PARTS --> STATE
    ECON --> STATE
    SIGHT --> STATE
    STATE --> ENV
    STATE --> BOTS
    BOTS --> ENV
    ENV --> PYB["Python: VecEnv, trainer, benchmarks, studies"]
    STATE --> WEB["Browser: viewer and sandbox"]
    classDef todo stroke-dasharray: 5 5
    class KITS,ABIL,PARTS,SIGHT todo
```

A mechanic is switched by what the data holds, never by a flag in the tick (D-92): a champion whose kit lacks an ability cannot cast it, and a cost of zero makes a resource inert. That is what lets one stage's game be compared with the same game minus one mechanic. The parts are physical. None of them names a tactic.

### 1.6 The full map beside the lane

Status: implemented on 2026-12-29 (D-146), on `main` since the tag `milestone/full-map`. Explained in [full_map.md](full_map.md) §6 and [walkthroughs/e5_full_map.md](walkthroughs/e5_full_map.md).

```mermaid
flowchart TD
    subgraph Rules["Data"]
        LR["ruleset.toml<br/>minions, champion, Orb, items"]
        RR["rift/rules.toml<br/>roles, structures, camps, sight, gold"]
        MAP["rift/map.toml, terrain.txt<br/>places, paths, walls, brush"]
    end
    subgraph Shared["Written once: function templates in engine/core"]
        PH["Phases of a tick<br/>targeting, movement, attacks, projectiles,<br/>areas, damage, deaths, upkeep"]
    end
    subgraph Lane["The lane, engine/core"]
        S1["State, Tuning"]
        W1["lane_world.hpp<br/>answers of the lane"]
        T1["tick.cpp"]
    end
    subgraph Rift["The full map, engine/rift"]
        S2["RiftState, RiftTuning, RiftMap"]
        W2["rift_world.hpp<br/>answers of the full map"]
        T2["rift_tick.cpp<br/>and what only this map has:<br/>monsters, sight, structures, wards"]
    end
    LR --> S1
    LR --> S2
    RR --> S2
    MAP --> S2
    W1 --> PH
    W2 --> PH
    PH -->|"compiled for State"| T1
    PH -->|"compiled for RiftState"| T2
    S1 --> T1
    S2 --> T2
    T1 --> E1["VecEnv, two seats"]
    T2 --> E2["RiftVecEnv, ten seats"]
    T2 --> V["Browser viewer, replays"]
    T1 --> V
```

There is no common base class and no switch in the tick. The compiler makes one version of each phase for each world. The lane pays nothing for the map: its digests and its speed are what they were before.

## 2. The simulation

### 2.1 One tick

Status: steps 1 to 8 were implemented at stage S2 for minions and towers. Stage S3 (mechanics version 3, D-75) added the champion's part of steps 1 to 8 and implemented step 9 for levels, the end of a recall, regeneration and the fountain. In step 4 champions walk before minions (D-89). `advance` in `v2/engine/core/tick.cpp` runs the steps in the order drawn, and `phases.hpp` declares them. The diagram names the file of each part. F1 (mechanics version 5, D-139) added casts to step 1, the landing of marked areas to step 6 and mana to step 9. Passive gold and purchases come with F1.5. Step 10 is proposed, drawn dashed, and the comment in `advance` assigns it to stage R0. Explained in design.md §5.4, [walkthroughs/s2.md](walkthroughs/s2.md) §1.2 and [walkthroughs/s3.md](walkthroughs/s3.md) §1.2.

```mermaid
flowchart TD
    T0["1. Apply commands issued for this tick<br/>place, remove or damage a minion, tick.cpp<br/>champion orders, place a champion, set its level, champion.cpp"]
    T1["2. Spawn minions due this tick, tick.cpp<br/>then respawn champions whose time has come, champion.cpp"]
    T2["3. Select targets, minions and towers<br/>champions in both lists, the call for help, targeting.cpp"]
    T3["4. Move champions, champion.cpp<br/>then move minions and separate them, movement.cpp"]
    T4["5. Advance windups, launch attacks that complete<br/>minions, towers, champions, combat.cpp"]
    T5["6. Move projectiles, collect hits<br/>with the start time of each attack,<br/>then land the marked areas that are due, combat.cpp"]
    T6["7. Apply all damage of this tick together<br/>last-hit grace, kill credit and minion gold, combat.cpp"]
    T7["8. Resolve deaths. Minions give experience, the outer tower falls,<br/>combat.cpp. Champions die, champion.cpp"]
    T8["9. Champion upkeep. Levels, the end of a recall,<br/>regeneration, the fountain's healing, champion.cpp<br/>items count through champion_stats"]
    T9["10. Emit the tick's reward and events"]
    T0 --> T1 --> T2 --> T3 --> T4 --> T5 --> T6 --> T7 --> T8 --> T9
    classDef todo stroke-dasharray: 5 5
    class T9 todo
```

The order is fixed and is part of the mechanics version. Each step reads the state as it was when the step began, so no entity sees another's update from the same step. As built, steps 3 and 4 copy the state they read before they write, and steps 5 and 6 read only fields that no code in those steps writes, with one exception from S3. A tower's shot that hits a champion in step 6 raises that tower's ramp count, which only the same tower's shots read. Step 4 has two parts that each copy the state when they begin, champions first and minions second. A champion walks toward where its target stood when the step began. A minion reads the champions' new positions, so a minion that chases a champion stops half a unit inside its reach of where the champion is now, and step 5 finds the champion in reach. In the other order a minion stopped at the edge of its reach of where the champion had been, the champion's own step then carried it out of reach, and a champion that kept walking was never hit (D-89, finding M-1 of the S3 audit). A caster or a siege minion still never hits a champion that keeps walking, because it drops the champion during its windup (2.3, O-53). Damage is collected in steps 5 and 6 into an accumulator that is not part of the state, and applied in step 7. A projectile follows its target and lands when it is within one step of the target's centre, so S2 and S3 need no swept hit test.

Two facts cross from one tick to the next, and both are fields of the champion. When a champion begins a windup on the enemy champion in step 5, its `help_until` is set, and the minions read it in step 3 of the following ticks (the call for help, 2.3). When a champion's missile damages the enemy champion in step 7, the time is kept in the victim's `champion_hit_at`. The towers read it in step 3 of the next tick only (D-82, D-131), and step 8 reads it for up to 15 s to decide who is paid for a kill.

#### Kill credit on one tick

Status: implemented at stage S3 in `champion_gets_the_kill` and `apply_damage` (`v2/engine/core/combat.cpp`), decision D-79. The rule is design.md §5.4. It has not been checked against the reference game (O-18). Step 7 decides credit for each minion that took damage on the tick.

```mermaid
flowchart TD
    K0["Steps 5 and 6 collect every hit that lands on a minion.<br/>A minion's or a tower's hit keeps the sub-tick its attack began.<br/>The champion's hits are summed, with the earliest start among them."]
    K0 --> K1{"Step 7. Did a champion's hit land on this minion,<br/>and does the tick's damage reach its HP?"}
    K1 -->|"no"| K2["No credit. The damage is applied.<br/>When only minions hit it, the last-hit grace<br/>may hold it at one hundredth of a hit point (D-67)."]
    K1 -->|"yes"| K3["Add up the minion and tower hits whose attack<br/>began no later than the champion's.<br/>A hit that began at the same sub-tick counts as earlier."]
    K3 --> K4{"Do those hits leave the minion alive,<br/>and does the champion's hit then bring it to 0?"}
    K4 -->|"yes"| K5["Credited. The champion gets the minion's gold<br/>and one creep score."]
    K4 -->|"no"| K6["Not credited. Nobody is paid for this minion."]
```

A hit that lands on an earlier tick always comes first, because damage is applied tick by tick. Within one tick the order is by the start of each attack, not by the moment it lands, and a tie goes to the minion or the tower. Hits that began after the champion's attack do not count before it, even when they land on the same tick. The grace never holds a minion on a tick in which a champion's hit lands on it, and a minion already held by the grace can still be killed, and credited, by a champion. For example, an enemy caster minion has 30 HP, and on one tick two missiles land on it, one for 25 from a caster minion of the champion's team and one for 50 from the champion. If the champion's attack began first, no hit counts before it and the champion is credited. If both began at the same sub-tick, the minion's 25 counts first and leaves 5 HP, and the champion's hit still brings it to 0, so the champion is credited. If the minion's hit had been 30, it would count first and kill, and nobody would be paid. A champion that is dead when its missile lands is still credited and paid (D-89).

Experience does not depend on credit. In step 8 a minion that dies gives its experience to the enemy champion when that champion is alive and within 1,500 of the minion, whoever killed it (2.6).

### 2.2 What the state contains

Status: `State`, `WaveSpawner`, `Minion`, `Tower`, `Projectile` and `EntityRef` were implemented at stage S2 in `v2/engine/core/state.hpp` and `types.hpp`. Stage S3 (D-75) added `Champion`, the tower's `ramp` and `ramp_resets_at`, the projectile's `began_at` and `tower_slot`, and the reference kind `RefKind::Champion`. The field names shown are the code's. `SpellEntity` and the fields marked proposed are proposed. F1 (D-139) added the champion's mana and cooldown and the marked `Area`. F1.5 (D-142) added the champion's items and spent gold. Proposed are its buffered command (moved to S4a, D-87), the tower's plates and the random counter. Explained in design.md §5.3, [walkthroughs/s1.md](walkthroughs/s1.md) §2 and [walkthroughs/s2.md](walkthroughs/s2.md) §1.10.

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
        ramp
        ramp_resets_at
        plates_left (proposed)
    }
    class Projectile {
        pos
        target
        attack_damage
        began_at
        alive, source, tower_slot
        reserved
    }
    class EntityRef {
        serial
        kind
        slot
        reserved
    }
    class Champion {
        pos
        destination
        target
        hp
        gold
        xp
        creep_score
        attack_ready_at
        windup_began_at
        windup_ends_at
        respawn_at
        recall_ends_at
        fountain_heal_at
        help_until
        regen_carry
        alive, level, order, action
        champion_hit_at
        kills
        mana, mana_regen_carry
        orb_ready_at
        gold_spent, items
        buffered_command (proposed)
    }
    class Area {
        pos
        lands_at
        cast_at
        damage
        alive
    }
    class SpellEntity {
        <<proposed>>
        owner
        position
        expires_at
        held
    }
    State "1" *-- "1" WaveSpawner
    State "1" *-- "2, one per team" Champion
    State "1" *-- "4, outer and inner per team" Tower
    State "1" *-- "0..96, 48 per team" Minion
    State "1" *-- "0..128, 64 per team" Projectile
    State "1" *-- "0..16" SpellEntity
    Champion *-- EntityRef : target
    Minion *-- EntityRef : target
    Tower *-- EntityRef : target
    Projectile *-- EntityRef : target
    EntityRef ..> Minion : names by slot and serial
    EntityRef ..> Tower : names by slot
    EntityRef ..> Champion : names the enemy champion
```

Every collection has a fixed capacity. A reference to another unit is an `EntityRef`, which holds a slot and the unit's serial. A serial is never reused within a game, so a reference to a dead minion whose slot was reused is detectable (decision D-47). A reference always names a unit of the other team, so it holds no team. Towers have no serial, and a tower reference names its slot. Tower positions are in the ruleset, not in the state. The state holds no pointers, so copying its bytes makes a complete snapshot. A game that would exceed a capacity is marked failed in `failure` and stops (decision D-51).

As built at S3 (D-75), the state holds one `Champion` per team, between the spawner and the towers. A champion is never an empty slot. A dead one keeps its gold, experience, level and creep score, with `alive` 0, `hp` 0 and a `respawn_at` time. Gold, experience and HP are whole hundredths. What the champion is doing is two fields, as for a minion. Its `order` is `None`, `Move`, `Attack` or `Recall` (the `Order` type in `types.hpp`), and its `action` is `Free` or `WindingUp`. Its target is an `EntityRef` of kind `Minion`, `Tower` or `Champion`. A reference to the enemy champion has kind `Champion`, serial 0 and slot 0, because each team has one champion. Minions, towers and projectiles can hold such a reference too. `windup_began_at` is what lets a cancelled attack give its timer back (2.4), and `regen_carry` holds the part of the regeneration that is not yet a whole hundredth, so the rate is exact. A tower's `ramp` counts its recent hits on a champion. A projectile's `began_at` is the sub-tick at which its attack began, which kill credit reads (2.1), and `tower_slot` says which tower fired it.

### 2.3 A minion's behaviour

Status: implemented at stage S2, in `targeting.cpp` (phase 3), `movement.cpp` (phase 4) and `combat.cpp` (phases 5 to 8). Stage S3 added the enemy champion as a target, the call for help and the rule that drops a champion target (D-81). Several values the transitions use are assumed in `v2/data/ruleset.toml` (decisions D-65, D-66, D-68). Of the S3 rules, the duration of a call for help and the drop rule (O-45, O-53), the moment that starts a call and the need for the attacker to be in the minion's own acquisition range (O-49), and the rank of the enemy champion below a tower (O-50) are assumed. Explained in design.md §8.1 and [walkthroughs/s2.md](walkthroughs/s2.md) §1.3 to §1.5.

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
    Engaged --> Engaged : phase 3, free, retarget time or a call for help, a higher rank found
    Engaged --> Marching : phase 3, target gone, nothing in range
    Marching --> [*] : phase 8 at 0 HP, or a command in phase 1
    Engaged --> [*] : phase 8, or a command in phase 1
    WindingUp --> [*] : phase 8, or a command in phase 1
```

The state is two fields of `Minion`, `action` (`Free` or `WindingUp`) and `target`. Whether a free minion with a target walks or stands is decided each tick from the distance. The attack timer `attack_ready_at` is a separate field, so a minion is free as soon as its windup ends. The proposal of 2026-12-12 had a Recovering state after each attack, let a re-evaluation interrupt a windup, and had a transition for a call for help from an allied champion. As built there is no Recovering state and a minion re-evaluates only while it is free. From S3 a call for help makes a free minion re-evaluate at once, without waiting for `retarget_at`. "Target gone" includes, from S3, an enemy champion that died or walked out of the minion's acquisition range. A minion with a champion as its target walks after it while the champion stays inside that range.

Phase 3 chooses a minion's target as follows (`select_for_minion`).

```mermaid
flowchart TD
    START["Phase 3, each living minion,<br/>reading the copy taken when the phase began"] --> VALID{"Is the current target a living minion,<br/>a tower that can be attacked, or the enemy champion<br/>alive and inside the acquisition range?"}
    VALID -->|"yes"| DUE{"Free, and retarget_at reached,<br/>or a call for help now ranks the enemy champion first?"}
    DUE -->|"no"| KEEP["Keep the target"]
    DUE -->|"yes"| LOOK["Look for the best candidate in acquisition range.<br/>Switch only if its rank is higher.<br/>Set retarget_at to now plus the interval."]
    VALID -->|"no"| CANCEL["Cancel a windup in progress<br/>and give its attack timer back"]
    CANCEL --> PICK["Take the best candidate in acquisition range,<br/>or none"]
```

Ranks as built at S2, highest first: an enemy minion attacking an allied minion, an enemy tower attacking an allied minion, any other enemy minion, an enemy tower that can be attacked. Within a rank the closest wins, then the lower serial. "Attacking" means having begun a windup on the current target (the `engaged` flag). A tower keeps its target until that minion dies or leaves its range, then takes the minion in range that ranks first: siege, melee, caster, then the closest, then the lower serial.

Ranks as built at S3 (`Priority` in `targeting.cpp`, D-81), highest first.

1. The enemy champion, while a call for help lasts. That champion began a windup on the allied champion within the last 2.5 s, the allied champion stands within 1,000 of this minion, the attacker is inside this minion's acquisition range, and this minion is not attacking a tower.
2. An enemy minion attacking the allied champion.
3. An enemy minion attacking an allied minion.
4. An enemy tower attacking an allied minion.
5. Any other enemy minion.
6. An enemy tower that can be attacked.
7. The enemy champion, inside the acquisition range.

The call for help starts when the attacker's windup begins, so a windup that is then cancelled still draws minions. Attacking a minion draws nothing. A minion drops a champion target as soon as the champion leaves its acquisition range or dies, and cancels a windup on it with the timer given back. A caster reaches a champion within 663 of its centre and searches 700, and a siege minion 430 and 500, so a champion that walks away during their windup leaves before the windup ends. Neither ever hits a champion that keeps walking, and a cancelled windup on the enemy champion draws them at no cost. A melee minion, with a reach of 223 and a search of 500, does hit it. Whether the reference follows this drop rule is open question O-53, the most important open item of S3.

A tower from S3 (`select_for_tower`, D-82) takes the enemy champion only when no enemy minion is in its range, and keeps a champion target while the champion stays in range. One rule overrides its target. On the tick after the enemy champion's missile damaged the allied champion, if that ally is within 1,400 of the tower and the attacker is in the tower's range, the tower turns to the attacker. A windup in progress is cancelled with its timer given back, so the tower begins a new windup on the same tick (assumed, O-51).

Target priority of the reference game, highest first (reference fact): an enemy champion attacking an allied champion, an enemy minion attacking an allied champion, an enemy minion attacking an allied minion, an enemy tower attacking an allied minion, the closest enemy minion, the closest enemy champion. As built at S3 the engine follows this order. It places an enemy tower that can be attacked between the closest enemy minion and the closest enemy champion (assumed, O-50).

### 2.4 A champion's command execution

Status: implemented at stage S3 for basic attacks, in `champion.cpp` (orders in phase 1, respawn in phase 2, walking in phase 4, death in phase 8, upkeep in phase 9), `combat.cpp` (the attack in phase 5) and `game.cpp` (the checks on a step's commands). Decisions D-76, D-78, D-83 and D-89. Casting and Stunned come with the abilities at S4, and the single command buffer at S4a (D-87). They are drawn dashed. Explained in design.md §7.1 and §9.2.

```mermaid
stateDiagram-v2
    state "Idle, order None" as Idle
    state "Moving, order Move" as Moving
    state "Attack order, free" as Attacking
    state "WindingUp, order Attack" as WindingUp
    state "Recalling, order Recall" as Recalling
    state "Dead" as Dead
    state "Casting, S4" as Casting
    state "Stunned, S4" as Stunned

    [*] --> Idle : tick 0, at its fountain, level 1, full HP
    Idle --> Moving : phase 1, Move to a point
    Idle --> Attacking : phase 1, Attack a living enemy unit or a tower that can be attacked
    Idle --> Recalling : phase 1, Recall
    Moving --> Idle : phase 4, arrived at the point
    Attacking --> WindingUp : phase 5, target within reach and attack timer ready
    WindingUp --> Attacking : phase 5, windup ends, missile launched, next attack one period after this one began
    WindingUp --> WindingUp : phase 1, the same Attack again changes nothing
    WindingUp --> Idle : phase 1, any other order cancels the windup and gives the timer back
    WindingUp --> Idle : phase 4, the target died, windup cancelled, timer given back
    Attacking --> Idle : phase 4, the target died or can no longer be attacked
    Recalling --> Recalling : phase 1, Recall again changes nothing
    Recalling --> Idle : phase 7 damage, or phase 1 any other order
    Recalling --> Idle : phase 9, 8 s complete, now at its fountain
    Idle --> Dead : phase 8, HP at 0, or inside the enemy fountain
    Dead --> Idle : phase 2, respawn time reached, at its fountain with full HP
    Idle --> Casting : an ability with a cast time (the Orb has none and changes no state here)
    Casting --> Idle : cast time ends, spell takes effect, buffered command runs
    Moving --> Stunned : hit by a stun
    Stunned --> Idle : stun ends
    classDef todo stroke-dasharray: 5 5
    class Casting, Stunned todo
```

The state above is what the champion is doing, read from two fields, `order` and `action`. The **attack timer** `attack_ready_at` is a separate field, a time rather than a countdown. A new attack can begin only once that time has come, so moving between attacks never makes attacks faster. After a windup ends the champion is free at once. Under its Attack order it waits for the timer, and walks back into range first if the target has moved away. An Attack order walks the champion into range, measured between edges, and stops it half a unit inside (D-73).

Any order replaces any other in phase 1, and any living state can go to Dead. The diagram draws those arrows from a few states only, to stay readable. Where it shows Idle after an interruption, the champion goes straight on to the new order. Repeating the current Attack order, or a Recall during a recall, changes nothing, so an agent that issues its order at every decision still finishes a windup (D-76). A step takes one order per champion, and the engine refuses an order for a dead champion or an attack on a target that is not alive or cannot be attacked. `Game::step` also refuses a step that holds an order and a placement of the same champion, or an attack on a minion and a hand tool that takes that minion away, in either order, because one command would undo the other (D-89). An idle champion never picks a target on its own. A dead champion keeps its gold, experience and level, waits at its fountain and takes no commands (D-83). No command waits in a buffer at S3, because nothing in the basic-attack kit is a windup or cast that cannot be cancelled (D-76).

The timing of one basic attack, with attack speed AS and windup share w:

    attack time     T = 1 / AS
    windup          w · T              (the champion stands still and can cancel)
    damage lands    w · T + distance / missile speed  after the command
    next attack     T after this one began

For the reference champion at level 1, AS = 0.658 and w = 0.1875, so T = 1.52 s and the windup is 0.285 s.

As built at S3 (D-78), T is 45,592 sub-ticks at level 1 and the windup 8,548. A champion that attacks without a pause begins each attack at the exact sub-tick its timer allows, so its rate carries no rounding. The windup ends on the first tick at or after its exact end. The missile then follows its target at 1,800 units per second and lands on the tick the target's centre comes within one tick's flight (D-73). A cancelled windup sets the timer back to the moment that windup began, so it costs nothing and gains nothing. The windup's length and the period are fixed when the attack begins. The damage is read when the missile leaves, so a level gained during a windup raises the damage of that attack.

### 2.5 Commands, persistence and observation delay

Status: the timing is implemented at F0 Checkpoint A in `v2/engine/env` (D-96), with the starting values k = 4 ticks and d = 5 ticks. The Orb of the example is built (F1), and Repel is proposed. As built, an order taken at tick t first shows in the state of tick t + 1. The case of 5 ticks in the formula below therefore becomes 9, and a reaction takes 6 to 9 ticks ([learning_interface.md](learning_interface.md) §3.3). The viewer has an "agent timing" option of its own that approximates the timing for a human player. With it on, the viewer draws the lane 5 ticks late and sends the human's orders on every fourth tick only, and it says that it is an approximation. It does not use the engine's observation. In this example the agent's decision phase is 0 and the enemy's is 1, so the agent decides on ticks 100, 104, 108 and the enemy on 101, 105, 109. Explained in design.md §12.1 and §12.2.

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

Status: partly implemented at stage S3 (D-80, D-83), in `combat.cpp` (gold in phase 7, experience in phase 8) and `champion.cpp` (death in phase 8, respawn in phase 2, levels, the end of a recall, regeneration and the fountain in phase 9). S3 built minion gold by kill credit, experience by range, levels, death and respawn, recall, regeneration and the fountain's healing. Kill gold and kill experience followed at mechanics version 4 (D-131), the Orb's rank at version 5, and starting gold, passive gold, purchases and items at version 6 (D-142). Plates, tower gold and homeguard are not built and are drawn dashed. Explained in design.md §10 and [walkthroughs/f1_5.md](walkthroughs/f1_5.md).

```mermaid
flowchart TD
    LH["Killing hit on a minion<br/>credited by the start of the attack, 2.1"] --> G["Earned gold, the score<br/>Champion.gold"]
    K["Killing hit on the enemy champion<br/>kill gold"] --> G
    PL["Plate or tower destroyed"] --> G
    PASS["Starting gold and passive gold<br/>a function of the clock"] --> PURSE
    NEAR["Enemy minion dies within 1,500<br/>whoever killed it"] --> XP["Experience<br/>Champion.xp"]
    KXP["Enemy champion killed<br/>kill experience"] --> XP
    XP --> LV["Level<br/>HP, attack damage, armor, attack speed, regeneration<br/>the Orb's rank"]
    G --> PURSE["Gold to spend<br/>given + earned - gold_spent"]
    PURSE --> BASE{"At the fountain, or dead?"}
    BASE -->|"no"| PURSE
    BASE -->|"yes, by recall or death"| BUY["A BuyItem command<br/>owned parts are used up"]
    BUY --> ST["Item stats"]
    LV --> POW["Combat power"]
    ST --> POW
    POW --> LH
    POW --> K
    REC["Recall, 8 s standing still<br/>damage or a new order interrupts it"] --> BASE
    DEATH["Death<br/>respawn timer by level"] --> BASE
    BASE -->|"yes, while inside 1,000 of the fountain point"| HEAL["Healing, 2% of maximum HP every 0.25 s"]
    BASE -->|"on leaving it"| HOME["Homeguard, a faster walk back"]
    REC -. "minions die uncollected meanwhile" .-> COST["Gold and experience missed"]
    DEATH -.-> COST
    classDef todo stroke-dasharray: 5 5
    class PL,HOME todo
```

The reward counts only earned gold: killing hits on minions, killing hits on the enemy champion, and plates or towers. It is the difference between the two players. Everything else in the diagram matters to an agent only through its effect on those three sources.

As built at S3, the only gold is minion gold. A melee, caster and siege minion pay 20, 14 and 49, and the siege minion's gold rises by 1 per upgrade to 90. Experience is 62, 31 and 75 per minion, constant over the game (assumed, O-47), and reaches a champion within 1,500 of the dying minion (assumed, O-46). Levels come at 280 experience and then 100 more for each level, to level 18. A new level adds its HP to the champion's current HP. The statistics of each level come from a formula that is assumed (O-48). A champion that dies keeps its gold, experience and level, and its respawn time is the reference table's for its level, without the time factor after 15:00. Death pays the killer nothing yet. A recall is 8 s of standing still and ends at the fountain, and the walk back is the player's own Move order. A missile still in flight when a recall ends follows the champion to its fountain and lands there (O-54). The fountain's radius of 1,000 is assumed (D-83). No reward is computed yet. That is step 10 of the tick (2.1).

### 2.7 Lane geometry and the aiming grid

Status: the lane geometry is implemented as ruleset values (`v2/data/ruleset.toml`, group `lane`), and the viewer draws it from them. At stage S2 the tower and spawn positions came from the game's map data, with each tower 321 (outer) or 348 (inner) units to the side of the minions' path (decision D-61). The half-width of 600 and the fountain position are still assumed. Stage S3 added the fountain's radius of 1,000, also assumed (D-83), and lets champions walk the whole field between the two fountain points, while minions stay between the spawn points. The lane figure below shows the S2 positions along x (towers at ±1,864 and ±3,649, spawns at ±7,632), but `make_figures.py` keeps its own copy of the values, draws the towers on the centre line, and does not draw the fountain's radius. The aiming grid is proposed. Explained in design.md §6.1 and §12.3.

![Lane geometry](figures/lane_geometry.svg)

![Aiming grid](figures/aiming_grid.svg)

`python docs/v2/figures/make_figures.py` regenerates both figures.

### 2.8 One tick of the full map

Status: implemented on 2026-12-29 in `advance` of `v2/engine/rift/rift_tick.cpp`, in the order drawn. Blue steps are the shared phases of section 2.1. White steps exist only on this map. Explained in [walkthroughs/e5_full_map.md](walkthroughs/e5_full_map.md).

```mermaid
flowchart TD
    A["1. Commands, one row per champion<br/>Smite is a hit of this tick"] --> B["2. Waves, camps and champions that are due"]
    B --> C["3. Minions and towers choose targets"]
    C --> C2["3. Monsters choose targets<br/>leash and calls to the camp"]
    C2 --> D["4. Champions walk, around walls<br/>then minions along their lane"]
    D --> D2["4. Monsters walk or go home"]
    D2 --> E["5. Windups end in hits and launches"]
    E --> E2["5. Monster attacks"]
    E2 --> F["6. Projectiles fly, marked areas land"]
    F --> G["7. All damage at once, gold for last hits"]
    G --> G2["7. Damage to monsters, Baron's and<br/>the Elder's effects"]
    G2 --> H["8. Deaths of minions"]
    H --> H2["8. Structures fall, one opens the next<br/>a Nexus ends the game"]
    H2 --> I["8. Champion deaths, kill and assist gold"]
    I --> J["9. Levels, recall, regeneration"]
    J --> J2["9. Smite and ward charges, buffs,<br/>plates, inhibitors return"]
    J2 --> K["10. Every fourth tick:<br/>what each team sees"]
    classDef shared fill:#dbe9ff,stroke:#5b7fb5,color:#111
    class C,D,E,F,G,H,I,J shared
```

Sight comes last, so that a player decides on what was visible when the tick ended. It is refreshed every fourth tick, which is often enough for eyes and costs about a tenth of a tick.

## 3. Learning

### 3.1 The interaction loop

Status: implemented at F0 Checkpoint A (`lanesim.VecEnv`, `lanesim.rl`). The start book and the batch's snapshot were added at Checkpoint A.1 (D-114, D-115). Explained in [learning_interface.md](learning_interface.md) §1, §3.3 and §7.

```mermaid
sequenceDiagram
    participant T as Trainer, Python
    participant N as Policy and value networks, GPU
    participant B as Batched engine, C++ threads

    Note over B: every episode begins at 0:00<br/>or from an entry of the start book
    loop every environment step, all N games at once
        B->>T: observations for 2N players, rewards, masks
        T->>N: one forward pass, with recurrent state
        N->>T: action heads, values
        T->>B: 2N commands
        Note over B: every game advances k ticks.<br/>Seat i's order takes effect at tick T + phase i.<br/>Its next view is of tick T + k + phase i - d.
    end
    Note over T: after a fixed number of environment steps
    T->>T: compute advantages, bootstrap at cuts
    T->>N: PPO update on sequences
    opt at a checkpoint
        B->>T: snapshot of every game, saved with the networks and hidden states
    end
```

### 3.2 From state to action

Status: implemented at F0 Checkpoint A for the basic-attack lane (D-95, D-97). The dotted parts are options to be tested. The network is the first baseline, not a commitment. Explained in [learning_interface.md](learning_interface.md) §3, §4 and §6.

```mermaid
flowchart LR
    subgraph Obs["Observation, 517 values, built in C++"]
        NOW["As of now<br/>clock, own order and timers,<br/>own gold and experience"]
        OLD["As of d ticks ago<br/>own champion, enemy champion,<br/>4 towers, 16 + 16 minions,<br/>12 projectiles"]
    end
    NOW --> ENC["Encoder"]
    OLD --> ENC
    OLD -.-> SET["Entity attention<br/>over the same rows, later"]
    ENC --> GRU["Recurrent core, GRU"]
    GRU --> VERB["Verb head, masked<br/>Continue, Stop, Move, Attack, Recall,<br/>Cast at a unit, Cast at a point"]
    VERB --> DIR["Direction head, 16"]
    VERB --> DIST["Distance head, 4"]
    VERB --> UNIT["Unit head, masked<br/>16 enemy minions, champion, tower"]
    NOW --> CENC["Critic's own encoder and GRU<br/>no layer shared with the policy"]
    OLD --> CENC
    CENC --> VAL["Value"]
    PRIVS["Privileged state"] -.-> CENC
```

The probability of an action is the product over the heads its verb uses. With verb v, direction θ, distance ρ and unit u:

    π(a | o) = π(v | o) · π(θ | o, v)^[v uses θ] · π(ρ | o, v)^[v uses ρ] · π(u | o, v)^[v uses u]

Dotted arrows are options to be tested, not part of the first baseline. The heads were 10 verbs, 32 directions and 8 distances in the proposal of 2026-12-12. The built heads cover the four orders S3 has, and the grid is provisional (P-10).

### 3.3 The training pipeline

Status: a first form is implemented at F0 Checkpoint A: the current policy against itself, a share of games against scripted controllers, GAE with a bootstrap at each cut, the PPO update, checkpoints. Checkpoint A.1 added start books, controllers with an agent's timing, saved games in the checkpoint, and evaluation during training with early stopping (D-111 to D-117). The opponent pool of past snapshots and the health monitor's thresholds are proposed. Explained in design.md §13 and §14 and in [learning_interface.md](learning_interface.md) §5 and §6.

```mermaid
flowchart TD
    POOL["Opponent pool<br/>past snapshots"]
    CUR["Current policy"]
    MATCH["Matchmaking<br/>built: current against current, or a scripted controller<br/>proposed: past snapshots"]
    BOOK["Start book<br/>optional: saved states that episodes begin from"]
    CURVE["Evaluation on a held-out book<br/>learning curve, early stopping"]
    ROLL["Rollout<br/>N games, a fixed number of environment steps"]
    REW["Reward per environment step<br/>change in earned-gold difference"]
    BOOT["Value at the end of the segment<br/>and at each truncation"]
    GAE["Advantages by GAE"]
    PPO["PPO update<br/>clipped policy loss, value loss, entropy"]
    SNAP["Snapshot every so many updates"]
    HEALTH["Health monitor<br/>explained variance, KL, entropy"]

    CUR --> MATCH
    POOL --> MATCH
    MATCH --> ROLL
    BOOK --> ROLL
    ROLL --> REW --> GAE
    ROLL --> BOOT --> GAE
    GAE --> PPO --> CUR
    PPO --> HEALTH
    CUR --> CURVE
    CUR --> SNAP --> POOL
```

The learning signal, with reward r, value estimate V, decision interval kΔ seconds and half-life h seconds:

    γ   = 2^(−kΔ / h)
    δ_t = r_t + γ · V(s_{t+1}) − V(s_t)
    Â_t = Σ_{l ≥ 0} (γλ)^l · δ_{t+l}

At a truncation the sum stops, and V(s_{t+1}) is the critic's value of the state where the game was cut. The game is never treated as over. λ is given for k = 4 and converted to 0.95^(k/4) at the defaults, so that the sum covers the same game time at every k (D-111).

### 3.4 Evaluation by counterfactual branch

Status: built as a study at F0 Checkpoint D (`v2/studies/f0_decisions/`, [f0_decisions.md](f0_decisions.md)), from constructed situations. V1 implements the same design on its own engine. Branches start from one state with the same phases, delay buffer, memory and random draws. Branching at a moment inside a game between trained agents, as drawn below, has the parts it needs (D-115) and is not built as a tool. For scripted games on the full map it is, see section 3.7. Explained in design.md §15.1.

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

On the full map the same method values macro decisions, with scripts in place of trained agents and a list of jobs in place of a plan ([macro_results.md](macro_results.md)).

### 3.5 From facts to an objective

Status: implemented on 2026-12-29 in `v2/engine/env/rift_record.cpp` and `v2/python/lanesim/rift/rewards.py`. The trainer of section 3.6 has a critic of its own, whose value counts one short episode. A small win model exists as a study (`signals.py`), and no trainer uses it. Explained in [rewards.md](rewards.md).

```mermaid
flowchart LR
    ST["RiftState"] --> F["Facts<br/>34 numbers per champion,<br/>27 per team, no fog"]
    ST --> O["Observation<br/>917 numbers, only what<br/>the team can know"]
    F --> S["Score<br/>a weighted sum of facts,<br/>one number per champion"]
    S --> R["Reward<br/>its difference, or γφ(s′) − φ(s)<br/>against the other team,<br/>shared by team spirit"]
    F --> W["Win, loss"]
    W --> J["Objective<br/>reward, discount, horizon"]
    R --> J
    J --> T["Trainer"]
    O --> P["Policy"]
    P --> T
    F --> M["Metrics for people"]
    F --> C["Values of counterfactual branches"]
    T --> V["Critic: expected shaped return"]
    F -.-> WP["Win probability model"]
    classDef todo stroke-dasharray: 5 5
    class WP todo
```

Each layer can be recomputed from the one before it, so a recorded game can be scored again with another reward. **The four outputs on the right are different things.** A critic's value is in units of shaped return and is no win probability. A win probability is learned from winners alone. A counterfactual value is measured by playing on. The advisor will show the last two and never the first.

### 3.6 One learner that names jobs, and nine scripts

Status: implemented on 2026-12-29 as a study, in `v2/studies/rift_learning/` (`learner.py`, `scenes.py`, `decide.py`). It trains one champion at a time. Explained in [learning_architecture.md](learning_architecture.md) and [walkthroughs/mc1_mc2.md](walkthroughs/mc1_mc2.md).

```mermaid
flowchart TD
    SC["Scene<br/>a scripted game played to a moment,<br/>then one or two things arranged"] --> SN["Snapshot"]
    SN --> OBS["Observation of one seat<br/>917 numbers and the time left"]
    OBS --> POL["Learned: which job next<br/>a camp, a lane to farm or push,<br/>rest or hunt"]
    POL --> JOB["Scripted: how the job is carried out<br/>paths, attacks, skill shots, retreat, items"]
    JOB --> TICK["The engine advances 5 s at a time<br/>until the job is over"]
    NINE["Nine seats played by scripts"] --> TICK
    TICK -->|"asked again"| OBS
    TICK --> PAY["Pay of the whole decision<br/>gold and XP of the learner or the teams,<br/>a dragon at an assumed price"]
    PAY --> PPO["PPO, discounted by the real<br/>length of each decision"]
    PPO --> POL
    SN --> PLANS["Fixed plans from the same snapshot,<br/>two to four times, a few steps displaced"]
    PLANS --> VAL["The value of each plan after<br/>two minutes of it and three of scripts"]
    VAL --> JUDGE["Judgement on scenes kept out of training:<br/>value lost to the best plan, simple rules beside it"]
    POL --> JUDGE
```

**Choosing a plan by playing it out** uses the same scenes and no network (`belief.py`, `foresight.py`). Status: implemented on 2026-12-29 as a study. Explained in [mc1_mc2_more.md](mc1_mc2_more.md) §6.

```mermaid
flowchart LR
    TRUE["The true snapshot"] --> VIEW["What one team sees<br/>and saw last"]
    VIEW --> DRAW["16 snapshots that look the same<br/>other hidden enemies, another style,<br/>new dice"]
    LIB["Other scripted games"] --> DRAW
    DRAW --> ROLL["Every plan in every snapshot"]
    ROLL --> PICK["The plan with the best mean,<br/>pulled towards its usual worth"]
    PICK --> CHECK["Its value in the true game,<br/>in displacements nobody used"]
    TRUE --> CHECK
```

The line between the two boxes marked "learned" and "scripted" is the line between what these experiments can show and what they cannot. A policy that names "push the mid lane" at the right moment shows timing. How a wave is pushed was written by us.

### 3.7 A decision valued by playing on from one moment

Status: implemented on 2026-12-29 as a study, in `v2/studies/sev1/`. `playout.py` branches any scripted game of the full map and knows no strategy. A question is data, a `Scenario`. Explained in [sev1.md](sev1.md) and [walkthroughs/sev1.md](walkthroughs/sev1.md).

```mermaid
flowchart TD
    GAMES["Scripted games<br/>moments of the right minute"] --> SCENE["Scene<br/>chance draws every circumstance by itself:<br/>HP, waves, places, items, orders of others"]
    SCENE --> A["Plan A"]
    SCENE --> B["Plan B"]
    SCENE --> C["Plan C ..."]
    DICE["New dice<br/>the same for every plan of a scene,<br/>never those of the recorded game"] --> A
    DICE --> B
    DICE --> C
    A --> SAME["The same reactive script leads all ten<br/>once the plan is over"]
    B --> SAME
    C --> SAME
    SAME --> MARKS["Facts of teams and champions<br/>at 30, 60, 90, 120, 180 and 300 s"]
    MARKS --> LEAD["Differences in pairs,<br/>with intervals that count scripted games"]
    LEAD --> CLAIM["Claims written before<br/>supported, contradicted, negligible, open"]
    LEAD --> RULE["Rules that see the player's view,<br/>the whole state, or the orders too,<br/>judged on games they were not fitted on"]
    RULE --> WORTH["What choosing by the scene gains,<br/>and what knowing more gains"]
    EXPL["Exploring book<br/>may suggest claims"] -.->|"new scenes from new games"| CONF["Confirming book<br/>decides"]
```

A book is played once. The exploring and the confirming book share no scripted game.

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

### 4.2 Research progression

Status: F0, F1, F1.5 and the full map (E2 to E5) are done. The rest is proposed (D-90, D-138). The seven questions are those of [research_framework.md](research_framework.md) §2.1 (D-103). The stage list and each stage's scope are in [roadmap.md](roadmap.md).

```mermaid
flowchart LR
    F0["F0<br/>basic attacks,<br/>farming, spacing"] --> F1["F1<br/>mana, cooldowns,<br/>area ability"] --> E1["F1.5 (E1)<br/>items bought<br/>at home"] --> E2["E2 and E3<br/>river, objectives,<br/>jungle"] --> E4["E4 and E5<br/>more lanes,<br/>the whole map"]
    F1 -.->|"when a decision needs it"| F2["F2 to F4<br/>skillshots, a full kit,<br/>more champions"]
    subgraph Loop["At every stage"]
        direction TB
        Q1["PQ-1 Decision relevance: does the<br/>new fidelity change a decision?"]
        Q2["PQ-2 Cost: ticks, steps, transitions<br/>per second, training hours"]
        Q3["PQ-3 Learnability: training needed to<br/>beat the scripted controllers"]
        Q4["PQ-4 Behaviour: what appears that<br/>the reward does not name"]
        Q5["PQ-5 Transfer: does the previous<br/>policy speed learning?"]
        Q6["PQ-6 Substitutability: does a cheaper<br/>stand-in give the same decision values?"]
        Q7["PQ-7 Evaluation validity: are decision<br/>values stable across seeds?"]
    end
    F0 -.-> Loop
    E1 --> CAMP["Pre-registered campaign<br/>on a frozen game: findings"]
    E4 --> CAMP
    F0 -. "small tests of the method,<br/>from Checkpoint D" .-> ADV
    E1 --> ADV["Counterfactual evaluation<br/>of decisions, toward a<br/>post-game advisor:<br/>the primary objective"]
    E4 --> ADV
```

Results inside the loop are exploratory: they are about the simulator and the method. A finding about laning comes only from a campaign, by the method of §4.1.
