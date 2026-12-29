# Viewer v2

The viewer for the V2 lane simulator (roadmap stage S3), and a second page for recorded games of the full map (see
"The full map" below). It runs the C++ engine in the browser as WebAssembly. No
server simulates anything: the page, the engine module, the ruleset and the scenario files are static files. The
viewer draws what the engine reports and never computes a game rule itself. Since stage S3 a person can control a
champion in it and test the laning mechanics by hand.

## Commands

Run these in Git Bash. The engine module must be built first.

```bash
source v2/env.sh                                   # from the repository root, once per shell
cd v2 && cmake --preset wasm-release && cmake --build --preset wasm-release --target lanesim_wasm
cd viewer
npm install
npm run sync         # copy lanesim.wasm, ruleset.toml and the scenario files into public/
npm run dev          # the page on http://localhost:5183
npm run build        # typecheck, then build into dist/
npm test             # vitest: the real engine module under Node, champions, the scenario runner, the loop, the camera
npm run preview      # serve dist/ on http://localhost:5184
npm run check:page   # headless Edge walks the served page and writes screenshots to runs/v2/s3/viewer/
npm run check:rift   # the same for the full map's page, into runs/v2/rift/viewer/. It needs a replay in its library.
```

`dev`, `build` and `test` run `sync` first. `sync` reads the build root from `LANESIM_BUILD_ROOT` and falls back to
`~/.cache/lanesim-build/engine`. `check:page` takes a base URL and an output folder as arguments, and plays back the
replay named by `LANESIM_PYTHON_REPLAY` when that variable is set.

## The full map

`rift.html` plays recorded games of the full map: three lanes, ten champions, the jungle, the objectives and the fog.
It only plays back. Nobody controls a champion there. "Full map" and "Lane viewer" in the top bars lead from one page
to the other.

**Replays.** The page lists the games of `public/replays/rift/index.json`, and a file can also be opened by hand or
dropped onto the page. The command that records the games writes the folder. It is not committed.

```json
[
  {"file": "game_1.rift", "title": "Pushers against farmers", "description": "What to watch.",
   "start_tick": 9000, "focus": {"team": 0, "champion": 1}}
]
```

`start_tick` is where the page starts to play. `focus` is what it shows first: a champion (0 top, 1 jungle, 2 mid,
3 carry, 4 support), which it selects, or a point `{"x": 0, "y": 0}`, which it zooms in on. Both are optional.

**Links.** `rift.html?replay=FILE` opens a file of the folder. `&tick=N` starts there, `&paused=1` starts paused,
`&speed=N` sets the speed, `&fog=0` or `&fog=1` shows what that team sees, `&theme=light` or `&theme=dark` sets the
colours.

| Input | What it does |
|---|---|
| Drag, wheel | Pan and zoom |
| Click | Selects a champion, a structure, a monster or a minion. The inspector follows it. |
| Click on the timeline | Goes to that time. Marks above the line are team 0's kills, structures and monsters, below it team 1's. |
| Space, `.` and `,` | Play or pause, one tick on, one tick back |
| Left and right arrow, `+` and `-` | Five seconds back or on, speed (0.25 to 64 times) |
| V | Fog: off, team 0's sight, team 1's sight |
| F, M, Esc | Follow the selected champion, the whole map, select nothing |
| 1 to 5, 6 to 0 | Selects a champion of team 0 or team 1 |

**Drawn.** Champions are discs with the letter of their role (T, J, M, C, S) and their level at the health bar. Melee
minions are small discs, casters triangles, siege minions squares. Towers are squares with a hole, inhibitors diamonds,
each Nexus a hexagon, monsters violet discs. A ring around a champion is a recall (light blue) or a buff. Notches on a
tower's bar show where its plates break. With the fog on, the ground that the team does not see is dark, what it
does not see is not drawn, and an enemy champion it lost sight of stands as a faint disc at its last place with the
time since then. The dark ground is computed on a grid of 100 units. Whether a unit is drawn is the engine's own
answer, so an enemy can stand on dark ground: the engine reveals a champion that attacks for two seconds. The
scoreboard, the inspector and the health of structures show the truth whatever the fog shows.

**Verified.** The page compares the state with the digests in the file, first in the background for the whole game. When
one differs it says so, and it plays the recorded orders to the end all the same.

## Links

`?scenario=ID` starts a scenario. `&tick=N` runs N more ticks before the first frame. `&paused=1` starts paused.
`&view=lane` or `&view=mid` picks the camera. `&theme=light` or `&theme=dark` overrides the system's colour scheme.

## Panels

| Panel | What it does |
|---|---|
| Top bar | Game time, tick, session, waves, minion counts, the two camera views, and the switches that show or hide panels |
| Scenarios (left) | The library from the scenario files, grouped. Choosing one starts it. Below the list: its setup, what to watch, its prediction, the measured result and verdict, the ruleset values it changes, and any command the engine refused. "Reset" starts it again without what was done by hand. "Replay with my changes" starts it again and repeats what was done by hand at the same ticks. "Free play" is the standard game from 0:00, and "Put both champions at their outer towers" skips the walk from the fountains. |
| Pinned unit (right) | Click a minion, a champion, a tower or a shot with the inspect tool or the play tool. The panel follows it until it is gone, then says when it went. Targets and attackers are buttons that pin that unit. A pinned champion shows every field the engine reports, with its timers in seconds, and a control that sets its level. |
| Play (right, with the play tool) | Which champion you control, the scripted controller of each team, the camera that follows your champion, and agent timing. |
| Champions (bottom, with the play tool or while you control a champion) | For the champion you control: HP, level, XP and the XP at which the next level comes, gold, creep score, the attack timer, the order, and the countdown of a recall or a respawn. For the other champion: HP, level, gold, creep score, the order and the countdowns. |
| Overlays (right) | Target lines, windup rings, tower ranges, attack ranges, acquisition ranges, collision radii, the centre line and the distance grid. Each checkbox has a tooltip that says what is drawn. |
| Wave position over time | Each team's front, the fight position and the minion counts against game time, sampled every 15 ticks from the start of the session. Bands show how far each tower reaches along the centre line, and ticks at the top show wave spawns. "Compare with" overlays a recorded history from `scenario_results.json` or the run kept by "Pin this run". Clicking a time goes there by running the session again from tick 0. |
| Bottom bar | The tools (inspect, play, place, remove, damage), restart, play, single step, speeds from 0.1 to 16 times, skips (10 s, 30 s, next wave), replay save and load, and the overview strip |

Every hand tool action is an engine command. It is kept in the session, so a saved replay holds it and a seek or a
replay from the start repeats it. The same holds for every order given to a champion. The choice of who controls a
champion is kept in the session too, at the tick it was made, so a seek gives each champion the same controller again.

## Playing a champion

Choose the play tool in the bottom bar. The Play panel opens on the right.

| Control | What it does |
|---|---|
| You control | Team 0's champion, team 1's champion, or nobody |
| Right click on the ground | A Move order to that point. A click beside the field goes to the nearest point of the field. |
| Right click on an enemy minion, an enemy tower that can be attacked, or the enemy champion | An Attack order on it. The nearest such unit under the cursor is taken, with a few pixels of tolerance, and a red ring shows it before the click. |
| S | A Stop order |
| B | A Recall order |
| Left click, drag, wheel | Pin a unit, pan and zoom, as with the inspect tool |
| Team 0 controller, team 1 controller | None, or one of the engine's scripted controllers: still, passive, last hitter, pusher |
| Follow my champion | Keeps your champion in the middle of the view. Dragging the lane or choosing a view ends it. |
| Agent timing | See below |

Each of these orders is one engine command. The viewer adds no help: no attack-move, no automatic attack and no
automatic last hit. A champion with no order stands still, because the engine has no automatic target acquisition
(decision D-27). The engine checks every order. When it refuses one, for a dead champion or a target that is gone,
the hint above the bottom bar shows its reason.

The controller of the champion you control is off while you control it, and comes back when you give control to
nobody or take the other champion. A controller's commands are recorded by the engine, so a saved replay needs no
controller to play back.

The lane view reaches from fountain to fountain. The shaded half circles at the ends are the fountain areas: a
champion is healed in its own and dies in the other team's.

| Drawn | Meaning |
|---|---|
| A disc with a number | A champion in its team's colour, with its level. It is larger than any minion. The bar above it is its HP. |
| A faded disc at a fountain, "respawns in" | A dead champion and the time until it respawns |
| A circle around your champion | Its attack range, drawn from its centre out to where the edge of a target must be. "Attack ranges" in the overlays draws it for the other champion. |
| A thick arc close around a champion | The windup of its attack, from the tick it began to the tick it ends. The hit or the shot comes when the ring closes. |
| A thin arc in the same place | The attack timer: it closes when the next attack may begin |
| A wider arc, "recall" | A recall being channelled, and the time left |
| A dashed line to a cross | The destination of a Move order |
| A line to a unit with a dot | The target of an Attack order: solid while the attack winds up, dashed otherwise |
| A dot with a heavy outline | A champion's shot |
| "ramp 2" above a tower | The tower's count of hits on a champion, which resets 5 s after the last one |
| A ring that shrinks | Where the last order was clicked |

Target lines of minions and towers end on a champion when the champion is their target.

### Agent timing

Agent timing is off by default. It is an approximation made in the viewer. The engine's own observation module is
not built yet, and this option does not stand in for it.

With it on, the lane is drawn as it was 5 ticks ago. The panels keep showing the current tick. An order is sent only
on a decision tick, which is a tick whose remainder by 4 equals the phase chosen in the Play panel. An order given
between two decision ticks waits for the next one, and a later order replaces one that still waits. The session
keeps each order at the tick it was sent, so a replay of the session does not depend on this option.

The front of a team is the x of its foremost living minion. The fight position is the midpoint of the two fronts
while they are closer than the largest acquisition range of the ruleset.

## Scenario files

The files live in `v2/data`. The S2 study scripts generate `scenarios.json` and `scenario_results.json`. Stage S3
adds `scenarios_s3.json` and `scenario_results_s3.json` in the same shapes. The viewer reads the second pair when
it is there and lists both libraries together. A missing second pair is normal. The viewer checks every file when it
loads and stops with a message that names the entry it cannot read. An id may be used once across the scenario files.

`scenarios.json`:

```json
{
  "format": 1,
  "scenarios": [
    {
      "id": "sample",
      "group": "Surplus",
      "title": "Three extra casters for team 0",
      "setup": "...", "watch": "...", "prediction": "...",
      "ruleset": {"waves.first_spawn_ms": 3600000},
      "start_s": 0,
      "duration_s": 60,
      "compare_with": "neutral",
      "bots": [null, "last_hitter"],
      "play_as": 0,
      "commands": [
        {"tick": 0, "op": "place", "team": 0, "kind": "melee", "x": -300, "y": 0},
        {"tick": 90, "op": "damage", "team": 1, "serial": 1, "amount": 20000},
        {"tick": 150, "op": "remove", "team": 1, "serial": 2},
        {"tick": 0, "op": "place_champion", "team": 0, "x": -1800, "y": 0},
        {"tick": 0, "op": "level", "team": 1, "level": 3},
        {"tick": 30, "op": "move", "team": 1, "x": 900, "y": -100},
        {"tick": 60, "op": "attack", "team": 1, "target": "minion", "serial": 1},
        {"tick": 300, "op": "stop", "team": 1},
        {"tick": 330, "op": "recall", "team": 1}
      ]
    }
  ]
}
```

- `ruleset` maps a key of `ruleset.toml` to a whole number. The viewer replaces the `value` line of that table in the
  base ruleset's text and hands the text to the engine. An unknown key stops the scenario from starting.
- A command of tick T is sent when the game stands at tick T, and the step from T to T + 1 applies it. Commands of
  one tick are sent in file order, and the list must be ordered by tick. `amount` is in hundredths of a hit point.
- A command that names a serial relies on the deterministic spawn order. If the engine refuses a command, the
  scenario panel shows it with the engine's reason and the run continues.
- `bots` is optional. It names the scripted controller of each team's champion when the scenario starts: `null`,
  `"still"`, `"passive"`, `"last_hitter"` or `"pusher"`.
- `play_as` is optional. It is `0`, `1` or `null`: the champion the person at the page controls when the scenario
  starts. That team's controller is off until the person gives control back.
- `place_champion` and `level` are sandbox commands. `move`, `attack`, `stop`, `recall`, `cast` (`x`, `y`) and `buy` (`item`, a number from 0 in the order of the ruleset) are champion orders.
- In free play the shop stands in the play panel. You can buy in your own fountain or while dead, and the scripted controllers buy too. In a saved scenario they do not.
  The `target` of an attack is `"minion"`, `"tower"` or `"champion"`, always on the other team. Its `serial` is the
  minion's serial, the tower's slot (0 outer, 1 inner), or 0 for the champion.
- The session runs silently to `start_s` and then plays. `duration_s` sets the length of the plot's time axis when
  "Full length" is on. `compare_with` names the scenario whose recorded history is overlaid by default.

`scenario_results.json`:

```json
{
  "format": 1,
  "results": {
    "sample": {
      "measured": "...",
      "verdict": "matches",
      "history": {"every_s": 1, "front0": [null, -7600], "front1": [null, 7600], "count0": [0, 3], "count1": [0, 3]}
    }
  }
}
```

`history` may be `null`. The four history lists have one entry per `every_s` seconds from 0:00. A front is `null` while its team has no
minion. The verdicts "matches" and "differs" are coloured, and any other text is shown as it is.

## Layout

| File | Role |
|---|---|
| `src/engine.ts` | Typed wrapper over the C interface in `v2/bindings/wasm/exports.cpp`. Decodes the minion, champion, tower and projectile records and checks their sizes against the module's at load |
| `src/scenario.ts` | The shapes of the scenario files, their checks, the joining of the libraries, and the ruleset override patch |
| `src/sim.ts` | The loop: fixed timestep, speeds, stepping, command feeding, seeking, replays, the hand tools, champion orders, controllers, agent timing, the pinned unit |
| `src/history.ts` | The wave-position samples of a run |
| `src/interpolate.ts` | Positions between two ticks, keyed by team and serial for minions and by team for champions |
| `src/camera.ts` | Camera arithmetic: fit, zoom around a point, clamp, distance marks |
| `src/scene.ts` | The canvas renderer and pointer input, for the main view and the overview strip |
| `src/plot.ts` | The canvas renderer of the wave-position plot |
| `src/rift/engine.ts` | Typed wrapper over the full map's C interface in `v2/bindings/wasm/rift_exports.cpp`, with the records of `v2/engine/rift/rift_view.hpp` |
| `src/rift/playback.ts` | The loop of the full map's page: speeds, stepping, going to a tick, the background scan for events |
| `src/rift/scene.ts`, `src/rift/camera.ts` | The full map's canvas, pointer input, camera and picture of the ground |
| `src/rift/main.tsx`, `src/rift/*.tsx`, `src/rift/library.ts` | The page, its panels and the replay library |
| `src/App.tsx`, `src/ui/` | Panels, controls and readouts. `ui/PlayPanel.tsx` and `ui/ChampionHud.tsx` belong to the play tool |
| `scripts/sync.mjs` | Copies the engine module and the data files into `public/` |
| `scripts/check-page.mjs`, `scripts/check-rift-page.mjs` | Drive the real pages over the DevTools protocol. `scripts/browser.mjs` holds what both need |
