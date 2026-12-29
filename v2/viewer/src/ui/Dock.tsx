import { useRef, type RefObject } from 'react';
import { KIND_NAMES, MINION_KINDS, TEAMS, type MinionKind, type Team } from '../engine';
import type { ToolMode } from '../scene';
import { SPEEDS, type Simulation, type Status } from '../sim';
import { KindIcon, PauseIcon, PlayIcon, RestartIcon, StepIcon } from './icons';

export interface ToolChoice {
  mode: ToolMode;
  team: Team;
  kind: MinionKind;
  damage: { how: 'by' | 'to'; hp: number };
}

interface Props {
  sim: Simulation;
  status: Status;
  tool: ToolChoice;
  placeBlocked: string | null;
  overviewRef: RefObject<HTMLCanvasElement | null>;
  onTool(tool: ToolChoice): void;
  onSave(): void;
  onLoad(file: File): void;
}

const MODES: ReadonlyArray<[ToolMode, string, string]> = [
  ['inspect', 'Inspect', 'Click a minion, a champion, a tower or a shot to pin it'],
  ['play', 'Play', 'Give orders to a champion: right click to move or attack, Q to cast, S to stop, B to recall'],
  ['place', 'Place', 'Click the lane to place a minion'],
  ['remove', 'Remove', 'Click a minion to take it off the lane'],
  ['damage', 'Damage', 'Click a minion to take hit points from it'],
];

function capital(text: string): string {
  return text[0].toUpperCase() + text.slice(1);
}

export function Dock({ sim, status, tool, placeBlocked, overviewRef, onTool, onSave, onLoad }: Props) {
  const fileInput = useRef<HTMLInputElement>(null);
  const playback = status.mode === 'playback';
  const endedReason = playback ? 'The playback has ended' : 'The game has stopped';
  const handBlocked = sim.handBlocked();
  const tps = sim.engine.ticksPerSecond;

  return (
    <div className="panel dock">
      <div className="dock-row">
        <div className="group tools">
          <div className="segments modes" role="group" aria-label="Tool">
            {MODES.map(([mode, label, title]) => {
              const blocked = mode === 'inspect' ? null : handBlocked;
              return (
                <button
                  key={mode}
                  aria-pressed={tool.mode === mode}
                  disabled={blocked !== null}
                  title={blocked ?? title}
                  onClick={() => onTool({ ...tool, mode })}
                >
                  {label}
                </button>
              );
            })}
          </div>
          {tool.mode === 'place' && (
            <>
              <div className="segments" role="group" aria-label="Team">
                {TEAMS.map((team) => (
                  <button key={team} aria-pressed={tool.team === team} onClick={() => onTool({ ...tool, team })}>
                    <i className={`swatch team-${team}`} />
                    Team {team}
                  </button>
                ))}
              </div>
              <div className={`segments kinds team-${tool.team}`} role="group" aria-label="Minion kind">
                {MINION_KINDS.map((kind) => (
                  <button
                    key={kind}
                    aria-pressed={tool.kind === kind && placeBlocked === null}
                    disabled={placeBlocked !== null}
                    title={placeBlocked ?? `Click the lane to place a ${KIND_NAMES[kind]} minion`}
                    onClick={() => onTool({ ...tool, kind })}
                  >
                    <KindIcon kind={kind} />
                    {capital(KIND_NAMES[kind])}
                  </button>
                ))}
              </div>
            </>
          )}
          {tool.mode === 'damage' && (
            <>
              <div className="segments" role="group" aria-label="How to damage">
                <button
                  aria-pressed={tool.damage.how === 'by'}
                  title="Take this many hit points away"
                  onClick={() => onTool({ ...tool, damage: { ...tool.damage, how: 'by' } })}
                >
                  By
                </button>
                <button
                  aria-pressed={tool.damage.how === 'to'}
                  title="Bring the minion down to this many hit points"
                  onClick={() => onTool({ ...tool, damage: { ...tool.damage, how: 'to' } })}
                >
                  Down to
                </button>
              </div>
              <label className="field">
                <input
                  className="damage-amount"
                  type="number"
                  min={tool.damage.how === 'by' ? 1 : 0}
                  step={10}
                  value={tool.damage.hp}
                  aria-label="Hit points"
                  onChange={(event) => {
                    const hp = Math.max(0, Math.floor(Number(event.target.value)) || 0);
                    onTool({ ...tool, damage: { ...tool.damage, hp } });
                  }}
                />
                <span className="quiet">HP</span>
              </label>
            </>
          )}
        </div>

        <div className="group transport">
          <button
            className="icon"
            title={playback ? 'Play the replay again from tick 0' : 'Start this session again without what the hand tools did'}
            aria-label="Restart"
            onClick={() => sim.restart()}
          >
            <RestartIcon />
          </button>
          <button
            className="icon primary"
            disabled={status.ended}
            title={status.ended ? endedReason : status.running ? 'Pause (Space)' : 'Play (Space)'}
            aria-label={status.running ? 'Pause' : 'Play'}
            onClick={() => sim.toggleRunning()}
          >
            {status.running ? <PauseIcon /> : <PlayIcon />}
          </button>
          <button
            className="icon"
            disabled={status.running || status.ended}
            title={status.ended ? endedReason : status.running ? 'Pause to step one tick' : 'Step one tick (.)'}
            aria-label="Step one tick"
            onClick={() => sim.stepOnce()}
          >
            <StepIcon />
          </button>
          <div className="segments speeds" role="group" aria-label="Speed" title="Speed. The + and - keys change it.">
            {SPEEDS.map((speed) => (
              <button key={speed} aria-pressed={status.speed === speed} aria-label={`${speed} times speed`} onClick={() => sim.setSpeed(speed)}>
                {speed}×
              </button>
            ))}
          </div>
          <output className="speed-value" hidden>
            {status.speed}×
          </output>
          <span className="quiet group-label">Skip</span>
          <div className="segments skips" role="group" aria-label="Skip ahead">
            <button disabled={status.ended} title="Run 10 seconds of game time at once" onClick={() => sim.runTicks(10 * tps)}>
              10 s
            </button>
            <button disabled={status.ended} title="Run 30 seconds of game time at once" onClick={() => sim.runTicks(30 * tps)}>
              30 s
            </button>
            <button
              disabled={status.ended}
              title="Run to the moment the next wave's first minions stand on the lane"
              onClick={() => sim.skipToNextWave()}
            >
              Next wave
            </button>
          </div>
        </div>

        <div className="group">
          <span className="quiet group-label">Replay file</span>
          <button
            disabled={playback}
            title={playback ? 'Only a live game can be saved' : 'Download this game, with every scripted and hand command, as a replay file'}
            onClick={onSave}
          >
            Save
          </button>
          <button
            title="Play back a replay file. A file can also be dropped on the page."
            onClick={() => fileInput.current?.click()}
          >
            Load
          </button>
          <input
            ref={fileInput}
            type="file"
            accept=".lsreplay"
            hidden
            onChange={(event) => {
              const file = event.target.files?.[0];
              if (file !== undefined) {
                onLoad(file);
              }
              event.target.value = '';
            }}
          />
        </div>
      </div>
      <canvas ref={overviewRef} className="overview" aria-label="Overview of the whole lane. Click or drag to move the view." />
    </div>
  );
}
