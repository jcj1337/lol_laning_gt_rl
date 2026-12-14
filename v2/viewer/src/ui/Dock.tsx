import { useRef, type RefObject } from 'react';
import { KIND_NAMES, MINION_KINDS, TEAMS, type MinionKind, type Team } from '../engine';
import { SPEEDS, type Simulation, type Status } from '../sim';
import { KindIcon, PauseIcon, PlayIcon, RestartIcon, StepIcon } from './icons';

export interface ToolChoice {
  team: Team;
  /** The kind the next click places, or null while the tool is down. */
  kind: MinionKind | null;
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

function capital(text: string): string {
  return text[0].toUpperCase() + text.slice(1);
}

export function Dock({ sim, status, tool, placeBlocked, overviewRef, onTool, onSave, onLoad }: Props) {
  const fileInput = useRef<HTMLInputElement>(null);
  const playback = status.mode === 'playback';
  const endedReason = playback ? 'The playback has ended' : 'The game has stopped';

  return (
    <div className="panel dock">
      <div className="dock-row">
        <div className="group">
          <span className="quiet group-label">Place</span>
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
                onClick={() => onTool({ ...tool, kind: tool.kind === kind ? null : kind })}
              >
                <KindIcon kind={kind} />
                {capital(KIND_NAMES[kind])}
              </button>
            ))}
          </div>
        </div>

        <div className="group transport">
          <button className="icon" title="Restart from tick 0" aria-label="Restart" onClick={() => sim.restart()}>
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
          <div className="speed" role="group" aria-label="Speed">
            <button
              className="icon"
              disabled={status.speed === SPEEDS[0]}
              title="Slower (-)"
              aria-label="Slower"
              onClick={() => sim.changeSpeed(-1)}
            >
              −
            </button>
            <output className="speed-value">{status.speed}×</output>
            <button
              className="icon"
              disabled={status.speed === SPEEDS[SPEEDS.length - 1]}
              title="Faster (+)"
              aria-label="Faster"
              onClick={() => sim.changeSpeed(1)}
            >
              +
            </button>
          </div>
        </div>

        <div className="group">
          <span className="quiet group-label">Replay</span>
          <button
            disabled={playback}
            title={playback ? 'Only a live game can be saved' : 'Download this game as a replay file'}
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
