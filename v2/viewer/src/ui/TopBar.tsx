import type { ReactNode } from 'react';
import type { ViewName } from '../camera';
import { TEAMS } from '../engine';
import { clock, count, failureText } from '../format';
import type { Simulation, Status } from '../sim';

function Session({ sim, status }: { sim: Simulation; status: Status }) {
  const engine = sim.engine;
  let message: ReactNode = null;
  let action: ReactNode = null;
  let tone = 'plain';

  if (status.mode === 'playback') {
    const length = `${count(status.replayTicks)} ticks, ${clock(status.replayTicks, engine.ticksPerSecond)}`;
    const result =
      status.playback === 'finished'
        ? 'Verified: every state digest matched'
        : status.playback === 'diverged'
          ? `Diverged at tick ${count(status.tick)}: the state does not match the recording`
          : null;
    tone = status.playback === 'playing' ? 'plain' : status.playback === 'finished' ? 'good' : 'bad';
    message = (
      <>
        <span className="session-title">Playback</span>
        <span className="session-text" title={status.replayName}>
          {status.replayName} ({length})
        </span>
        <progress className="session-progress" max={Math.max(status.replayTicks, 1)} value={status.tick} />
        {result !== null && <span className="session-result">{result}</span>}
      </>
    );
    action = <button onClick={() => sim.newGame()}>Back to a live game</button>;
  } else if (status.failure !== 0) {
    tone = 'bad';
    message = (
      <>
        <span className="session-title">Game stopped</span>
        <span className="session-result">
          At tick {count(status.tick)}, {failureText(status.failure, engine.minionsPerTeam)}.
        </span>
      </>
    );
    action = <button onClick={() => sim.restart()}>Restart</button>;
  } else {
    return null;
  }

  return (
    <div className={`panel session session-${tone}`} role="status">
      {message}
      {action}
    </div>
  );
}

export interface PanelsOpen {
  scenarios: boolean;
  side: boolean;
  plot: boolean;
  details: boolean;
}

interface Props {
  sim: Simulation;
  status: Status;
  open: PanelsOpen;
  onOpen(open: PanelsOpen): void;
  onView(view: ViewName): void;
}

export function TopBar({ sim, status, open, onOpen, onView }: Props) {
  const engine = sim.engine;
  const scenario = sim.scenario();
  const sessionName = scenario !== null ? scenario.title : status.session.kind === 'replay' ? 'Playback' : 'Free play';
  return (
    <>
      <div className="top-left">
        <div className="panel readouts">
          <div className="clock">
            <span className="clock-time">{clock(status.tick, engine.ticksPerSecond)}</span>
            <span className="quiet">tick {count(status.tick)}</span>
          </div>
          <div className="readout session-name" title={sessionName}>
            <span className="quiet">{scenario !== null ? 'Scenario' : 'Session'}</span>
            <span className="session-name-text">{sessionName}</span>
          </div>
          <div className="readout">
            <span className="quiet">Waves</span>
            <span>{count(status.wavesStarted)}</span>
          </div>
          <div className="readout">
            <span className="quiet">Minions</span>
            {TEAMS.map((team) => (
              <span key={team} className="team-count" title={`Team ${team}`}>
                <i className={`swatch team-${team}`} />
                {status.minions[team]}
              </span>
            ))}
            <span className="quiet">of {engine.minionsPerTeam} per team</span>
          </div>
        </div>

        <Session sim={sim} status={status} />
      </div>

      <div className="panel views">
        <a className="page-link quiet" href="./rift.html" title="The viewer for recorded games on the full map">
          Full map
        </a>
        <span className="quiet group-label">View</span>
        <button title="Fit the lane from fountain to fountain" onClick={() => onView('lane')}>
          Whole lane
        </button>
        <button title="Fit the stretch between the outer towers" onClick={() => onView('mid')}>
          Midpoint
        </button>
        <span className="quiet group-label">Panels</span>
        <button aria-pressed={open.scenarios} onClick={() => onOpen({ ...open, scenarios: !open.scenarios })}>
          Scenarios
        </button>
        <button aria-pressed={open.plot} onClick={() => onOpen({ ...open, plot: !open.plot })}>
          Plot
        </button>
        <button aria-pressed={open.side} onClick={() => onOpen({ ...open, side: !open.side })}>
          Overlays
        </button>
        <button
          className="details-toggle"
          aria-pressed={open.details}
          title="State digest, ruleset hash, every ruleset value, and the keys"
          onClick={() => onOpen({ ...open, details: !open.details })}
        >
          <span className="quiet">State</span> {status.digest.slice(0, 8)}
        </button>
      </div>
    </>
  );
}
