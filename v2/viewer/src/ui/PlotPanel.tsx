import { useEffect, useRef, useState } from 'react';
import { KIND_NAMES, MINION_KINDS, TEAMS } from '../engine';
import { clock, hitPoints, units } from '../format';
import { drawPlot, secondsAt, valuesAt, type PlotValues } from '../plot';
import type { Trace } from '../scenario';
import type { Simulation, Status } from '../sim';
import type { Library } from './ScenarioPanel';

/** What is overlaid on the plot: nothing, the pinned run, or a scenario's recorded history. */
export type CompareChoice = { kind: 'none' } | { kind: 'pinned' } | { kind: 'recorded'; id: string };

interface Props {
  sim: Simulation;
  status: Status;
  library: Library;
  compare: CompareChoice;
  pinned: Trace | null;
  onCompare(choice: CompareChoice): void;
  onPin(): void;
}

function choiceValue(choice: CompareChoice): string {
  return choice.kind === 'recorded' ? `recorded:${choice.id}` : choice.kind;
}

function Values({ label, values, dashed }: { label: string; values: PlotValues | null; dashed: boolean }) {
  if (values === null) {
    return (
      <span className="plot-values">
        <span className="quiet">{label}: no sample at this time</span>
      </span>
    );
  }
  return (
    <span className="plot-values">
      <span className="quiet">{label}</span>
      <span>
        <i className={`key team-0${dashed ? ' dashed' : ''}`} /> front {units(values.front0)}
      </span>
      <span>
        <i className={`key team-1${dashed ? ' dashed' : ''}`} /> front {units(values.front1)}
      </span>
      <span>
        <i className={`key fight${dashed ? ' dashed' : ''}`} /> fight {Number.isNaN(values.fight) ? 'none' : units(values.fight)}
      </span>
      <span>
        minions {values.count0} and {values.count1}
      </span>
    </span>
  );
}

export function PlotPanel({ sim, status, library, compare, pinned, onCompare, onPin }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<number | null>(null);
  const [wholeLane, setWholeLane] = useState(false);
  const [fullLength, setFullLength] = useState(false);
  const [size, setSize] = useState(0);
  const tps = sim.engine.ticksPerSecond;
  const nowSeconds = status.tick / tps;
  const scenario = sim.scenario();

  const compareTrace: Trace | null =
    compare.kind === 'pinned' ? pinned : compare.kind === 'recorded' ? (library.results.get(compare.id)?.history ?? null) : null;
  // The time axis ends just after now, or at the planned end of the session and of the trace it is compared with.
  const planned = status.mode === 'playback' ? status.replayTicks / tps : (scenario?.durationSeconds ?? 0);
  const compared = compareTrace === null ? 0 : (compareTrace.length - 1) * compareTrace.everySeconds;
  const soFar = Math.ceil((nowSeconds + 1) / 30) * 30;
  const endSeconds = Math.max(60, soFar, fullLength ? Math.max(planned, compared) : 0);

  useEffect(() => {
    const canvas = canvasRef.current!;
    const observer = new ResizeObserver(() => setSize(canvas.clientWidth * 10_000 + canvas.clientHeight));
    observer.observe(canvas);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    drawPlot(canvasRef.current!, {
      run: sim.history,
      waves: sim.history.waves,
      compare: compareTrace,
      nowSeconds,
      endSeconds,
      lane: sim.lane,
      wholeLane,
      hoverSeconds: hover,
    });
  });

  const shownSeconds = hover ?? nowSeconds;
  const runValues = valuesAt(sim.history, Math.min(shownSeconds, nowSeconds), sim.lane.fightingDistance);
  const compareValues = compareTrace === null ? null : valuesAt(compareTrace, shownSeconds, sim.lane.fightingDistance);
  const recorded = library.scenarios.filter((s) => library.results.get(s.id)?.history != null);
  const numbers = status.numbers;

  return (
    <section className="panel plot" aria-label="Wave position over time" data-samples={sim.history.length} data-size={size}>
      <div className="plot-main">
        <header className="plot-head">
          <h2>Wave position over time</h2>
          <label className="field">
            <span className="quiet">Compare with</span>
            <select
              value={choiceValue(compare)}
              onChange={(event) => {
                const value = event.target.value;
                onCompare(
                  value.startsWith('recorded:') ? { kind: 'recorded', id: value.slice(9) } : value === 'pinned' ? { kind: 'pinned' } : { kind: 'none' },
                );
              }}
            >
              <option value="none">Nothing</option>
              {pinned !== null && <option value="pinned">{pinned.label}</option>}
              {recorded.map((s) => (
                <option key={s.id} value={`recorded:${s.id}`}>
                  Recorded: {s.title}
                </option>
              ))}
            </select>
          </label>
          <button title="Keep this run's history so far as a reference trace, and overlay it on later runs" onClick={onPin}>
            Pin this run
          </button>
          <button
            aria-pressed={fullLength}
            title="Stretch the time axis to the planned length of the scenario and of the trace it is compared with"
            onClick={() => setFullLength((full) => !full)}
          >
            Full length
          </button>
          <button aria-pressed={wholeLane} title="Show the lane from spawn to spawn, or only between the outer towers" onClick={() => setWholeLane((whole) => !whole)}>
            Whole lane
          </button>
        </header>
        <div className="plot-readout">
          <span className="plot-time">{hover === null ? 'Now' : 'At'} {clock(Math.round(shownSeconds * tps), tps)}</span>
          <Values label="This run" values={runValues} dashed={false} />
          {compareTrace !== null && <Values label={compareTrace.label} values={compareValues} dashed />}
        </div>
        <canvas
          ref={canvasRef}
          className="plot-canvas"
          title="Lane position (x, units) against game time. Bands: how far each tower reaches along the centre line. Ticks at the top: wave spawns. Click a time to go there by running the session again from its start."
          onPointerMove={(event) => setHover(secondsAt(event.nativeEvent.offsetX, event.currentTarget.clientWidth, endSeconds))}
          onPointerLeave={() => setHover(null)}
          onClick={(event) => {
            const seconds = secondsAt(event.nativeEvent.offsetX, event.currentTarget.clientWidth, endSeconds);
            if (seconds !== null) {
              sim.seek(seconds * tps);
            }
          }}
        />
      </div>

      <div className="numbers">
        <table>
          <thead>
            <tr>
              <th />
              {MINION_KINDS.map((kind) => (
                <th key={kind} scope="col">
                  {KIND_NAMES[kind]}
                </th>
              ))}
              <th scope="col">total HP</th>
              <th scope="col">front x</th>
            </tr>
          </thead>
          <tbody>
            {TEAMS.map((team) => (
              <tr key={team}>
                <th scope="row">
                  <i className={`swatch team-${team}`} /> Team {team}
                </th>
                {MINION_KINDS.map((kind) => (
                  <td key={kind}>{numbers.kinds[team][kind]}</td>
                ))}
                <td>{hitPoints(Math.round(numbers.hp[team] / 100) * 100)}</td>
                <td>{units(numbers.front[team])}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <dl>
          <dt>Fight position</dt>
          <dd>{Number.isNaN(numbers.fight) ? 'no fight' : `x ${units(numbers.fight)}`}</dd>
          <dt>Next wave spawns in</dt>
          <dd>{(numbers.nextWaveTicks / tps).toFixed(1)} s</dd>
        </dl>
      </div>
    </section>
  );
}
