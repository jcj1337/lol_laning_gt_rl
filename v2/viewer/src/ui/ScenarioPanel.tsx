import { useMemo } from 'react';
import { clock } from '../format';
import type { Library, Scenario } from '../scenario';
import type { Simulation, Status } from '../sim';

export type { Library };

function verdictTone(verdict: string): string {
  const text = verdict.trim().toLowerCase();
  return text === 'matches' ? 'good' : text === 'differs' ? 'bad' : 'plain';
}

function RunBlock({ sim, status }: { sim: Simulation; status: Status }) {
  const live = status.mode === 'live';
  return (
    <div className="run-block">
      {live && (
        <div className="run-buttons">
          <button title="Start this session again without what was done by hand: the hand tools, the orders, the choice of controllers" onClick={() => sim.restart()}>
            Reset
          </button>
          <button
            disabled={status.handCommands === 0}
            title={
              status.handCommands === 0
                ? 'Nothing has been done by hand in this run'
                : 'Start again from the beginning and repeat what was done by hand, orders included, at the same ticks'
            }
            onClick={() => sim.replayFromStart()}
          >
            Replay with my changes
          </button>
        </div>
      )}
      {live && (
        <p className="quiet run-counts">
          {status.scriptCommands} scripted {status.scriptCommands === 1 ? 'command' : 'commands'}, {status.handCommands} by hand.
        </p>
      )}
      {status.refused.length > 0 && (
        <div className="refusals" role="alert">
          <strong>The engine refused {status.refused.length === 1 ? 'a command' : `${status.refused.length} commands`}</strong>
          <ul>
            {status.refused.map((r, index) => (
              <li key={index}>
                Tick {r.tick}, {r.origin === 'script' ? 'script' : 'by hand'}: {r.what}. {r.message}.
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

export function ScenarioPanel({ sim, status, library }: { sim: Simulation; status: Status; library: Library }) {
  const groups = useMemo(() => {
    const byGroup = new Map<string, Scenario[]>();
    for (const scenario of library.scenarios) {
      byGroup.set(scenario.group, [...(byGroup.get(scenario.group) ?? []), scenario]);
    }
    return [...byGroup];
  }, [library]);
  const selected = sim.scenario();
  const result = selected === null ? undefined : library.results.get(selected.id);
  const tps = sim.engine.ticksPerSecond;

  return (
    <aside className="panel side scenarios" aria-label="Scenarios">
      <div className="scenario-list">
        <button
          className="scenario-item"
          aria-pressed={status.session.kind === 'free'}
          title="The standard game from 0:00, with nothing scripted"
          onClick={() => sim.newGame()}
        >
          <span>Free play</span>
          <span className="quiet">standard game from 0:00</span>
        </button>
        {groups.map(([group, scenarios]) => (
          <section key={group}>
            <h3>{group}</h3>
            {scenarios.map((scenario) => (
              <button
                key={scenario.id}
                className="scenario-item"
                data-scenario={scenario.id}
                aria-pressed={selected?.id === scenario.id}
                onClick={() => sim.startScenario(scenario)}
              >
                <span>{scenario.title}</span>
              </button>
            ))}
          </section>
        ))}
      </div>

      <div className="scenario-info">
        {selected === null ? (
          <>
            <h2>{status.session.kind === 'replay' ? 'Playback of a replay file' : 'Free play'}</h2>
            {status.session.kind === 'free' && (
              <>
                <p>
                  Both teams spawn waves on the standard schedule, and both champions start at their fountains. Use the tools in the
                  bar below to change the lane or to play a champion.
                </p>
                <button
                  className="quick-start"
                  disabled={sim.handBlocked() !== null}
                  title="Skips the walk from the fountain, which takes about 30 seconds"
                  onClick={() => sim.placeChampionsAtOuterTowers()}
                >
                  Put both champions at their outer towers
                </button>
              </>
            )}
          </>
        ) : (
          <>
            <h2>{selected.title}</h2>
            <p className="quiet">
              Plays from {clock(selected.startSeconds * tps, tps)}. Planned length {clock(selected.durationSeconds * tps, tps)}.
            </p>
            {(selected.playAs !== null || selected.bots.some((bot) => bot !== null)) && (
              <p className="quiet">
                {selected.playAs !== null && `You control team ${selected.playAs}'s champion. `}
                {selected.bots.map((bot, team) => (bot === null ? '' : `Team ${team}'s controller: ${bot.replace('_', ' ')}. `))}
              </p>
            )}
          </>
        )}
        <RunBlock sim={sim} status={status} />
        {selected !== null && (
          <dl>
            <dt>Setup</dt>
            <dd>{selected.setup}</dd>
            <dt>What to watch</dt>
            <dd>{selected.watch}</dd>
            <dt>Prediction</dt>
            <dd>{selected.prediction}</dd>
            <dt>Measured</dt>
            <dd>{result === undefined ? 'No recorded result for this scenario.' : result.measured}</dd>
            {result !== undefined && (
              <>
                <dt>Verdict</dt>
                <dd>
                  <span className={`verdict verdict-${verdictTone(result.verdict)}`}>{result.verdict}</span>
                </dd>
              </>
            )}
            {selected.ruleset.length > 0 && (
              <>
                <dt>Ruleset values changed</dt>
                <dd>
                  <table>
                    <tbody>
                      {selected.ruleset.map(([key, value]) => (
                        <tr key={key}>
                          <th scope="row">{key}</th>
                          <td>{value.toLocaleString('en-US')}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </dd>
              </>
            )}
          </dl>
        )}
      </div>
    </aside>
  );
}
