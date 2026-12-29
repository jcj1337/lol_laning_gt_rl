import { BOT_KINDS, TEAMS, type BotKind, type Team } from '../engine';
import { hitPoints } from '../format';
import { DECISION_INTERVAL_TICKS, OBSERVATION_DELAY_TICKS, type Simulation, type Status } from '../sim';

const BOT_LABELS: Record<BotKind, string> = {
  still: 'Still',
  passive: 'Passive',
  last_hitter: 'Last hitter',
  pusher: 'Pusher',
  harasser: 'Harasser',
};

const BOT_NOTES: Record<BotKind, string> = {
  still: 'Never issues a command.',
  passive: 'Walks to its own outer tower and stays there.',
  last_hitter: 'Attacks a minion only when one attack kills it, and stands behind its own wave.',
  pusher: 'Attacks the nearest enemy minion without pause, then the tower.',
  harasser: 'Last hits, and casts the Orb where the enemy champion stands whenever it is ready and in range.',
};

/** What the controlled champion can buy, at the price it would pay now. */
function Shop({ sim, status, team, blocked }: { sim: Simulation; status: Status; team: Team; blocked: boolean }) {
  const champion = status.champions[team];
  const open = sim.atShop(champion);
  return (
    <details className="shop" open={open}>
      <summary>
        Shop, {hitPoints(Math.floor(champion.spendableGold / 100) * 100)} gold to spend
      </summary>
      {!open && <p className="quiet">You can buy in your own fountain or while dead.</p>}
      <div className="shop-items">
        {sim.items.map((item) => {
          const price = sim.engine.price(team, item.index);
          return (
            <button
              key={item.key}
              className={`buy buy-${item.key}`}
              disabled={blocked || !open || price === null || price > champion.spendableGold}
              title={price === null ? `${item.gives}. You have no room for it.` : item.gives}
              onClick={() => sim.order({ op: 'buy', item: item.index })}
            >
              <span>{item.name}</span>
              <span className="quiet">{price === null ? 'full' : hitPoints(price)}</span>
            </button>
          );
        })}
      </div>
    </details>
  );
}

interface Props {
  sim: Simulation;
  status: Status;
  follow: boolean;
  onFollow(follow: boolean): void;
}

export function PlayPanel({ sim, status, follow, onFollow }: Props) {
  const blocked = sim.handBlocked();
  const control = status.control;
  const choices: ReadonlyArray<[Team | null, string]> = [
    [null, 'Nobody'],
    [0, 'Team 0'],
    [1, 'Team 1'],
  ];
  const phases = Array.from({ length: DECISION_INTERVAL_TICKS }, (_, phase) => phase);

  return (
    <section className="panel side-card play" aria-label="Play">
      <h2>Play</h2>

      <div className="play-row">
        <span className="quiet">You control</span>
        <div className="segments control" role="group" aria-label="The champion you control">
          {choices.map(([team, label]) => (
            <button
              key={label}
              aria-pressed={control === team}
              disabled={blocked !== null}
              title={blocked ?? (team === null ? 'Give no orders' : `Give orders to team ${team}'s champion`)}
              onClick={() => sim.takeControl(team)}
            >
              {team !== null && <i className={`swatch team-${team}`} />}
              {label}
            </button>
          ))}
        </div>
      </div>

      {TEAMS.map((team) => {
        const bot = status.bots[team];
        return (
          <label key={team} className="play-row" title={bot === null ? 'No scripted controller' : BOT_NOTES[bot]}>
            <span className="quiet">
              <i className={`swatch team-${team}`} /> Team {team} controller
            </span>
            <select
              className={`bot bot-${team}`}
              value={bot ?? ''}
              disabled={blocked !== null}
              onChange={(event) => sim.setBot(team, event.target.value === '' ? null : (event.target.value as BotKind))}
            >
              <option value="">None</option>
              {BOT_KINDS.map((kind) => (
                <option key={kind} value={kind}>
                  {BOT_LABELS[kind]}
                </option>
              ))}
            </select>
            {control === team && bot !== null && <span className="quiet play-note">Off while you control this champion.</span>}
          </label>
        );
      })}

      {control !== null && <Shop sim={sim} status={status} team={control} blocked={blocked !== null} />}

      <label className="play-check" title="Keep your champion in the middle of the view. Dragging the lane ends it.">
        <input type="checkbox" checked={follow} disabled={control === null} onChange={(event) => onFollow(event.target.checked)} />
        Follow my champion
      </label>

      <label
        className="play-check"
        title={`The lane is drawn as it was ${OBSERVATION_DELAY_TICKS} ticks ago, and your orders are sent on every ${DECISION_INTERVAL_TICKS}th tick only`}
      >
        <input className="agent-timing" type="checkbox" checked={status.agentTiming} onChange={(event) => sim.setAgentTiming(event.target.checked)} />
        Agent timing
      </label>
      {status.agentTiming && (
        <label className="play-row">
          <span className="quiet">Orders go out when tick mod {DECISION_INTERVAL_TICKS} is</span>
          <select value={status.decisionPhase} onChange={(event) => sim.setDecisionPhase(Number(event.target.value))}>
            {phases.map((phase) => (
              <option key={phase} value={phase}>
                {phase}
              </option>
            ))}
          </select>
        </label>
      )}
      <p className="quiet">
        Agent timing is an approximation made in this viewer. With it on, the lane is drawn {OBSERVATION_DELAY_TICKS} ticks late and an order waits for the next decision tick. The panels keep
        showing the current tick.
      </p>

      <p className="quiet">
        Right click the ground to move there. Right click an enemy minion, an enemy tower that can be attacked or the enemy
        champion to attack it. Q casts the Orb at the cursor, S stops and B recalls. Each of these is one order. A champion never picks a target on its own.
      </p>
    </section>
  );
}
