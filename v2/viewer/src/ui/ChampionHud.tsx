import { TEAMS, type Champion, type Team } from '../engine';
import { count, hitPoints, ownedItems, seconds, units } from '../format';
import type { Simulation, Status } from '../sim';

/** Whole gold from the engine's hundredths. A part of a gold piece is not shown. */
function gold(hundredths: number): string {
  return count(Math.floor(hundredths / 100));
}

function orderText(c: Champion): string {
  if (!c.alive) {
    return 'Dead';
  }
  if (c.order === 'move') {
    return `Move to x ${units(c.destinationX)}, y ${units(c.destinationY)}`;
  }
  if (c.order === 'attack') {
    const target = c.target;
    return target.kind === 'minion'
      ? `Attack minion ${target.serial}`
      : target.kind === 'tower'
        ? `Attack the ${target.slot === 0 ? 'outer' : 'inner'} tower`
        : 'Attack the champion';
  }
  return c.order === 'recall' ? 'Recall' : 'None';
}

function Bar({ share, tone }: { share: number; tone: string }) {
  return (
    <span className={`hud-bar ${tone}`}>
      <i style={{ width: `${Math.max(0, Math.min(1, share)) * 100}%` }} />
    </span>
  );
}

function Card({ sim, status, team, full }: { sim: Simulation; status: Status; team: Team; full: boolean }) {
  const c = status.champions[team];
  const engine = sim.engine;
  const now = status.tick * engine.subticksPerTick;
  const until = (time: number) => seconds(Math.max(0, (time - now) / (engine.ticksPerSecond * engine.subticksPerTick)));
  const attack = !c.alive ? 'none' : c.windingUp ? `winding up, ${until(c.windupEndsAt)}` : c.attackReadyAt > now ? `in ${until(c.attackReadyAt)}` : 'ready';
  const orb = c.orbRank === 0 ? 'not learned' : c.orbReadyAt > now ? `in ${until(c.orbReadyAt)}` : c.mana < c.orbMana ? 'no mana' : 'ready';
  const countdown = !c.alive ? `Respawns in ${until(c.respawnAt)}` : c.order === 'recall' ? `At the fountain in ${until(c.recallEndsAt)}` : null;

  return (
    <div className={`hud-card hud-team-${team}${full ? ' hud-full' : ''}`} data-team={team}>
      <div className="hud-head">
        <i className={`swatch team-${team}`} />
        <strong>Team {team}</strong>
        <span className="quiet">{status.control === team ? 'you' : (status.bots[team]?.replace('_', ' ') ?? 'no controller')}</span>
        <span className="hud-level">Level {c.level}</span>
      </div>
      <div className="hud-line">
        <span className="quiet">HP</span>
        <Bar share={c.hp / c.maxHp} tone={`team-${team}`} />
        <span className="hud-hp">
          {hitPoints(c.hp)} of {hitPoints(c.maxHp)}
        </span>
      </div>
      <div className="hud-line">
        <span className="quiet">Mana</span>
        <Bar share={c.maxMana > 0 ? c.mana / c.maxMana : 0} tone="plain" />
        <span className="hud-mana">
          {hitPoints(c.mana)} of {hitPoints(c.maxMana)}
        </span>
      </div>
      {full && (
        <div className="hud-line">
          <span className="quiet">XP</span>
          <Bar share={c.xpForNext > 0 ? c.xp / c.xpForNext : 1} tone="plain" />
          <span title="Experience so far, and the experience at which the next level comes">
            {hitPoints(c.xp)} of {hitPoints(c.xpForNext)}
          </span>
        </div>
      )}
      <dl className="hud-values">
        <div>
          <dt>Gold</dt>
          <dd className="hud-gold" title="Gold earned from minions and kills">
            {gold(c.gold)}
          </dd>
        </div>
        <div>
          <dt>To spend</dt>
          <dd className="hud-spendable">{gold(c.spendableGold)}</dd>
        </div>
        <div>
          <dt>Creep score</dt>
          <dd className="hud-cs">{count(c.creepScore)}</dd>
        </div>
        {full && (
          <div>
            <dt>Next attack</dt>
            <dd>{attack}</dd>
          </div>
        )}
        {full && (
          <div>
            <dt>Orb (Q)</dt>
            <dd className="hud-orb">{orb}</dd>
          </div>
        )}
        <div>
          <dt>Order</dt>
          <dd className="hud-order">{orderText(c)}</dd>
        </div>
      </dl>
      <p className="quiet hud-items">{ownedItems(sim.items, c)}</p>
      {countdown !== null && <p className="hud-countdown">{countdown}</p>}
    </div>
  );
}

/** The champions' own numbers at the current tick: in full for the controlled one, in short for the other. */
export function ChampionHud({ sim, status }: { sim: Simulation; status: Status }) {
  const late = status.tick - status.shownTick;
  return (
    <div className="panel hud" aria-label="Champions">
      {TEAMS.map((team) => (
        <Card key={team} sim={sim} status={status} team={team} full={status.control === team} />
      ))}
      {status.agentTiming && (
        <p className="quiet hud-timing">
          Agent timing: the lane is drawn {late} {late === 1 ? 'tick' : 'ticks'} late. These numbers are current.
          {status.waitingOrder !== null && ` Waiting for a decision tick: ${status.waitingOrder}.`}
        </p>
      )}
    </div>
  );
}
