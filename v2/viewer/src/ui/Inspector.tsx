import type { ReactNode } from 'react';
import { KIND_NAMES } from '../engine';
import { clock, count, hitPoints, seconds, units } from '../format';
import type { EntityId, Inspection, Simulation, Status } from '../sim';

function capital(text: string): string {
  return text[0].toUpperCase() + text.slice(1);
}

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <tr>
      <th scope="row">{label}</th>
      <td>{children}</td>
    </tr>
  );
}

function UnitLink({ sim, id }: { sim: Simulation; id: EntityId }) {
  return (
    <button className="unit-link" title="Pin this unit" onClick={() => sim.select(id)}>
      <i className={`swatch team-${id.team}`} />
      {sim.describe(id)}
    </button>
  );
}

/** When the pinned unit went, in the words its kind needs. */
function goneText(sim: Simulation, inspection: Inspection): string | null {
  const { lastSeenTick, goneByTick, id } = inspection;
  if (goneByTick === null) {
    return null;
  }
  const tps = sim.engine.ticksPerSecond;
  const at = (tick: number) => `tick ${count(tick)} (${clock(tick, tps)})`;
  const what = id.type === 'minion' ? 'Died or was removed' : id.type === 'tower' ? 'Fell' : 'Landed or lost its target';
  if (lastSeenTick === null) {
    return id.type === 'tower' ? `Fallen at ${at(goneByTick)}.` : `Not on the lane at ${at(goneByTick)}.`;
  }
  if (goneByTick - lastSeenTick === 1) {
    return `${what} at ${at(goneByTick)}.`;
  }
  return `${what} between ${at(lastSeenTick)} and ${at(goneByTick)}.`;
}

interface Props {
  sim: Simulation;
  status: Status;
  inspection: Inspection;
  /** The damage tool's setting, used by the Damage button here. */
  damage: { how: 'by' | 'to'; hp: number };
}

export function Inspector({ sim, status, inspection, damage }: Props) {
  const { id, minion, tower, projectile, present } = inspection;
  const engine = sim.engine;
  const now = status.tick * engine.subticksPerTick;
  const subticksPerSecond = engine.ticksPerSecond * engine.subticksPerTick;
  const until = (time: number) => (time - now) / subticksPerSecond;
  const gone = goneText(sim, inspection);
  const blocked = sim.handBlocked();

  const action = (windingUp: boolean, windupEndsAt: number) =>
    windingUp ? `Winding up, ${seconds(Math.max(0, until(windupEndsAt)))} left` : 'Free';
  const nextAttack = (readyAt: number) => (readyAt <= now ? 'May begin now' : `In ${seconds(until(readyAt))}`);
  const target = inspection.target === null ? 'None' : <UnitLink sim={sim} id={inspection.target} />;

  let reach: ReactNode = null;
  if (inspection.targetGap !== null && inspection.attackRange !== null) {
    const inside = inspection.targetGap <= inspection.attackRange;
    reach = (
      <>
        {units(Math.max(0, inspection.targetGap))} units, range {units(inspection.attackRange)}
        <span className="quiet"> ({inside ? 'in range' : minion !== null ? 'walking to it' : 'out of range'})</span>
      </>
    );
  }

  let title = sim.describe(id);
  if (minion !== null) {
    title = `team ${id.team} ${KIND_NAMES[minion.kind]} ${minion.serial}`;
  }

  return (
    <aside className="panel side-card inspector" aria-label="Pinned unit">
      <header>
        <h2>
          <i className={`swatch team-${id.team}`} />
          {capital(title)}
        </h2>
        <button className="icon" title="Unpin" aria-label="Unpin" onClick={() => sim.select(null)}>
          ×
        </button>
      </header>
      {gone !== null && <p className="gone">{gone}</p>}
      {gone !== null && (minion !== null || projectile !== null) && inspection.lastSeenTick !== null && (
        <p className="quiet">Below: as last seen.</p>
      )}

      {minion !== null && (
        <table>
          <tbody>
            <Row label="HP">
              {hitPoints(minion.hp)} of {hitPoints(minion.maxHp)}
              {minion.doomed && <span className="quiet"> (dying: held at 1 HP for a last hit)</span>}
            </Row>
            <Row label="Attack damage">{hitPoints(minion.attackDamage)}</Row>
            <Row label="Upgrades">{minion.upgrades}</Row>
            <Row label="Action">{action(minion.windingUp, minion.windupEndsAt)}</Row>
            <Row label="Next attack">{nextAttack(minion.attackReadyAt)}</Row>
            <Row label="May change target">{minion.retargetAt <= now ? 'Now' : `In ${seconds(until(minion.retargetAt))}`}</Row>
            <Row label="Target">
              {target}
              {inspection.target !== null && (
                <span className="quiet"> {minion.engaged ? '(has attacked it)' : '(has not attacked it yet)'}</span>
              )}
            </Row>
            {reach !== null && <Row label="Edge to edge">{reach}</Row>}
            <Row label="Position">
              x {units(minion.x)}, y {units(minion.y)}
            </Row>
          </tbody>
        </table>
      )}

      {tower !== null && (
        <table>
          <tbody>
            <Row label="State">{tower.alive ? (tower.exposed ? 'Standing, can be attacked' : 'Standing, cannot be attacked') : 'Fallen'}</Row>
            {tower.slot === 0 ? (
              <Row label="HP">
                {hitPoints(tower.hp)} of {hitPoints(tower.maxHp)}
              </Row>
            ) : (
              <Row label="HP">Takes no damage</Row>
            )}
            {tower.alive && (
              <>
                <Row label="Action">{action(tower.windingUp, tower.windupEndsAt)}</Row>
                <Row label="Next attack">{nextAttack(tower.attackReadyAt)}</Row>
                <Row label="Target">{target}</Row>
                {reach !== null && <Row label="Centre to edge">{reach}</Row>}
              </>
            )}
            <Row label="Position">
              x {units(tower.x)}, y {units(tower.y)}
            </Row>
          </tbody>
        </table>
      )}

      {projectile !== null && (
        <table>
          <tbody>
            <Row label="Fired by">
              Team {projectile.team}, a {projectile.source === 'tower' ? 'tower' : `${projectile.source} minion`}
            </Row>
            <Row label="Target">{target}</Row>
            <Row label="Position">
              x {units(projectile.x)}, y {units(projectile.y)}
            </Row>
          </tbody>
        </table>
      )}

      {id.type !== 'projectile' && present && (
        <div className="targeted-by">
          <h3>Targeted by {inspection.targetedBy.length === 0 ? 'nothing' : inspection.targetedBy.length}</h3>
          <div className="unit-links">
            {inspection.targetedBy.map((other, index) => (
              <UnitLink key={index} sim={sim} id={other} />
            ))}
          </div>
        </div>
      )}

      {id.type === 'minion' && minion !== null && present && (
        <div className="unit-actions">
          <button disabled={blocked !== null} title={blocked ?? 'Take this minion off the lane on the next tick'} onClick={() => sim.remove(id.team, id.serial)}>
            Remove
          </button>
          <button
            disabled={blocked !== null}
            title={blocked ?? 'Uses the amount set on the damage tool in the bar below'}
            onClick={() =>
              damage.how === 'by' ? sim.damage(id.team, id.serial, damage.hp * 100) : sim.damageTo(id.team, id.serial, damage.hp * 100)
            }
          >
            {damage.how === 'by' ? `Damage by ${damage.hp} HP` : `Damage to ${damage.hp} HP`}
          </button>
        </div>
      )}
    </aside>
  );
}
