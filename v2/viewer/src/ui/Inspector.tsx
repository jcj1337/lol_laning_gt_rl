import { useState, type ReactNode } from 'react';
import { KIND_NAMES } from '../engine';
import { clock, count, hitPoints, ownedItems, seconds, units } from '../format';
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
  const { id, minion, tower, projectile, champion, present } = inspection;
  const [level, setLevel] = useState(6);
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
              Team {projectile.team}, {projectile.source === 'tower' ? 'a tower' : projectile.source === 'champion' ? 'the champion' : `a ${projectile.source} minion`}
            </Row>
            <Row label="Target">{target}</Row>
            <Row label="Position">
              x {units(projectile.x)}, y {units(projectile.y)}
            </Row>
          </tbody>
        </table>
      )}

      {champion !== null && (
        <table>
          <tbody>
            <Row label="State">{champion.alive ? 'Alive' : `Dead, respawns in ${seconds(Math.max(0, until(champion.respawnAt)))}`}</Row>
            <Row label="Level">{champion.level}</Row>
            <Row label="HP">
              {hitPoints(champion.hp)} of {hitPoints(champion.maxHp)}
            </Row>
            <Row label="Attack damage">{hitPoints(champion.attackDamage)}</Row>
            <Row label="Armor">{(champion.armor / 1000).toLocaleString('en-US', { maximumFractionDigits: 3 })}</Row>
            <Row label="Gold earned">{(champion.gold / 100).toLocaleString('en-US', { maximumFractionDigits: 2 })}</Row>
            <Row label="Gold to spend">{(champion.spendableGold / 100).toLocaleString('en-US', { maximumFractionDigits: 0 })}</Row>
            <Row label="Items">{ownedItems(sim.items, champion)}</Row>
            <Row label="Ability power, speed">
              {hitPoints(champion.abilityPower)}, {units(champion.moveSpeed)}
            </Row>
            <Row label="XP">
              {hitPoints(champion.xp)}, next level at {hitPoints(champion.xpForNext)}
            </Row>
            <Row label="Creep score">{count(champion.creepScore)}</Row>
            <Row label="Order">{capital(champion.order)}</Row>
            {champion.order === 'move' && (
              <Row label="Destination">
                x {units(champion.destinationX)}, y {units(champion.destinationY)}
              </Row>
            )}
            <Row label="Action">
              {champion.windingUp
                ? `Winding up for ${seconds(Math.max(0, -until(champion.windupBeganAt)))}, ${seconds(Math.max(0, until(champion.windupEndsAt)))} left`
                : 'Free'}
            </Row>
            <Row label="Next attack">{nextAttack(champion.attackReadyAt)}</Row>
            <Row label="Mana">
              {hitPoints(champion.mana)} of {hitPoints(champion.maxMana)}
            </Row>
            <Row label="Orb">
              {champion.orbRank === 0
                ? 'Not learned'
                : `Rank ${champion.orbRank}, ${hitPoints(champion.orbDamage)} damage, ${hitPoints(champion.orbMana)} mana, ${
                    champion.orbReadyAt > now ? `ready in ${seconds(until(champion.orbReadyAt))}` : 'ready'
                  }`}
            </Row>
            <Row label="Attack period">{seconds(champion.attackPeriod / subticksPerSecond)}</Row>
            <Row label="Target">{target}</Row>
            {reach !== null && <Row label="Edge to edge">{reach}</Row>}
            <Row label="Recall">{champion.recallEndsAt === 0 ? 'Not recalling' : `At the fountain in ${seconds(Math.max(0, until(champion.recallEndsAt)))}`}</Row>
            <Row label="Minions help against it">
              {champion.helpUntil > now ? `For ${seconds(until(champion.helpUntil))} more` : 'No'}
            </Row>
            <Row label="Position">
              x {units(champion.x)}, y {units(champion.y)}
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

      {id.type === 'champion' && (
        <div className="unit-actions">
          <label className="field">
            <span className="quiet">Level</span>
            <input
              className="champion-level"
              type="number"
              min={1}
              step={1}
              value={level}
              aria-label="Level to set"
              onChange={(event) => setLevel(Math.max(1, Math.floor(Number(event.target.value)) || 1))}
            />
          </label>
          <button
            disabled={blocked !== null}
            title={blocked ?? 'Give this champion the level, with full HP, on the next tick'}
            onClick={() => sim.setChampionLevel(id.team, level)}
          >
            Set level
          </button>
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
