import { clock } from '../format';
import { ELEMENTS, ROLE_LETTERS, unitKey, type Champion, type Side, type Team } from './engine';
import type { OpenReplay, Playback, Status } from './playback';
import { championName, thousands, whole } from './words';

const ITEM_LETTERS = (name: string) =>
  name
    .split(' ')
    .map((word) => word[0].toUpperCase())
    .join('');

function Row({ c, replay, playback, status }: { c: Champion; replay: OpenReplay; playback: Playback; status: Status }) {
  const { ticksPerSecond, subticksPerTick } = playback.engine;
  const selected = status.selection !== null && unitKey(status.selection) === unitKey(c.unit);
  const wait = c.alive ? 0 : c.respawnAt / subticksPerTick - status.tick;
  if (!c.present) {
    return null;
  }
  return (
    <tr className={`${c.alive ? '' : 'dead'}${selected ? ' selected' : ''}`} onClick={() => playback.select(selected ? null : c.unit)}>
      <th scope="row" title={championName(c.team, c.slot)}>
        <button className={`role team-${c.team}`} aria-pressed={selected} aria-label={championName(c.team, c.slot)}>
          {ROLE_LETTERS[c.role]}
        </button>
      </th>
      <td className="level">{c.level}</td>
      <td className="life">
        {c.alive ? (
          <>
            <i className={`bar team-${c.team}`} style={{ width: `${(100 * c.hp) / c.maxHp}%` }} />
            <i className="bar mana" style={{ width: c.maxMana > 0 ? `${(100 * c.mana) / c.maxMana}%` : 0 }} />
          </>
        ) : (
          <span className="quiet">back in {clock(Math.ceil(wait / ticksPerSecond), 1)}</span>
        )}
      </td>
      <td>
        {c.kills}/{c.deaths}/{c.assists}
      </td>
      <td title={`${c.creepScore} minions and ${c.monsters} monsters`}>{c.creepScore + c.monsters}</td>
      <td title={`${whole(c.totalGold)} in all, ${whole(c.spendableGold)} to spend`}>{thousands(c.totalGold)}</td>
      <td className="items">
        {replay.items
          .filter((item) => c.items[item.index] > 0)
          .map((item) => (
            <span key={item.key} title={`${c.items[item.index]} ${item.name}: ${item.gives}`}>
              {ITEM_LETTERS(item.name)}
              {c.items[item.index] > 1 && <sub>{c.items[item.index]}</sub>}
            </span>
          ))}
      </td>
    </tr>
  );
}

const ELEMENT_LETTERS: Record<string, string> = { infernal: 'I', mountain: 'M', ocean: 'O', cloud: 'C', hextech: 'H' };

function Objectives({ side }: { side: Side }) {
  const dragons = side.dragons.reduce((sum, d) => sum + d.count, 0);
  const parts: Array<[string, string | number, string]> = [
    ['Towers', side.towersTaken, 'Enemy towers destroyed'],
    [
      'Dragons',
      dragons === 0 ? 0 : `${dragons} (${side.dragons.map((d) => ELEMENT_LETTERS[d.element].repeat(d.count)).join('')})`,
      side.dragons.map((d) => `${d.count} ${d.element}`).join(', ') || `Elements: ${ELEMENTS.slice(1).join(', ')}`,
    ],
    ['Grubs', side.grubs, 'Voidgrubs killed'],
    ['Heralds', side.heralds, 'Rift Heralds killed'],
    ['Barons', side.barons, 'Barons killed'],
    ['Elders', side.elders, 'Elder dragons killed'],
  ];
  return (
    <p className="objectives">
      {parts.map(([name, value, title]) => (
        <span key={name} title={title} className={value === 0 ? 'quiet' : ''}>
          {name} <b>{value}</b>
        </span>
      ))}
      {side.soul !== null && <span title="The dragon soul">Soul <b>{side.soul}</b></span>}
    </p>
  );
}

export function Scoreboard({ playback, status, replay }: { playback: Playback; status: Status; replay: OpenReplay }) {
  const frame = status.frame!;
  return (
    <section className="panel side-card scoreboard" aria-label="Scoreboard">
      {([0, 1] as Team[]).map((team) => {
        const side = frame.game.sides[team];
        return (
          <div key={team}>
            <h2>
              <i className={`swatch team-${team}`} /> Team {team}
              <span className="quiet">
                {side.kills} kills, {thousands(side.totalGold)} gold
              </span>
            </h2>
            <table>
              <thead>
                <tr>
                  <th />
                  <th title="Level">Lv</th>
                  <th>HP and mana</th>
                  <th title="Kills, deaths, assists">K/D/A</th>
                  <th title="Minions and monsters killed">CS</th>
                  <th title="Everything given and earned">Gold</th>
                  <th>Items</th>
                </tr>
              </thead>
              <tbody>
                {frame.champions
                  .filter((c) => c.team === team)
                  .map((c) => (
                    <Row key={c.slot} c={c} replay={replay} playback={playback} status={status} />
                  ))}
              </tbody>
            </table>
            <Objectives side={side} />
          </div>
        );
      })}
    </section>
  );
}
