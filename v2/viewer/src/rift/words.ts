// What units and events are called on the page.
import { count } from '../format';
import {
  LANE_NAMES,
  MONSTER_KINDS,
  ROLES,
  type Champion,
  type Frame,
  type Monster,
  type RiftEvent,
  type Structure,
  type Unit,
  type UnitId,
} from './engine';
import { findUnit } from './playback';

function capital(text: string): string {
  return text[0].toUpperCase() + text.slice(1);
}

export function championName(team: number, slot: number): string {
  return `Team ${team} ${ROLES[slot]}`;
}

/** A structure by its slot (engine/rift/rift_types.hpp), without its team. */
export function structureName(slot: number): string {
  if (slot < 9) {
    return `${LANE_NAMES[Math.floor(slot / 3)]} ${['outer tower', 'inner tower', 'inhibitor tower'][slot % 3]}`;
  }
  if (slot < 11) {
    return `Nexus tower, ${slot === 9 ? 'top' : 'bottom'} side`;
  }
  return slot < 14 ? `${LANE_NAMES[slot - 11]} inhibitor` : 'Nexus';
}

export function monsterName(m: Pick<Monster, 'kind' | 'element'>): string {
  switch (m.kind) {
    case 'dragon':
      return m.element === null ? 'Dragon' : `${capital(m.element)} dragon`;
    case 'elder':
      return 'Elder dragon';
    case 'grub':
      return 'Voidgrub';
    case 'herald':
      return 'Rift Herald';
    case 'baron':
      return 'Baron';
    case 'blue':
    case 'red':
      return `${capital(m.kind)} buff monster`;
    default:
      return capital(m.kind);
  }
}

export function unitName(frame: Frame, id: UnitId): string {
  const unit = findUnit(frame, id);
  if (id.kind === 'champion') {
    return championName(id.team, id.id);
  }
  if (id.kind === 'structure') {
    return `Team ${id.team} ${structureName(id.id)}`;
  }
  if (id.kind === 'monster') {
    return unit === null ? 'a monster that is gone' : monsterName(unit as Unit as Monster);
  }
  return unit === null ? 'a minion that is gone' : `Team ${id.team} ${(unit as Unit & { kind: string }).kind} minion`;
}

export function eventText(event: RiftEvent): string {
  const who = event.team === null ? 'Both teams' : `Team ${event.team}`;
  switch (event.kind) {
    case 'kill': {
      const victim = championName(1 - event.team!, event.subject);
      return event.actor === null ? `${victim} dies` : `${championName(event.team!, event.actor)} kills ${victim}`;
    }
    case 'structure':
      return `${who} destroys the ${structureName(event.subject)}`;
    case 'monster':
      return `${who} takes ${monsterName({ kind: MONSTER_KINDS[event.subject], element: event.element })}`;
    case 'inhibitor back':
      return `${who}'s ${structureName(event.subject)} is back`;
    case 'over':
      return event.team === null ? 'Both Nexus fall' : `${who} wins`;
  }
}

/** Gold and damage from hundredths, in whole numbers. */
export function whole(hundredths: number): string {
  return count(Math.floor(hundredths / 100));
}

/** Gold as 12.3k. */
export function thousands(hundredths: number): string {
  return `${(hundredths / 100_000).toFixed(1)}k`;
}

export function isStructure(u: Unit): u is Structure {
  return u.unit.kind === 'structure';
}
export function isMonster(u: Unit): u is Monster {
  return u.unit.kind === 'monster';
}
export function isChampion(u: Unit): u is Champion {
  return u.unit.kind === 'champion';
}
