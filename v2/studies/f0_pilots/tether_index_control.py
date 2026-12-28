"""The tether index on a control that cannot tether (docs/v2/f0_pilots.md sections 3.3 and 6).

    "$LANESIM_PY" v2/studies/f0_pilots/tether_index_control.py

Two scripted controllers farm the same lane for five minutes from 16 varied starts. The
last-hitter never reads the enemy champion, so whatever the index reads for it comes from
the wave that both champions walk up to. The shifted null pairs one champion's path with
the other's from 3 to 10 seconds earlier or later in the same game.
"""

import numpy as np

import lanesim
from lanesim import BotKind, MinionKind

from common import ON_CHAMPION, RULES, SUBTICKS, WINDING_UP

REACH = 680.0
STEP = 44.0
TICKS = 9000
SHIFTS = [ticks * sign for ticks in (90, 135, 180, 240, 300) for sign in (1, -1)]


def trace(kinds, setup, ticks):
    """Per tick: both positions, whether each attack is spent, whether each winds up on a minion, whether each lives."""
    game = lanesim.Game(RULES)
    pos, busy, wind_minion, alive = [], [], [], []
    for t in range(ticks):
        if game.step(setup if t == 0 else [], 1, kinds) != 1:
            break
        c = game.champions()
        now = game.tick * SUBTICKS
        pos.append([[c["x"][i], c["y"][i]] for i in (0, 1)])
        busy.append([(c["attack_ready_at"][i] > now) or c["action"][i] == WINDING_UP for i in (0, 1)])
        wind_minion.append([c["action"][i] == WINDING_UP and c["target_kind"][i] != ON_CHAMPION for i in (0, 1)])
        alive.append([c["alive"][i] for i in (0, 1)])
    return np.array(pos, float), np.array(busy), np.array(wind_minion), np.array(alive, bool)


def counts(traced, me, shift=0):
    """Ticks inside reach while the enemy is busy, busy ticks, inside while ready, ready ticks, ticks in the band, all ticks.

    With a shift, my position is taken `shift` ticks later than the enemy's.
    """
    pos, busy, _, alive = traced
    foe = 1 - me
    n = len(pos)
    idx = np.arange(max(0, -shift), min(n, n - shift))
    ok = alive[idx + shift, me] & alive[idx, foe]
    d = np.hypot(*(pos[idx + shift, me] - pos[idx, foe]).T)
    b = busy[idx, foe]
    inside = d <= REACH
    band = (d > REACH) & (d <= REACH + STEP)
    return np.array([(inside & b & ok).sum(), (b & ok).sum(), (inside & ~b & ok).sum(), (~b & ok).sum(), (band & ok).sum(), ok.sum()], float)


def index_of(total):
    return total[0] / total[1] - total[2] / total[3]


def main() -> None:
    rng = np.random.default_rng(0)
    setups = [[lanesim.place_minion(int(rng.integers(0, 2)), MinionKind.CASTER, float(rng.uniform(-600, 600)), 0.0)
               for _ in range(int(rng.integers(1, 4)))] for _ in range(16)]
    for pair in ((BotKind.LAST_HITTER, BotKind.LAST_HITTER), (BotKind.LAST_HITTER, BotKind.PUSHER), (BotKind.PUSHER, BotKind.LAST_HITTER)):
        traces = [trace(pair, setup, TICKS) for setup in setups]
        for me in (0, 1):
            total = sum(counts(t, me) for t in traces)
            nulls = [index_of(sum(counts(t, me, shift) for t in traces)) for shift in SHIFTS]
            print(f"{pair[me].name} at seat {me} against {pair[1 - me].name}: E_busy {total[0] / total[1]:.3f}, E_ready {total[2] / total[3]:.3f}, "
                  f"tether index {index_of(total):.3f}, shifted null mean {np.mean(nulls):.3f} (from {min(nulls):.3f} to {max(nulls):.3f}), "
                  f"share of time in the band {total[4] / total[5]:.4f}")


if __name__ == "__main__":
    main()
