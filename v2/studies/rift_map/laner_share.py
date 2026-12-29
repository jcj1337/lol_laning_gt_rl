"""Do laners die at jungle camps because our champion has one ability of the reference mage and not three?

A laner of level 6 to 8 with full HP dies at every camp when it stands and fights there alone, 25 to 40 s
into the fight. A jungler keeps 85% or more. Our ten champions share one kit, the attacks and the first
ability of the reference mage (docs/v2/reference_mechanics.md, "Champion reference"). The jungler has a
share that stands for its missing abilities (D-159), and the laners have none.

This script fights each camp twice on paper: with attacks and the first ability, and with the second and
the third as well, by the damage, cooldowns and skill order of the source. It prints the factor on the first
fight that makes it as short as the second. Every area hits the whole camp, as our own does. The ultimate is
left out, because players keep it for champions.

The factor is about 1.2, so the missing abilities explain a small part. The rest is in the reference's
own numbers: a laner has no pet, which halves what camps do to a jungler and heals it. **No rule was changed** (D-165). What
the paper leaves out is stepping back between attacks, slows and knock-backs.

    "$LANESIM_PY" studies/rift_map/laner_share.py      # from v2/, some seconds
"""

import numpy as np

# HP at level 1, armor and magic resistance of each monster (docs/v2/rift_reference.md section 5.1).
BIG, SMALL = (42.0, 42.0), (20.0, 20.0)
CAMPS = {
    "blue": [(2300, *BIG)], "red": [(2300, *BIG)], "gromp": [(2050, *BIG)],
    "wolves": [(1600, *BIG), (630, *SMALL), (630, *SMALL)], "raptors": [(1200, *BIG), *[(500, *SMALL)] * 5],
}
Q = ([90, 125, 160, 195, 230], 0.70, [7, 7, 7, 7, 7], 0.6)
W = ([70, 100, 130, 160, 190], 0.65, [13, 12, 11, 10, 9], 0.5)
E = ([60, 95, 130, 165, 200], 0.60, [17, 16.5, 16, 15.5, 15], 0.25)
"""Damage by rank, share of ability power, cooldown by rank, seconds from the cast to the hit."""
RANKS = {5: (3, 1, 1), 7: (4, 1, 1), 9: (5, 2, 1), 11: (5, 3, 1)}
POWER = {5: 40.0, 7: 60.0, 9: 110.0, 11: 150.0}
"""About the ability power that the middle's build has at that level."""


def seconds(camp: list[tuple], level: int, spells: list[tuple], ranks: tuple[int, ...], share: float, power: float) -> float:
    growth = (level - 1) * (0.7025 + 0.0175 * (level - 1))
    attack, period = 54 + 2.9 * growth, 1.0 / (0.658 + 0.625 * 0.02 * growth)
    left = [[hp * (1.0 + 0.1 * (level - 1)), armor, resistance] for hp, armor, resistance in camp]
    # When each hit lands: the attacks, and every spell as often as its cooldown lets it. One cast after the other, 0.3 s apart.
    hits = [(period * (n + 0.2), None, attack) for n in range(200)]
    for k, ((damage, scale, wait, delay), rank) in enumerate(zip(spells, ranks, strict=True)):
        hits += [(0.3 * k + delay + wait[rank - 1] * n, "area", damage[rank - 1] + scale * power) for n in range(40)]
    for at, area, raw in sorted(hits, key=lambda h: h[0]):
        for monster in left if area else left[:1]:
            monster[0] -= share * raw * 100.0 / (100.0 + monster[2 if area else 1])
        left = [m for m in left if m[0] > 0]
        if not left:
            return at
    return np.inf


def share_for(camp: list[tuple], level: int, power: float) -> float:
    whole = seconds(camp, level, [Q, W, E], RANKS[level], 1.0, power)
    shares = np.arange(1.0, 3.0, 0.005)
    return float(shares[int(np.argmax([seconds(camp, level, [Q], RANKS[level][:1], s, power) <= whole for s in shares]))])


def main() -> None:
    print(f"{'':10s}" + "".join(f"level {level:<4d}" for level in RANKS) + "   seconds with one ability and with three")
    found = []
    for name, camp in CAMPS.items():
        row = [share_for(camp, level, POWER[level]) for level in RANKS]
        found.append(row)
        times = "  ".join(f"{seconds(camp, level, [Q], RANKS[level][:1], 1.0, POWER[level]):.0f} and {seconds(camp, level, [Q, W, E], RANKS[level], 1.0, POWER[level]):.0f}" for level in RANKS)
        print(f"{name:10s}" + "".join(f"{s:<10.2f}" for s in row) + "   " + times)
    print(f"median {np.median(found):.2f}, mean {np.mean(found):.2f}, from {np.min(found):.2f} to {np.max(found):.2f}")
    for factor in (0.5, 1.5):
        other = [share_for(camp, level, factor * POWER[level]) for camp in CAMPS.values() for level in RANKS]
        print(f"with {factor} times the ability power: median {np.median(other):.2f}")


if __name__ == "__main__":
    main()
