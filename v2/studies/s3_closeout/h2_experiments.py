"""The H-2 cause table. Each run is 300 s. entered, left_out and held are over the whole run, the rest over the first 90 s.

entered   first second team 1's foremost minion is in tower 0's reach (the lane book's measure, x <= -1133.4)
left_out  first second that minion is farther out than x = -400, or team 1 has no minion on team 0's half
held      the earlier of the two; "none" means the fight stayed between the two edges for 300 s
"""
import lanesim

from h2_common import measure, row, run
from h2_controllers import Hold

SECONDS = 300


def show(name, extra, **kw):
    r = run(extra, seconds=SECONDS, **kw)
    alive = r["alive"]
    deaths = sum(1 for a, b in zip(alive, alive[1:]) if a == 1 and b == 0)
    print(row(name, measure(r)) + f"  deaths300 {deaths}  cs300 {r['cs'][-1]}")
    return r


def hold(spot_x=-1280.0, **kw):
    return dict(controller=Hold(spot_x=spot_x, **kw), champ_x=spot_x)


print("A. the two book starts, controls and the built-in controllers")
for extra in (1, 3):
    print(f" team 1 has {extra} extra casters")
    show("no champion", extra, champ_x=None)
    show("built-in last_hitter", extra, bot=lanesim.BotKind.LAST_HITTER)
    show("built-in pusher", extra, bot=lanesim.BotKind.PUSHER)
    show("idle at x=-2400", extra, **hold(-2400.0, last_hit=False))
    show("idle at x=-1280 (draws the wave)", extra, **hold(last_hit=False))
    show("last-hit at x=-1280", extra, **hold())
    show("last-hit + pace from casters", extra, **hold(kite=True))
    show("last-hit + thin to parity", extra, **hold(surplus=0))
    show("thin to parity, no last hits", extra, **hold(surplus=0, last_hit=False))
    show("thin to parity, any kind", extra, **hold(surplus=0, melee_first=False))

print("B. the start moved 200 units out from the tower (waves at -980 and -774)")
for extra in (1, 3):
    show(f"+{extra} no champion", extra, champ_x=None, own_x=-980.0, foe_x=-774.0)
    show(f"+{extra} built-in last_hitter", extra, bot=lanesim.BotKind.LAST_HITTER, own_x=-980.0, foe_x=-774.0, champ_x=-1300.0)

print("C. last-hit + thin to parity, by starting surplus and standing spot")
for extra in range(0, 7):
    for spot in (-1300.0, -1280.0, -1260.0):
        show(f"+{extra} casters, spot {spot:.0f}", extra, **hold(spot, surplus=0))
