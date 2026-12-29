"""Reinforcement timing at the hold position, and the minion counts through one held run (+3 casters, thin to parity, spot -1300)."""
from h2_common import HOLD_RULES, measure, row, rules, run
from h2_controllers import Hold

v = rules(HOLD_RULES).values
speed, spawn, first, gap = v["minion.move_speed"], v["lane.minion_spawn_x"], v["waves.first_spawn_ms"] / 1000, v["waves.interval_ms"] / 1000
own_walk, foe_walk = (spawn - 1180) / speed, (spawn + 974) / speed
print(f"from the ruleset: a team 0 wave walks {own_walk:.1f} s to x=-1180, a team 1 wave {foe_walk:.1f} s to x=-974, "
      f"so team 0's wave is there {foe_walk - own_walk:.1f} s sooner, every {gap:.0f} s (first at {first + own_walk:.1f} s and {first + foe_walk:.1f} s)")

r = run(3, controller=Hold(spot_x=-1300.0, surplus=0), champ_x=-1300.0, seconds=240)
print(row("+3, thin to parity, spot -1300", measure(r)))
n0, n1 = r["n0"], r["n1"]
ups0 = [s for s in range(2, 200) if n0[s] > n0[s - 1] and n0[s - 1] <= n0[s - 2]]
ups1 = [s for s in range(2, 200) if n1[s] > n1[s - 1] and n1[s - 1] <= n1[s - 2]]
print("seconds at which team 0's count near the tower starts to rise:", ups0)
print("seconds at which team 1's count on team 0's half starts to rise:", ups1)
for a, b in ((1, 90), (90, 200)):
    print(f"seconds {a} to {b}: team 1 minions on team 0's half min {min(n1[a:b])} max {max(n1[a:b])}, "
          f"team 0 minions near the tower min {min(n0[a:b])} max {max(n0[a:b])}, "
          f"team 1 front from {min(x for x in r['front1'][a:b]):.0f} to {max(x for x in r['front1'][a:b]):.0f}")
print("team 1 count each 5 s:", n1[5:200:5])
print("team 0 count each 5 s:", n0[5:200:5])
print("champion HP each 10 s:", [h // 100 for h in r["hp"][::300]][:21])
