# F1.5: does gold that buys something change a decision?

Status: finished on 2026-12-28. The gate for a learning pilot was not met, so nothing was trained. Sections 1 to 6 were committed before any value was computed, and section 8 was added after the first values. **It supports no research claim.**

## 1. The question

Until F1 gold was only a score. F1.5 gives it a use: eight items at a shop, and the shop is at home ([walkthroughs/f1_5.md](walkthroughs/f1_5.md)). Checkpoint D found that the value of a recall was the least stable of all, and named worthless gold as a likely reason (f0_decisions.md §11 and §14). We ask three things.

1. Do the decisions of F0 change value when gold can be spent?
2. Does a full purse give a reason to go home, without any reward for recalling?
3. Is a finished item worth more than its parts, and are the parts worth more than the gold?

## 2. The states

**Eleven situations:** the ten of [f0_decisions.md](f0_decisions.md) §2 and `trade_even` of F1, rebuilt under mechanics version 6. Three are recalls, three are waves, two are contested last hits, three are trades.

**What the champions own.** Both sides hold Doran's Ring, and the rest of their gold is unspent. That is the starting gold, the passive gold to that minute, and seven tenths of the gold of the earlier waves, minus the 400 of the ring. It comes to 490 to 880 gold. None of it buys Lost Chapter (1,200) yet.

**Six recalls with a purse.** Even waves, at 80% HP (`healthy`) or at 30% against 70% (`hurt`). Our purse holds 250, 1,150 or 1,300 gold: nothing to buy, one wave short of Lost Chapter, or enough for it. Theirs holds 250.

**The items and the purse are written into the snapshot.** The rest of the state still comes from engine commands alone. HP and mana keep their shares of the new maximum. Both champions are given the same earned gold, and a smaller purse has spent more, so no lead is written into a state. Such a state cannot be saved as a replay from 0:00.

## 3. Who plays

The player of [f1_orb.md](f1_orb.md) §3 with the mixed rule for the Orb, on both sides and in every branch. Three arms differ in the shop alone.

| Arm | What it does |
|---|---|
| None | Never buys. The purse stays a score, as at F0 and F1. |
| Shop | Buys whenever it is at home: Doran's Ring, then the parts of Luden's Echo as it can pay for them, then boots and a rod. It goes home only when it is below 25% HP. |
| Trips | The same, and it also walks home as soon as its purse finishes Lost Chapter or Luden's Echo |

The alternatives of the window are those of F1. The recalls keep the pair of F0: go home now, or farm for 30 s first. In both, the champion waits at home until it has 95% HP.

## 4. What is measured

As in f1_orb.md §4: 64 variants from both seats, 300 s, the lead in earned gold discounted first and undiscounted second, the mean over the last 90 s. HP, deaths and kills go with it. So do the gold spent and the recalls of both sides.

- **What the shop does to a decision** is its value under Shop or Trips minus its value under None, over the same variants.
- **What a purse does to a recall** is the value of going home now with 1,150 or 1,300 gold minus the value with 250.
- **What an item is worth.** From `wave_even`, our side holds Lost Chapter, or its two parts and 500 gold, or 1,200 gold. The other side holds 1,200 gold. Nobody shops for 300 s.
- **Does going home pay?** From `wave_even`, Shop plays None, Trips plays None, and Trips plays Shop, over 600 s.

The items' later effects count for little in the discounted value. With a half-life of 60 s, gold earned four minutes from now counts for a sixteenth. That is why the undiscounted value is always shown beside it.

## 5. The gate

The shop **moves a situation** when both arms with a shop move its discounted value by at least 20 gold in the same direction, each with an interval that excludes zero.

**A learning pilot is justified when both hold:**

1. at least two of the eleven situations move;
2. Trips leads Shop by at least 20 undiscounted gold with an interval that excludes zero.

The second condition is the point of the stage. If a script that goes home for an item does no better than one that does not, an agent has nothing to learn there that we could check. Then the stage closes without training, and scripts shop.

## 6. What we expect

1. A finished item is worth more than its parts, and its parts more than the gold.
2. 1,300 gold raises the value of going home now, more for the healthy champion than for the hurt one, which goes home soon in any case.
3. 1,150 gold lowers it: one more wave finishes the item.
4. Trips beats Shop, and Shop beats None.
5. Being ahead in HP is worth more with a shop, because the side that is driven off also shops later.

## 7. What the study found

Everything below is the discounted gold lead of the first alternative over the second, unless it says undiscounted.

### 7.1 A shop that both sides use moves few decisions

| Situation | A over B | None | Shop | Trips | Moves |
|---|---|---:|---:|---:|---|
| `recall_low_even` | go home now over one wave later | +240 ± 11 | +250 ± 13 | +259 ± 12 | no |
| `recall_low_crash` | the same | +219 ± 14 | +241 ± 12 | +244 ± 11 | yes, by 22 and 26 |
| `recall_half_even` | the same | −23 ± 12 | −18 ± 13 | −40 ± 13 | no |
| `wave_even` | push over last-hit | −11 ± 9 | −12 ± 8 | −13 ± 8 | no |
| `wave_ahead` | the same | +17 ± 24 | +13 ± 24 | +13 ± 23 | no |
| `wave_behind` | the same | −11 ± 7 | −6 ± 6 | −4 ± 6 | no |
| `contest_healthy` | stand forward over stay back | +15 ± 12 | +19 ± 12 | +21 ± 12 | no |
| `contest_hurt` | the same | +8 ± 12 | +6 ± 12 | +3 ± 12 | no |
| `trade_ahead` | attack over farm | +25 ± 11 | +28 ± 11 | +22 ± 10 | no |
| `trade_even` | the same | +10 ± 17 | +16 ± 16 | +9 ± 16 | no |
| `trade_outnumbered` | the same | −20 ± 28 | −18 ± 24 | −22 ± 27 | no |

One of eleven moves. In 300 s each side spends 1,000 to 1,600 gold, mostly on the same items, so the shop changes both sides alike.

### 7.2 A full purse is a reason to go home

How much more it is worth to go home now, with this purse against 250 gold:

| Champion | Purse | None | Shop | Trips |
|---|---:|---:|---:|---:|
| Healthy, 80% HP | 1,150 | −6 ± 13 | +28 ± 14 | +22 ± 14 |
| Healthy, 80% HP | 1,300 | +3 ± 13 | **+38 ± 14** | **+35 ± 14** |
| Hurt, 30% HP | 1,150 | +8 ± 13 | +20 ± 15 | +19 ± 15 |
| Hurt, 30% HP | 1,300 | +14 ± 15 | **+46 ± 15** | **+48 ± 15** |

**The purse does nothing while the shop is closed, and it raises the value of going home when the shop is open.** Undiscounted, the 1,300 are worth 114 ± 49 and 95 ± 48 more under Shop. For the healthy champion going home now still loses to one more wave (−16 ± 9). The purse shrinks the loss from −54.

### 7.3 A finished item beats its parts, and the parts beat gold

Over 300 s in which nobody shops, from `wave_even`:

| Comparison | Discounted | Undiscounted |
|---|---:|---:|
| Lost Chapter over 1,200 unspent gold | +78 ± 10 | +132 ± 26 |
| Tome, Sapphire and 500 gold over 1,200 unspent gold | +51 ± 9 | +96 ± 21 |
| Lost Chapter over its parts and 500 gold | +27 ± 9 | +36 ± 26 |

Lost Chapter does not earn back its 1,200 gold in five minutes. It pays about a ninth of it. We expect more in a longer game.

### 7.4 Walking home for an item does not pay for this script

Over 600 s from `wave_even`:

| Ours against theirs | Undiscounted lead | Gold spent, ours and theirs | Recalls, ours and theirs |
|---|---:|---:|---:|
| Shop against None | +126 ± 32 | 1,942 and 0 | 4.0 and 4.8 |
| Trips against None | +97 ± 31 | 2,636 and 0 | 4.8 and 4.3 |
| **Trips against Shop** | **−2 ± 30** | 2,620 and 1,899 | 5.2 and 4.2 |

The Orb already sends both players home for HP about every two and a half minutes, and they shop on those trips. One more trip buys 720 gold of items and costs about what they return.

## 8. Two checks added after these values were read

`recall_low_even` was worth −25 at F0 with the scripted last-hitter, and it is worth +240 here with the shop closed. The shop cannot be the reason, so we asked what is. And every value above comes from one kind of player, so we let the trained agent of F1 play on, greedy, with a script that buys for it. Going home now over one wave later:

| Situation | No casts, no shop | Scripts, no shop | Scripts, shop | Agent, no shop | Agent, shop |
|---|---:|---:|---:|---:|---:|
| `recall_low_even` | −24 ± 9 | +240 ± 11 | +250 ± 13 | +222 ± 18 | +213 ± 18 |
| `recall_low_crash` | +8 ± 5 | +219 ± 14 | +241 ± 12 | +286 ± 16 | +287 ± 16 |
| `recall_half_even` | −1 ± 7 | −23 ± 12 | −18 ± 13 | +140 ± 24 | +150 ± 26 |
| Healthy: 1,300 gold against 250 | −10 ± 14 | +3 ± 13 | **+38 ± 14** | +3 ± 30 | **+60 ± 32** |
| Hurt: 1,300 gold against 250 | −5 ± 12 | +14 ± 15 | **+46 ± 15** | −2 ± 28 | **+23 ± 22** |

- **The Orb makes low HP dangerous.** At 30% HP a script that farms one more wave dies about once more than one that goes home. Without casts nobody dies, and the value is near zero as at F0.
- **Scripts and the trained agent agree about low HP.** Both value going home now at 210 to 290 gold. At F0 and F1 they agreed on no value of this size.
- **They disagree at 55% HP.** The agent punishes a champion at half HP and the scripts do not.
- **They agree about the purse,** in both conditions, and only when the shop is open. The interval of the agent for the hurt champion only just excludes zero.

## 9. The same decisions across the stages

Discounted. At F0 nobody casts, nobody goes home by itself, and gold buys nothing.

| Situation | F0 script | F0 agent 60M | F1 script, no casts | F1 script | F1 agent | F1.5 script, shop |
|---|---:|---:|---:|---:|---:|---:|
| `recall_low_even` | −25 | −47 | −24 | +240 | +222 | +250 |
| `recall_low_crash` | +11 | +18 | +8 | +219 | +286 | +241 |
| `recall_half_even` | +2 | −14 | −1 | −23 | +140 | −18 |
| `wave_even` | −18 | +9 | −12 | −22 | +24 | −12 |
| `wave_ahead` | −53 | −16 | −50 | +41 | +3 | +13 |
| `wave_behind` | −29 | −26 | −25 | −17 | −19 | −6 |
| `contest_healthy` | +57 | +15 | +63 | +27 | −110 | +19 |
| `contest_hurt` | +59 | +3 | −40 | +10 | −15 | +6 |
| `trade_ahead` | −42 | +15 | +40 | +38 | −21 | +28 |
| `trade_even` | | | −42 | +43 | −92 | +16 |
| `trade_outnumbered` | −48 | −82 | −57 | −5 | −236 | −18 |

The three recalls of the F1 columns were played at version 6 with the shop closed and a ring on both sides (section 8). Between F0 and the third column the player changed as well: it goes home when hurt, attacks a weak enemy, and its push also last-hits (f1_orb.md §3).

**What changed when.** The ability changed the decisions about HP and position. The shop changed the decision about when to go home, and little else in five minutes.

## 10. Conclusion

**The gate is not met,** in either of its conditions: one situation moves where two were needed, and Trips does not beat Shop. **So nothing was trained at F1.5,** and scripts shop (D-144). The stage used no training time.

**The expectations of section 6.**

1. Held.
2. The first half held. The second did not: the purse is worth as much to the hurt champion.
3. Wrong. 1,150 gold raised the value too. We think the 50 gold that are missing arrive as passive gold during the recall and the healing. We did not test it.
4. Half held. Shop beats None, and Trips does not beat Shop.
5. Not seen. `trade_ahead` did not move.

**What this does not show.**

- That a better timed trip home does not pay. Our script walks home at once, whatever the wave does. A trip after a crashed wave may be worth more, and that is the decision the project is after.
- That an agent could not learn it. We did not try, because our best script shows no gain to check it against.
- Anything about the longer game. Items pay later than the discount and 300 s can see.
- The agent of F1 never saw an item. Its values at version 6 are played outside its training.
- The items leave out effects of their own ([walkthroughs/f1_5.md](walkthroughs/f1_5.md) §7).

## 11. Reproduce

```bash
"$LANESIM_PY" v2/studies/f1_5_economy/run.py --check
"$LANESIM_PY" v2/studies/f1_5_economy/run.py --out runs/v2/f1_5_economy --save artifacts/v2/f1_5/values.json          # about 5 minutes
"$LANESIM_PY" -m lanesim.rl.widen --from f1 --actor F1_ACTOR.pt --out F1_WIDENED.pt --new-verb-logit -1000000
"$LANESIM_PY" v2/studies/f1_5_economy/followup.py --out runs/v2/f1_5_economy --actor F1_WIDENED.pt --save artifacts/v2/f1_5/followup.json
```

The method was committed as `81dee54d`, before any value. `followup.py` was written after the values of `run.py` were read.
