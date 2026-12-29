# F1.5: does gold that buys something change a decision?

Status: sections 1 to 6 were written before any value was computed. **It supports no research claim.**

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
