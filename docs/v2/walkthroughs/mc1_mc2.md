# MC1 and MC2: items as data, and learning from decisions that last

This page explains the new C++ of mechanics version 3 and the learner of the first macro experiments. It assumes [e5_full_map.md](e5_full_map.md) for the map and [f0.md](f0.md) for PPO. What was measured is in [mc1_mc2.md](../mc1_mc2.md) and [mc1_mc2_more.md](../mc1_mc2_more.md), and the decisions are D-158 to D-176.

## 1. Items that are only data

The full map sells 36 things. None of them has a line of code of its own. An item is a table in `data/rift/rules.toml`:

```toml
[gear.pickaxe]
cost = 87500
attack_damage = 2500
component_1 = 0
```

The engine reads these tables into a `std::array<GearValues, GEAR>`. Item 12 is place 3 of that array, because the lane's eight items come first. One number for both lists is called a **good**.

**The price of an item depends on what you own.** A finished item is made of parts, and parts can be made of parts. So the price is a recursive question:

```cpp
void add_parts(const RiftTuning& t, std::size_t good, GoodCounts& parts) {
    for (const std::int32_t part : parts_of(t, good)) {
        if (part != 0) {
            parts[static_cast<std::size_t>(part - 1)] += 1;
            add_parts(t, static_cast<std::size_t>(part - 1), parts);
        }
    }
}
```

A **recursive** function calls itself. It has to end, and here it ends because a part stands before the item that is made of it. The loader checks this once (`goods_error`), and refuses the file otherwise. That is a common pattern: *check data where it enters, and trust it afterwards.*

`GoodCounts& parts` with the `&` is a **reference**. The function adds to the caller's array and not to a copy. `const RiftTuning& t` is a reference that may only be read.

**An answer that may be missing.** The shop's question is "what should this champion buy next?", and the answer may be "nothing".

```cpp
std::optional<std::size_t> wanted_good(const RiftState& s, const RiftTuning& t, Team team, std::size_t i);
```

`std::optional` holds a value or nothing. The caller has to look before it uses the value. The old way, returning −1 for "nothing", works until somebody forgets to check.

## 2. Luck for things that happen at once

Two teammates hit a monster in the same instant, and it dies. Who gets the gold? The first version gave it to the lower seat number. This was the top laner before the carry, every time.

```cpp
const std::array<std::uint32_t, TEAM_SIZE> turns = turns_at(s, s.monsters[slot]);
const auto sooner = [&shares, &turns](std::size_t a, std::size_t b) {
    return std::tuple(shares[a].began, shares[a].second_team, turns[a % TEAM_SIZE], a)
         < std::tuple(shares[b].began, shares[b].second_team, turns[b % TEAM_SIZE], b);
};
```

`turns_at` draws a random order of the five for this one monster, by the hash of [e5_full_map.md](e5_full_map.md) §6. The drawing depends on the seed and the number of the monster, never on what somebody did.

`std::tuple` packs several values, and `<` compares them like words in a dictionary: the first value decides, and the next one only when the first is equal. So whoever hit earlier still comes first. Luck decides only real ties. The part in square brackets is a **lambda**, a small function written where it is used. `&shares` lets it look at the variable outside.

## 3. A decision that lasts

An agent of the lane decides every few ticks. Our learner names a job, such as "clear the raptors", and is asked again when it is over. That takes 5 s or a minute. Such a problem is called a **semi-Markov decision process**: the time between two decisions is part of the outcome.

This changes one thing in the mathematics. PPO needs the advantage of each decision, and with equal steps the reward after $k$ steps counts $\gamma^k$. Here a decision that lasts $k$ looks collects

$$R = r_0 + \gamma r_1 + \dots + \gamma^{k-1} r_{k-1}, \qquad \delta = R + \gamma^{k} V(s') - V(s).$$

The value of the next state is discounted by the length of the decision. If we forgot this, a camp that takes 40 s would look as good as one that takes 10 s with the same pay.

`lasting_gae` computes it backwards in one pass. An example with $\gamma = 0.5$, no trace and a value of zero everywhere: a job lasts three looks and pays 0, 0, 8. Its return is $0.25 \cdot 8 = 2$. Two jobs of one look that pay 2 each are worth $2 + 0.5 \cdot 2 = 3$. The second choice is better, although it pays half as much in all.

**The tail.** The learner decides for 120 s. A push at the end of this time pays 20 s later. So scripts play on for 60 s, and their pay still belongs to the last decision. Without it, the last decisions of every episode would learn that nothing matters.

## 4. Why a network could not find the nearest camp

The first learner of MC1a missed its pass line. We did not train longer. We asked the same network to copy a simple rule that it could watch, "go where work can begin soonest". It copied badly: 14 to 17% lost, where the rule loses 9%.

The rule compares 14 camps. The plain network gets their 70 numbers in one row and has to learn for each camp separately that small numbers mean near. It sees few examples of each.

`CampActor` looks at every camp with **the same small network** and adds each score to the job of that camp:

```python
rows = x[:, SECTION["camps"] : SECTION["camps"] + 80].reshape(-1, 16, 5)[:, self.camps] * factor
each = torch.cat([seen[:, None].expand(-1, len(self.camps), -1), rows, marks], dim=-1)
return out.index_add(1, torch.tensor(self.columns), self.score(each)[..., 0])
```

What it learns at one camp holds at all of them. This is called **weight sharing**. It copied the rule with 9.5% lost. Nothing in it says that near is good.

*The lesson:* when learning fails, copying a known solution separates two causes. If the copy fails too, the network or its input is at fault. If the copy succeeds, look at the learning.

## 5. An explanation that a test refuted

With the new network the learner still missed. We looked at its choices one by one. MC1a has no luck, so a game can be played again up to a decision with another camp named there, and the difference is exact. In more than a quarter of the decisions another camp was clearly better, and there the policy gave the better camp a chance of 0.0001. It had stopped trying.

**Why a policy becomes certain.** PPO adds $c$ times the entropy of the policy to what it maximizes. **Entropy** is large when many options are likely. For one decision with advantages $A_i$, the policy that maximizes $\sum_i \pi_i A_i + c \, H(\pi)$ is

$$\pi_i = \frac{e^{A_i / c}}{\sum_j e^{A_j / c}}, \qquad \text{so} \qquad \frac{\pi_1}{\pi_2} = e^{(A_1 - A_2)/c}.$$

PPO divides advantages by their spread, so $A_1 - A_2$ may be 0.3. With $c = 0.01$ the odds are $e^{30}$, and with $c = 0.05$ they are $e^{6} = 400$. An option with odds of $1 : e^{30}$ is never tried again.

That was a good story, and it made a prediction: with a larger $c$ the learner gets better. We wrote the prediction down, ran it, and it was wrong. The policy tried more and chose as badly.

*The lesson:* a mechanism that is real need not be the one that limits you. The test was cheap because the prediction stood in the file before the run.

## 6. A fault that looked like a result

In MC1b the learner chose by which camps were there. It did the same with 35% and with 95% of its HP. We wrote that down as a result: health does not matter here. In truth the learner could not see it.

A camp that is gone returns "in 25 minutes", so one input was 25, and its neighbours were near 1. Look at one unit of the first layer, $\tanh(w_1 x_1 + w_2 x_2 + \dots)$. With $x_1 = 25$ and an ordinary weight of 0.1, the first term alone is 2.5. $\tanh(2.5) = 0.987$, and $\tanh$ is nearly flat there. The slope is $1 - 0.987^2 = 0.026$. A change of health by 0.6 moves the output by $0.026 \cdot 0.1 \cdot 0.6 = 0.0016$. The unit is **saturated**. A small slope also means a small gradient, so it does not learn its way out.

The remedy is old: subtract the mean of each input and divide by its spread, and first cap what has no meaning beyond a limit.

```python
def forward(self, x):
    return ((x - self.mean) / self.spread).clamp(-5.0, 5.0)
```

*How to find such a fault* is the more useful part. No test failed, and the curve went up. What shows it is a **positive control**: a problem with a known answer that looks like the real one. We kept what the learner sees and made up its pay, "going home pays when you are hurt". A learner that works finds this rule. Ours found nothing, even when the effect was as large as the luck. After the repair it found nine tenths of it (`control.py`).

A second fault was in the order of the training starts. Game $g$ played starts $g, g+1, g+2, \dots$, which looks harmless with 2,048 of them. With 64 games side by side, one round uses 64 neighbours and the next one 63 of the same. `rounds` now deals the starts like cards: all of them once, then a new shuffle.

```python
def rounds(starts, games, rng):
    waiting = np.zeros(0, dtype=int)
    while True:
        while len(waiting) < games:
            waiting = np.concatenate([waiting, rng.permutation(starts)])
        yield waiting[:games]
        waiting = waiting[games:]
```

A function with `yield` is a **generator**. It hands out one round, stops there, and goes on from the same place when the next one is asked for.

**The third fault was in our reading.** In MC2 the learner spent 42% of the first minute on the dragon when no enemy came, and 28% when four did. That looks like a choice. Then we played a simple rule in the same scenes, one that cannot see enemies at all. It fell from 46% to 29%. We looked at the dragon: with four enemies it is dead after 37 s and not after 65. Then there is nothing left to spend time on.

This is the mirror image of the positive control: a **negative control**, a player who is known *not* to look at the thing in question. It showed that the share can fall without any choice. It did *not* show that the learner makes none. For that we needed a number that nothing else can move: the very first choice, when both scenes are still the same but for the enemies.

```python
dragon = played.jobs == clear(DRAGON)      # (looks, scenes)
"at once": dragon[0]                       # nothing has happened yet
"dragon": dragon[:12].mean(0)              # a minute, in which much happens
```

The learner's first choice is the dragon in 25% of the scenes without enemies and in 16% with four. The rule's is 67% both times. So there is a choice, and it is smaller than the share made it look.

## 7. The best plan of a noisy scene

Twelve plans are played from the same scene, and one has the highest value. How good is the best plan? The plain maximum is too high. Throw twelve equal dice: the highest shows about 5.9 on average, although every die is worth 3.5.

```python
for k in range(times):
    chosen = np.delete(values, k, axis=2).mean(2).argmax(0)
    out.append(values[chosen, np.arange(values.shape[1]), k])
```

Each scene is played four times. We choose the plan on three of them and read its value on the fourth, and do so for each in turn. The luck that helped a plan to be chosen does not help it on the fourth. This is **cross-fitting**. For the dice it gives 3.5, which is right. When plans really differ it is a little too low, because the choice is sometimes wrong.

## 8. What a branch must not know

Section 7 picks a plan by playing it. There is a second trap, and we fell into it.

**A snapshot holds the whole game, and its future too.** The state has a field `seed`. The scripts take their moods from it: `mood_of` hashes the seed with the stretch of time, the team and the seat. No random number is stored, because a hash can be computed at any time. This is what makes a game repeatable, and what makes a branch replay the *same* future. Play twelve plans from one snapshot, and in all twelve the enemy jungler decides at 8:45 to go for the dragon. The best of the twelve is the one that fits this.

Think of poker. You want to know whether a call was right. You may deal the hidden cards again a hundred times and count. If you always leave the *next* card where it lay, you find out what was right for that one card.

So a hidden state is drawn in two parts:

```python
seed = int(rng.integers(2**63))
if builds_of(seed) == builds:
    return state[:at] + seed.to_bytes(8, "little") + state[at + 8 :]
```

The snapshot is a row of bytes, and the seed is 8 of them, at the place `at`. `to_bytes(8, "little")` writes the number as the processor stores it, lowest byte first. The item builds follow from the seed as well, and a player can see items. So a seed that changes a build is thrown away and another one is drawn. *Change what is hidden, and keep what was seen.* Our cut is too deep in one place. A mood lasts up to 75 s, and the new seed also changes the one that has begun, although it may already show in how somebody moves (O-93).

**How do you find the place of a field in a snapshot?** `dice_at` starts a game with the seed `0x1122334455667788` and looks for these eight bytes. They occur once, and an `assert` says so. That is safer than counting the fields of the struct by hand, because the count goes wrong as soon as somebody adds one.

**A test for a leak** needs no knowledge of the code. Take two games that look the same to one team and differ in everything hidden. Draw hidden states for both. If any draw differs, something hidden has gone in. `test_rift_learning.py` does this, and one of the two games has another seed.

**The pull.** 16 games per plan leave a lot of luck in a mean. If the leads of a plan differ between scenes with variance $s^2$, and between games of one scene with $g^2$, the best guess from $n$ games is

$$m + \frac{s^2}{s^2 + g^2/n}\,(\bar x - m),$$

where $m$ is what the plan is worth in general. In MC2 $s = 326$, $g = 1697$ and $n = 16$. The factor is 0.37. So we believe about a third of what 16 games say, and the rest of the time we believe the rule. In statistics this is called **shrinkage**.

## 9. Check yourself

1. A build lists an item that is made of a later one in the file. When do we find out? *(When the rules are loaded. `goods_error` names it, and no game starts.)*
2. Two teammates hit a monster at different moments of the same tick. Does luck decide? *(No. The moment comes first in the tuple.)*
3. $\gamma = 0.9$ for each look. A job pays 10 after four looks. What does it count? *(The pay falls into the fourth look, so $0.9^3 \cdot 10 = 7.3$.)*
4. The bonus for entropy is $c = 0.1$, and two jobs differ by 0.2 spreads. What are the odds at the end? *($e^{0.2/0.1} = e^2$, about 7 to 1. The worse job is still tried in one of eight decisions.)*
5. An input is 0 for most scenes and 40 for some. What happens to the others in the same layer, and what do you do? *(Units with a weight on it saturate when it is 40, and the others are lost there. Cap it, then scale it.)*
6. Why does a plan that was chosen by its highest value do worse when it is played again? *(It was chosen partly for its luck.)*
7. A post-game tool branches the recorded game with its own seed and says "you should have gone home here". What is wrong? *(It knows what the others were going to do. It has to average over seeds.)*
8. $s = 300$, $g = 1200$, 16 games. How much of a plan's lead do we believe? *($300^2 / (300^2 + 300^2)$, one half.)*

## 10. Exercises

1. Set `game.gear = 0` and play the same scripted game with and without it. Compare the gold in the purses at 30 minutes.
2. In `test_rift_learning.py`, change the length of the decision in the GAE example and compute the new advantage by hand before you run it.
3. In `control.py`, make the made-up pay depend on the gold in the purse in place of the health. Does the learner find that rule too? It takes about a minute for each size of the effect.
4. In `belief.py`, `particles` calls `with_new_dice` for every drawn state. Leave the call out and run `test_rift_learning.py`. Which test fails, and why does it know?
