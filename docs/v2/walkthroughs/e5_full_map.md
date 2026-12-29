# The full map

This page explains how the engine plays a whole map with ten champions, and the C++ behind it. It assumes [s2.md](s2.md) for minions and [s3.md](s3.md) for champions. What the map contains is in [full_map.md](../full_map.md), and the diagrams are in [architecture.md](../architecture.md) §1.6 and §2.8. The decisions are D-146 to D-156 in [decisions.md](../decisions.md).

## 1. The problem

The lane's rules were written for one champion on each side and one straight lane. The full map has five champions, three curved lanes, walls and monsters. Most rules are the same in both: how a minion picks a target, how a projectile flies, how damage is added up.

There were three ways to go.

1. *Copy the lane's engine and change the copy.* Quick, and from then on every fix has to be made twice.
2. *Replace the lane by the full map with one lane.* One engine, but a lane study would then pay for ten champions and a map, and every recorded result would change.
3. *Write each shared rule once, and let the compiler make two versions.* This is what we did.

## 2. A rule that is compiled twice

A **template** is a function with a blank in it. The compiler fills in the blank and makes one function for each type we ask for.

```cpp
template <typename S, typename T>
void select_targets(S& s, const T& t, const Rosters<S>& rosters);
```

`S` is the state and `T` are the rules. At the end of `targeting.cpp` we ask for two versions:

```cpp
template void select_targets(State&, const Tuning&, const Rosters<State>&);
template void select_targets(RiftState&, const RiftTuning&, const Rosters<RiftState>&);
```

These two lines are called explicit instantiations. Without them the compiler would make a version only where it sees a call, and the body would have to stand in the header. With them it stays in the `.cpp` file like any other function.

**How the two versions differ.** Where a rule needs something that is not the same in both worlds, it asks a small function:

```cpp
// core/lane_world.hpp
inline bool tower_shoots(const State&, std::size_t) { return true; }

// rift/rift_world.hpp: inhibitors and the Nexus are in the same list as towers, and do not shoot
inline bool tower_shoots(const RiftState&, std::size_t slot) { return slot < FIRST_INHIBITOR; }
```

Both have the same name. The compiler picks one by the type of the first argument, which is ordinary overloading. Some forty such questions separate the two games, and they stand in the two files in the same order. To learn how the full map differs from the lane, read `rift_world.hpp` beside `lane_world.hpp`.

**What it costs.** Nothing at run time: there is no switch in the tick and no function called through a pointer. The lane's digests did not change, and neither did its speed. The price is in reading. An error inside a template is reported with both type names in it, and the messages are long.

## 3. A state without pointers

`RiftState` is one block of 26,616 bytes. Every list in it has a fixed size:

```cpp
std::array<Monster, MONSTER_SLOTS> monsters;               // 34 places
std::array<std::array<Minion, MINIONS>, TEAMS> minions;    // 128 for each team
```

A snapshot is a copy of these bytes, and it takes 0.6 µs. This is what makes counterfactuals cheap: one position can be copied a thousand times and played on.

Two consequences are worth knowing.

- **An empty place is all zero bytes.** Otherwise two equal games could differ in the leftovers of a dead minion, and their digests would differ too.
- **The size is written down as a sum.** `static_assert(sizeof(RiftState) == 72 + 24 + 10 * (108 + 200 + 24) + ...)` is checked by the compiler. If somebody adds a field and the compiler inserts invisible padding, the build stops. Padding holds whatever was in memory before and would end up in the digest.

If a list is full, the game fails with a named reason. It never drops a minion silently.

## 4. Finding a way around walls

The map is a grid of 297 by 297 cells of 50 units. A search over 88,000 cells for each walking champion would be far too slow. We use a fact of geometry: **the shortest way around walls bends only at corners of walls.**

1. When the rules are loaded, `RiftMap` finds the corners and links those that see each other.
2. It computes the shortest distance between every pair and stores which corner comes first.
3. In the game, `next_corner(from, goal)` first asks whether the goal is in plain sight. If not, it takes the ten nearest corners that the walker sees and the ten that see the goal, and picks the pair with the smallest sum.

Step 3 takes 18 µs, more than a whole tick. So a unit remembers its corner. `follow_way` asks again only when the unit has arrived, or when the goal has moved by more than 200 units.

**Why rounding matters.** The map must look the same from both sides. In C++ the conversion `static_cast<int>(x)` cuts toward zero, so −0.4 and 0.4 both become 0. Rounding by adding 0.5 would treat the two sides differently. `cell_of` therefore adds +0.5 to positive numbers and −0.5 to negative ones, and the cell of −p is always minus the cell of p. The test plays a game and its mirror image for five minutes and compares all bytes.

## 5. What a team sees

`refresh_vision` runs on every fourth tick. Each champion, minion, structure and ward is an eye. A team sees a point when an eye is close enough, no wall is between them, and the point is not in a patch of brush in which the eye does not stand.

The result is a bit on each unit, `seen_by`. The observation asks this bit, and the scripts ask it, and nobody else decides what is hidden. **A rule that is written in one place can be tested in one place:** the test changes everything that a team cannot see and requires that its observation does not change by one number.

What a team *knows* is more than what it sees. It remembers where an enemy was last seen. It believes that a camp is alive until it looks. If it saw the camp die, it knows when the camp returns.

## 6. Chance without a generator

The kind of the next dragon is random. A usual generator changes its state with each number drawn. One more draw anywhere would then change all later ones, and a champion's action could change the luck of the game.

```cpp
draw(s.seed, Draw::Element, i)
```

This is a hash: a function that turns the seed, the purpose and a count into a number that looks random. The fourth dragon has the same element whatever happened before. Two branches of a counterfactual therefore meet the same luck, and their difference is caused by the decision alone.

## 7. Three faults and what they teach

**The first clear that nobody finished.** Tests of the camps passed. Then a study played all 720 orders in which a jungler can take six camps, and 607 did not finish. A monster gave up on a champion who hit it from the edge of its range. The leash was measured from centre to centre and the attack range from edge to edge. *Two distances that are compared must be measured in the same way.*

**The jungler who was visible through the fog.** An attacked unit reveals its attacker for two seconds. Monsters were units too, so clearing a camp showed the jungler to the enemy. No test had asked. We saw it in the viewer. *Watch the thing that you built.*

**The buff that passed through two kills.** Champion A holds the blue buff. In one tick, B kills A and C kills B. The buff should be lost: it goes to B, who dies in the same tick, and C hit B before B had it. Our loop paid the deaths one after the other, each from the state that the last one had left. So C got the buff if A came first in the loop, and not otherwise. An independent reviewer found it by reading.

```cpp
struct Standing {
    std::array<std::array<Champion, TEAM_SIZE>, TEAMS> champions;
    std::array<std::array<Fighter, TEAM_SIZE>, TEAMS> fighters;
};
const Standing stood{.champions = s.champions, .fighters = s.fighters};
```

`stood` is a copy of all champions from before the first death is paid. Every kill of the tick now reads from `stood` and writes to `s`. A `const` copy cannot be changed by mistake, because the compiler refuses. The copy costs little: it is made only in ticks in which somebody dies. *Things that happen at the same moment must read the same moment.*

## 8. Check yourself

1. Why does `rift_world.hpp` not have to say that it replaces `lane_world.hpp`? *(Both sets of functions exist side by side. The type of the first argument decides which one a call means.)*
2. A new field of one byte is added to `Camp`, which holds 16 bytes without padding. What happens first? *(The build stops at `static_assert(sizeof(Camp) == 16)`.)*
3. A champion chases an enemy who runs behind a wall. How often is the way computed? *(When the enemy has moved 200 units from the goal of the last search, or when the chaser reaches the corner.)*
4. Two branches begin with the same bytes, and in one of them the dragon dies a minute later. Is the element of the next dragon the same? *(Yes. It depends on the seed and on how many dragons were slain before.)*
5. Why is sight the last step of a tick and not the first? *(The players decide after the tick. They should see what is there when they decide.)*

## 9. Exercises

1. Load the rules with `{"game.fog": 0}` and play the same scripted game. At which tick does it first differ from the game with fog? Compare the digests.
2. In `rift_world.hpp`, find the function that says how much damage a tower takes when no enemy minion is near. What does the lane's version answer, and why?
3. In Python, take a snapshot at 8:20, restore it twice, and send the jungler to two different camps. After how many seconds can the enemy team know which one it was?
