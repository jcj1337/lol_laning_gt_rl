# SEV1: how one moment is played on in many ways

This page explains the Python of `v2/studies/sev1` and the statistics behind it. It assumes [mc1_mc2.md](mc1_mc2.md) sections 7 and 8, on noisy scenes and on dice that a branch must not know. The results are in [sev1.md](../sev1.md), and the decisions are D-177 to D-183. SEV1 has no new C++.

## 1. An experiment is data

`playout.py` can branch any game. It knows nothing about dragons or roams. A study hands it a `Scenario`:

```python
SCENARIO = Scenario("skirmish", 4, m.OUR_MID, (2.7, 3.2), CIRCUMSTANCES, arrange, others, PLANS,
                    site=lambda setup, scene: setup.camps[SCUTTLER], key=lambda scene: 12, reference="stay")
```

In words: *our mid decides, between minute 2.7 and 3.2. These things differ between scenes. This function sets them. This one tells the other seats what to do. These are the plans.* The five experiments differ only in these parts.

A plan is a list of steps for each seat:

```python
def rotate_now(setup, scene):
    return {m.OUR_MID: [Step(m.contest(SCUTTLER), 40.0, over), Step(farm(MID), 40.0)]}
```

`m.contest(SCUTTLER)` is a **rule**, a function that names a job each second from what is there. `40.0` is the longest it lasts, and `over` is a test that ends it sooner. Many choices of the game are such rules. "Take the scuttler" is no plan until somebody says what happens when two enemies stand there.

**The order replaces the script, and that has a price.** The script goes home when a champion has less than 32% HP. An order does not know that rule. Our first plans let champions farm on with a tenth of their HP, and long plans looked worse than they are. The rule now lives in `Leader.rests` too. *When you switch off a part of a system, list what else it did.*

## 2. Why everything is drawn at once

Suppose we want to know what a hurt enemy jungler is worth to a mid laner who goes to the scuttler. We could play 500 scenes that are alike except for its HP. Then we know the answer for that one kind of scene.

We draw all eight circumstances by chance instead, each by itself. Half of the 3,000 scenes have a hurt jungler. In both halves the waves, the strengths and the answers of the enemy mid are mixed alike, so they cancel:

| Their jungler has | Scenes | Going now gains on staying |
|---|---:|---:|
| 50% HP | 1,501 | +66 gold |
| 90% HP | 1,499 | −77 gold |
| Difference | | **+143 ±67** |

The same 3,000 scenes answer the same question for the other seven circumstances. Every scene is used eight times. This is called a **factorial design**.

*What it cannot do:* tell how three things together turn a decision. 3,000 scenes hold too few of each kind.

## 3. Comparing in pairs

A team's gold after five minutes spreads by about 800 between games. Most of that has nothing to do with the plan. So each scene is played once for every plan **with the same dice**, and we look at the difference.

How much this helps depends on how long the games stay alike. After five minutes of ten reacting scripts not much of it is left. Pairing never hurts and costs nothing, because the plan is not an argument of the function that makes the dice (`future`).

## 4. What counts as one observation

3,000 scenes come from 256 scripted games. Twelve scenes from one game share its levels, items and dead towers. If that game is odd, all twelve are.

`estimate` therefore adds up the deviations **of each game** and squares the sums. An example with four scenes from two games, and leads of 100, 120, −90 and −110:

- Taken as four scenes: the mean is 5, and the standard error is about 61.
- Taken as two games: the sums of the deviations are 210 and −210. The standard error is 105.

The second is right if the scenes of a game are alike. In our books the difference is small, 0 to 11%, and it is reported as *scenes that count for one*.

## 5. Looking three times

The confirming books are looked at after 1,000, 2,000 and 3,000 scenes and end early when everything is decided. Whoever looks three times has three chances to be fooled. With the usual 1.96 standard errors at each look, luck alone would give a verdict in about 11% of all cases, not 5%.

Pocock's answer is a wider interval at every look, 2.289 standard errors for three. We tested it on made-up data: 4.6% false verdicts.

*And the claims that the first book suggested?* A book cannot confirm what it suggested. Of 1,600 scenes and dozens of numbers, some look good by luck. Two claims that were written before looked right in the first book and are gone in the second (S1 and I5 in the report).

## 6. What a plan must not know

The program sees the whole game, and the champion does not. It is easy to write a plan that cheats without noticing. Three that we wrote and had to repair:

| The plan said | What it gave away | Now |
|---|---|---|
| "Clear the camp until it is empty" | An invader turned round halfway, because it knew that the camp was gone | `found_empty`: only somebody who stands there can tell |
| "Hunt the weaker one of the two" | The true place of an enemy who had left the lane | `Lookout`: who is in sight, or was in the last 10 s |
| "Our team saw nothing of their jungler" | The scene had moved it, and an old sighting named the false place | Moments in which our team saw it lately are left out |

`test_our_rules_do_not_react_to_enemies_that_nobody_sees` moves unseen enemies around and asks whether our orders change.

## 7. The scene or the dice

Suppose a plan leads by 500 gold in one scene and by −400 in another. Is the plan good in the first kind of scene, or was it lucky? One game for each cannot say.

The deep books play 80 scenes in 32 futures each. Two numbers come out (`parts_of`):

- **The spread by the dice:** how far the 32 leads of one scene lie apart.
- **The spread by the scene:** how far the 80 averages lie apart, less what 32 dice still leave in an average.

If dice spread the lead by 1,000, an average of 32 still moves by 1,000 / √32 = 177. If the 80 averages spread by 177 as well, the scenes do not differ at all. Only what goes beyond that is worth looking at a scene for.

In SEV1 the dice spread a lead in gold by 514 to 928, and the scenes by 121 to 351. The largest share of the scene is 39%, for the XP of an invasion.

*The same books show risk, and one can read it wrongly.* Take the worst tenth of a whole book of 3,000 scenes. Conceding a dragon looks 373 gold better there. But 83% of that tenth are scenes in which chance had drawn a weaker team for us. The tenth sorted the scenes and not the luck. `risk` takes the worst tenth **of each scene's 32 futures** and averages that over the scenes.

This is the check that [mc1_mc2_more.md](../mc1_mc2_more.md) §9 asked for before the next learner. **A learner can only learn from the scene.** The dice are noise to it.

## 8. A price instead of a sum

Conceding a dragon gains gold and loses a dragon. To say which is better, one has to know what a dragon is worth. We do not know it well.

So we turn the question round. *How much would a dragon have to be worth, for both choices to be equal?*

> price = gold gained by conceding / dragons given up

If conceding gains 390 gold and gives up 1.2 dragons, ours that we do not get and theirs that they do, the price is 325. Whoever believes that a dragon is worth more contests it. Nobody has to agree with our 1,298 to use the table.

*Our first version left something out.* Conceding gains XP as well, about as many points as gold. A price in gold alone is then too low for everybody who thinks that XP is worth something. The table now has a second price that counts a point of XP as a point of gold. For a weaker team that doubles it, and one conclusion had to go.

## 9. Taking one cause away

A roam did not pay, and we thought we knew why: nobody can hold a target that walks home. *A plausible cause is still a guess.* The test is to take away that cause and nothing else, and to look whether the result moves.

```python
now.game.step([RiftCommand(RiftTag.PLACE_CHAMPION, held // 5, held % 5, x=x, y=y)])
```

The engine has no stun, and we did not add one. `roam_and_hold` uses the sandbox's own command to put the target back on its spot, for two seconds, once. The rules, the scripts and every other plan stay as they were, and no later study can meet this by accident.

*The guess was mostly wrong.* The hold gave back 45 of the 290 gold that a roam loses. We had stopped asking too early. `chase.py` follows 400 roams second by second and shows that our mid laner comes near enough to attack in 36% of them, so the hold could seldom begin. Then we asked the question from the other end: `roam_for_a_sure_kill` hands the kill over. If even that hardly pays, the way is too dear, and help with one kill cannot repair it.

`honest` does the same for the scuttler. There the enemy went on for up to 50 s after ours had turned round. Now it turns round too.

Two things to watch with such tests. **Say what should happen before you play it,** also when you expect a claim to fail. And **compare with the same kind of scenes:** the honest enemy answers 0 to 10 s after us, and the large book also had scenes in which it never comes.

## 10. Check yourself

1. Why does every plan of a scene get the same future, and why must that future not be the one of the scripted game?
2. A book has 4,000 scenes from 40 games. Is that as good as 4,000 scenes from 400 games?
3. An interval reaches from −30 to +60 gold. Is the effect negligible? What if it reached from −30 to +300?
4. The rule that sees everything gains 15 gold more than the rule of the player. What does that say about scouting?
5. In the interventions of section 9, why would it be wrong to give every champion a stun and play all five books again?
6. In the invading experiment the enemy jungler's way was first drawn apart from its place. Why could tracking not pay there, whatever we measured?

## 11. Exercises

Run these from the repository root after `source v2/env.sh`. None of them counts against the compute limit.

1. Watch a roam fail: `"$LANESIM_PY" v2/studies/sev1/look.py roam --set "targets=at our tower" their_bot_health=0.4 --plan "roam now" --number 9 --every 4 --until 48 --seats 2 3 8 9`. With how much HP do the targets get home?
2. Read a book again with other margins: change `SMALL["gold"]` in `reading.py` to 50 and run `study.py read recall --book confirm`. Which verdicts change? Put it back.
3. Add a plan to `skirmish.py` that goes to the scuttler only when the scene says that their jungler is hurt. Which test tells you that you used something that the player cannot know? Why does the same plan with *our* jungler's HP pass?
4. Harder: write a new `Scenario` with one circumstance and two plans, and make `test_sev1.py` run on it by adding it to `scenarios.py`.

**Worth studying.** Factorial designs (Box, Hunter and Hunter, *Statistics for Experimenters*, chapter 5), because one book here answers eight questions. Cluster-robust errors (Cameron and Miller, *A Practitioner's Guide to Cluster-Robust Inference*), because scenes from one game are not independent. Group sequential tests (Jennison and Turnbull, chapter 2), because we look three times.
