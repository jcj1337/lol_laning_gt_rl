# First macro decisions on the full map

Status: run on 2026-12-29, three times. The first run used mechanics version 1 of the full map (commit `fed989d`). An independent review then corrected several rules (D-157), and everything was played again. Mechanics version 3 (D-159 to D-161) was the reason for the third run, without the whole games of section 6. **All numbers here come from the second run, mechanics version 2, unless a sentence names another. Section 5.1 says what the third changed.** The record of the second is in git at the tag `milestone/full-map`, and the files in `results` are those of the third, except for the whole games. Every situation, alternative and expectation was committed before the first value was computed. No training. **It supports no research claim, and nothing here is advice about League of Legends.** All players are scripts that we wrote.

**The answer in short.**

- **The method carries over to ten champions.** Fourteen situations, their alternatives, four ways to play on and 24 variants give 5,184 branches of eight minutes. They take 7 to 13 minutes on this PC.
- **No sure answer ever became another sure answer, but many answers are not sure for long.** The best alternative after five minutes is the same in 53 of 56 cells of the first two runs, and in 43 of 56 of the second and third. Of the 33 sure answers of the second run, 22 were sure again in the third, 7 became close, and 4 went to another alternative that is not sure.
- **Our intuition was a poor guide.** Eight of the fourteen expectations that we wrote down were wrong under every way of playing on, and two held only under some. The usual advice was best in four situations.
- **In ten of fourteen the same alternative is best for every way of playing on, five minutes after the decision.** In three it passes our test of "sure" in all four ways, and one of those twelve cells failed a second look (section 5). At lane level, in F0, no answer was stable across policies.
- **Leaving lanes is expensive here.** A team that sends four champions to a dragon gives up about 1,100 gold and XP.
- **A lead in gold and XP was not visibly a better chance to win.** The side with those 1,200 more won 2 points more often in 720 pairs of whole games, with an interval of 5. No score that we have counts a dragon, and leads of this size say little about the winner of these games.
- **One result is partly an artefact of the scripts.** Section 5 shows how we found it and what is left when the enemy reacts.

## 1. The question

The advisor of the project's aim compares alternatives at one moment. We asked whether that works for decisions about the map, and whether a short list of well-known ideas already separates good from bad: push before an objective, answer a roam, go home in time, trade one side for the other.

We gave each decision two circumstances. In one the usual advice should hold, and in the other it should fail.

## 2. The method

**A situation is a recipe.** `v2/studies/rift_macro/situations.py` plays a quiet game to 8:20 and then sets places, HP, waves, camps and the dragon with the sandbox tools. Each has 24 variants, in which the champions stood elsewhere at 1:40 and stand up to 150 units elsewhere now.

**An alternative is a list of jobs for some champions,** such as "push the bottom lane for 35 s, then clear the dragon". The scripted hand carries it out. When the list ends, the champion plays on like the others.

**All branches begin with the same bytes.** Only the alternative and the policy differ. Four policies play on:

| Policy | We | They |
|---|---|---|
| Script | the script | the script |
| Quiet | farm, and take no objective | the same |
| Only we act | the script | quiet |
| Only they act | quiet | the script |

**The value** is the change of our team's lead in gold + 0.42 XP over theirs. XP counts at the price at which both are earned. We read it after 1, 2, 3, 5 and 8 minutes, and also in gold, in the territory score and with OpenAI Five's weights.

**An answer is sure** when the best alternative is ahead of the second by more than the 95% interval of the difference and by more than 100 gold. The 100 is `assumed`. It is five melee minions for five players. The best and the second are picked from the same variants that measure the distance between them. This makes "sure" a little too easy, and more so where many alternatives are close.

## 3. The values

The table shows the value after five minutes. "Sure in" counts the policies in which the best is surely best. The loss of the advice is its distance to the best, over the four policies.

| Situation | Usual advice | We expected | Best | Sure in | The advice loses |
|---|---|---|---|---:|---:|
| Ten extra enemy minions at our middle tower | the wave | the wave | **the wave** | 4 of 4 | 0 |
| The waves meet in the middle | the wave | the raptors | **the wave** | 3 | 0 |
| 45% HP, dragon in 75 s | go home first | go home first | **go home and leave the dragon** | 4 | 1,690 to 1,970 |
| 45% HP, dragon in 20 s | go home first | leave it | **go home and leave the dragon** | 2 | 320 to 620 |
| Dragon in 60 s | push, then go | push, then go | **leave it** | 3 | 400 to 1,600 |
| Dragon is there, four enemies on the way | push, then go | go at once | leave it, or push, then go | 1 | 0 to 640 |
| Enemies at the dragon, four of us near | fight for it | fight for it | **fight for it** (section 5) | 4 | 0 |
| The same, two of us at home | fight for it | take the grubs | **fight for it** (section 5) | 3 | 0 |
| Their bottom lane stands at our tower | roam there | roam there | **farm the middle** | 1 | 110 to 530 |
| Their bottom lane at its own tower, their wave at our middle tower | roam there | farm the middle | farm or push the middle | 0 | 360 to 1,040 |
| Their mid roams, our wave is ahead | follow | push, bottom steps back | depends on the policy | 1 | 250 to 380 |
| Their mid roams, their wave is ahead | follow | follow | depends on the policy | 2 | 350 to 850 |
| Their jungler is far away | own camps | invade | **invade** | 2 | 70 to 660 |
| Their jungler is near | own camps | own camps | **invade** | 3 | 320 to 620 |

**Bold** means that the same alternative is best under all four policies. "Sure in 1" beside "farm the middle" says that it is not surely better than pushing the middle.

**Is staying in the middle better than the roam?** Farming is ahead of the roam in all eight cells, by 110 to 1,020. The interval of the difference excludes zero in six of them. The two exceptions are 111 ± 524 (their bottom lane at our tower, only they act) and 363 ± 521 (the other circumstance, only we act).

**What differs from the first run.** Invading a far jungler was best in three of four policies and is now best in all. Farming the middle was best in all four and now shares the place with pushing the middle, by less than 80 gold. The largest change of a single loss is about 350.

The other scores choose the same best alternative in 94% of the cells (793 of 840, over policies, horizons and scores). That is less comforting than it sounds. They all count mostly gold and XP, and **none of them has an entry for a dragon.** If a point of XP counts 1.5 gold and not 0.42, the best alternative changes in 2 of 56 cells, and in both it was ahead by less than 50.

## 4. What we take from it

**The horizon matters less than expected.** In five of the fourteen situations the best alternative is the same under every policy and at every horizon from one to eight minutes. Under no policy does an answer that is sure at one horizon become another sure answer at a later one.

**The policy that plays on still decides close questions.** When their mid roams and their wave is ahead, the script is sure of one answer and quiet play of another. This is the same limit as in F0. An advisor has to say "against this kind of opponent".

**Leaving a lane costs an income, and the dragon pays little.** In quiet play a champion earns 210 to 310 gold and XP a minute at this time of the game, so four of them earn about 1,100. The dragon pays 75 gold, and 160 XP at its lowest level. Going at once means leaving the lanes for more than a minute. This accounts for most of the gap by its size. We did not take the gap apart.

**Following a roam was never the best answer, under no policy and at no horizon.** Neither was starting one. The likely reason is that the one who follows arrives later than the one who left, and loses the wave as well. We did not test it.

**Invading paid even with their jungler beside the camps.** Our scripts do not answer an invasion as a team, so nobody comes to help him. We therefore read this as a gap of the scripts and not as a fact about the map.

## 5. A result that is partly an artefact

"Fight for it" was the best answer even with two of our four at home. We had expected the opposite, so we watched it before we believed it.

The two who are near stand at the edge of the dragon's pit and throw the Orb at four enemies who are busy with it. The four do not turn on them. **They cannot, under any policy: our recipe orders them to take the dragon,** and an order goes before what a policy would do. So the value answers a narrower question than its name says. It is the value of shooting at four players who ignore it.

So we played both situations again with one change (`turn.py`, 48 variants, the expectation written before). Two of the four leave the dragon for 40 s and hunt the two who are near. The table shows how far "fight for it" is ahead of the best other answer, after five minutes.

| Who plays on | Four near, enemy as before | Four near, two of them turn | Two near, enemy as before | Two near, two of them turn |
|---|---:|---:|---:|---:|
| Script | +313 ± 374 | −124 ± 501 | +457 ± 440 | −113 ± 434 |
| Quiet | +1,137 ± 320 | +909 ± 411 | +1,601 ± 414 | +775 ± 366 |
| Only we act | +725 ± 337 | +360 ± 395 | +948 ± 377 | +54 ± 446 |
| Only they act | +1,178 ± 302 | +817 ± 522 | +1,222 ± 370 | +616 ± 394 |

**When two of them turn, the lead of fighting can no longer be shown under the script,** in either situation. It stays when we farm afterwards. The lead is smaller in all eight pairs of cells, by 230 to 890. The intervals of these drops are about ± 600, because each is a difference of two uncertain leads. So the direction is clear and the size is not. We had expected the lead to go with two at home, which it did, and to stay with four near, which it did not.

**The table also corrects section 3.** There, 24 variants called fighting surely best with four near and the script on both sides. Here, 48 variants of the same comparison give 313 ± 374, which is not sure. This is the weakness of "sure" that section 2 names.

**A value belongs to the players who play on, and also to what the recipe orders the enemy to do.** A learner that trains against such an enemy will find the same hole first. This is one reason why we recommend several opponents in the curriculum.

### 5.1 The same study under mechanics version 3

New items, a faster jungler and corrected gold for shared kills change the income on the map, so we played all situations again. The starts, alternatives and expectations are the same.

| | Version 2 | Version 3 |
|---|---:|---:|
| The same best alternative as in the other run | 43 of 56 cells | |
| Cells with a sure answer | 33 | 26 |
| Situations with one best answer for all four policies | 10 | 9 |
| Situations in which the usual advice is best under all four | 4 | the same 4 |
| Expectations wrong under every policy | 8 of 14 | 6 of 14 |

**What stayed, sure under every policy:** clear a wave of ten at our own tower. With 45% HP and a dragon in 75 s, go home and leave it (ahead of going home first by 1,520 to 1,690). Fight for a dragon when four of us are near and the enemy does not turn. *New among the sure ones:* leave a dragon that comes in 60 s when the other choice sends four champions there (ahead of pushing first by 910 to 1,660).

**What moved.** All thirteen cells that changed were close, or are close now.

- With the dragon already there, "push, then go" is best in three of four policies, where it was one. It is sure in one of them.
- "Go to the bottom" is the best answer to an overextended enemy for the first time, under one policy and by 118 ± 487. So the sentence of section 4 that starting a roam was never best no longer holds. *Following* one is still never best, under no policy and at no horizon.
- With their jungler near, "own camps" is now best in one policy, by 78 ± 390.

**The fight whose enemies turn** (48 variants, how far fighting is ahead of the best other answer):

| Who plays on | Four near, enemy as before | Four near, two of them turn | Two near, enemy as before | Two near, two of them turn |
|---|---:|---:|---:|---:|
| Script | +800 ± 356 | −20 ± 398 | +542 ± 320 | +46 ± 440 |
| Quiet | +1,171 ± 356 | +205 ± 403 | +1,033 ± 293 | +692 ± 410 |
| Only we act | +859 ± 326 | +86 ± 365 | +743 ± 255 | +57 ± 442 |
| Only they act | +1,239 ± 345 | +179 ± 465 | +1,234 ± 302 | +663 ± 452 |

The finding of section 5 is stronger here. With four near, fighting is clearly better under every policy while the enemy ignores us, and under none when two of them turn.

**What it says about the method.** A change of the rules that nobody aimed at these questions moved a quarter of the answers. *An answer that is not sure should be reported as "close" and not as the best one.*

## 6. The same decisions, judged by the winner

*Mechanics version 2. These whole games were not played again.*

Two of the decisions are about a dragon, and no score has an entry for it. So we played them to the end of the game, with the script on both sides.

**Go to the dragon, or leave it?** Expected before the run: a difference of less than five points. 720 variants of each, and 240 of the third alternative.

| Dragon in 60 s | Games | Won | Gold and XP after 5 min | Dragons ahead |
|---|---:|---:|---:|---:|
| Go at once | 720 | 45.6% | −880 | +0.92 |
| Leave it | 720 | 47.7% | +350 | −0.44 |
| Push, then go | 240 | 43.8% | −1,150 | +0.57 |

Leaving it is ahead by 2.2 points with an interval of 5.0. It also gives a lead of 1,230 ± 90 gold and XP after five minutes and 1,460 ± 160 after ten. **The lead is clear, and an advantage in wins is not visible.** Two explanations fit, and we cannot tell them apart:

1. *The dragon is worth about as much as the lead.*
2. *An early lead hardly matters in these games.* They last another 40 minutes. Over all 1,440 games, the chance that the later winner had the larger lead is 0.52 five minutes after the decision and 0.56 after ten, with errors of 0.015. 0.50 is a coin.

The second is measured, so it explains at least a part. As long as it holds, wins between these scripts cannot tell us what a dragon is worth.

*What the first version of the rules gave.* Its first run of 240 pairs had going at once ahead by 9 points with an interval of 9, against the lead and against our expectation. We repeated that pair with 480 new variants, and the nine points were gone (−0.7 ± 6.0). Over those 720 pairs it was +2.6 ± 5.0, and here it is −2.2 ± 5.0.

**Contest the dragon, or give it up for something else?** 240 variants of each. Expected before the run: the grubs win least often, ten points or more behind the fight.

| Four enemies at the dragon, four of us near | Won | Behind the fight | Gold and XP after 5 min |
|---|---:|---:|---:|
| Fight for it | 56% | | +1,130 |
| Farm | 47% | 9.0 ± 8.5 | +300 |
| Take the grubs | 46% | 9.8 ± 8.9 | −110 |
| Push the lanes | 45% | 11.0 ± 8.6 | −490 |

Here the winner and the score agree, and the fight also wins the dragon. The expectation held in its size and not in its order, since the three others are level. This is the situation of section 5, in which the enemies do not turn around, so the nine to eleven points are partly an artefact as well.

**The lesson for the method.** 720 pairs of whole games give an interval of five points and take this PC 15 to 20 minutes. To find a real difference of five points with a chance of 80% takes about 1,500 pairs. A value after some minutes needs far fewer branches, and it answers a different question. For decisions about objectives we recommend both, and scripts that can turn a lead into a win first.

## 7. What this does not say

- It says nothing about real games. The champions share one kit, the item lists ended at 4,650 and 7,050 gold until version 3, and no part was compared with real play.
- 14 situations with 4 policies and 5 horizons are many comparisons. A single sure cell can be luck. A row that is sure four times is stronger evidence, inside this simulator, and even there one cell did not hold with more variants (section 5).
- The second and third runs are no independent repetitions. They have the same situations and variants under slightly different rules. They show which answers hang on those rules.
- All situations begin at 8:20. A dragon late in the game, with a soul at stake, is another question.
- Both sides use the same script. The styles of D-162 exist since version 3 and were not used here, so "stable" means "stable for these four mixtures".
- Wards and uncertainty are not studied. In the two jungle situations our alternatives do not depend on what the team knows about their jungler.

## 8. How to repeat it

From `v2/`, with the environment of `v2/env.sh`:

```bash
"$LANESIM_PY" studies/rift_macro/run.py                 # every branch and the values, about 13 minutes
"$LANESIM_PY" studies/rift_macro/tables.py              # the table and the counts of sections 3 and 4
"$LANESIM_PY" studies/rift_macro/run.py --read --at 480 # another horizon, from the saved values
"$LANESIM_PY" studies/rift_macro/turn.py                # section 5 with an enemy who turns, about five minutes
"$LANESIM_PY" studies/rift_macro/outcomes.py            # whole games, about 20 minutes
"$LANESIM_PY" studies/rift_macro/outcomes.py --again    # 480 more pairs of one decision, about 9 minutes
"$LANESIM_PY" studies/rift_macro/outcomes.py --both     # the first table of section 6, over both
```

Summaries are in `v2/studies/rift_macro/results`. Two of the situations are in the viewer's library.
