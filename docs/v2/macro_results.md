# First macro decisions on the full map

Status: run on 2026-12-29. Every situation, alternative and expectation was committed before a value was computed. No training. **It supports no research claim, and nothing here is advice about League of Legends.** All players are scripts that we wrote.

**The answer in short.**

- **The method carries over to ten champions.** Fourteen situations, their alternatives, four ways to play on and 24 variants gave 5,184 branches of eight minutes. They took 13 minutes on this PC.
- **Our intuition was a poor guide.** Eight of the fourteen expectations that we wrote down were wrong, and two held only for some ways of playing on. The usual advice was best in four situations and lost between 180 and 1,880 gold and XP in most of the others.
- **In ten of fourteen the same alternative is best for every way of playing on and at every horizon from one to eight minutes.** In five it is surely best in all four ways. At lane level, in F0, no answer was stable across policies.
- **Leaving lanes is expensive here.** A team that sends four champions to a dragon gives up about 1,200 gold and XP.
- **A lead in gold and XP was not the same as winning.** Those 1,200 did not make a side win more often in 720 pairs of whole games. No score that we have counts a dragon.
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

**An answer is sure** when the best alternative is ahead of the second by more than the 95% interval of the difference and by more than 100 gold. The 100 is `assumed`. It is five melee minions for five players.

## 3. The values

The table shows the value after five minutes. "Sure in" counts the policies in which the best is surely best. The loss of the advice is its distance to the best, over the four policies.

| Situation | Usual advice | We expected | Best | Sure in | The advice loses |
|---|---|---|---|---:|---:|
| Ten extra enemy minions at our middle tower | the wave | the wave | **the wave** | 4 of 4 | 0 |
| The waves meet in the middle | the wave | the raptors | **the wave** | 3 | 0 |
| 45% HP, dragon in 75 s | go home first | go home first | **go home and leave the dragon** | 4 | 1,540 to 1,880 |
| 45% HP, dragon in 20 s | go home first | leave it | **go home and leave the dragon** | 2 | 280 to 540 |
| Dragon in 60 s | push, then go | push, then go | **leave it** | 3 | 360 to 1,280 |
| Dragon is there, four enemies on the way | push, then go | go at once | leave it, or too small | 1 | 0 to 650 |
| Enemies at the dragon, four of us near | fight for it | fight for it | **fight for it** (section 5) | 4 | 0 |
| The same, two of us at home | fight for it | take the grubs | **fight for it** (section 5) | 4 | 0 |
| Their bottom lane stands at our tower | roam there | roam there | **farm the middle** | 1 | 360 to 650 |
| Their bottom lane at its own tower, their wave at our middle tower | roam there | farm the middle | **farm the middle** | 0 | 450 to 910 |
| Their mid roams, our wave is ahead | follow | push, bottom steps back | depends on the policy | 1 | 180 to 580 |
| Their mid roams, their wave is ahead | follow | follow | depends on the policy | 2 | 560 to 830 |
| Their jungler is far away | own camps | invade | depends on the policy | 2 | 0 to 740 |
| Their jungler is near | own camps | own camps | **invade** | 4 | 470 to 950 |

**Bold** means that the same alternative is best under all four policies. "Sure in 1" beside "farm the middle" says that it is not surely better than pushing the middle. That it beats the roam is clear in both circumstances.

The other scores choose the same best alternative in 94% of the cells (790 of 840, over policies, horizons and scores). That is less comforting than it sounds. They all count mostly gold and XP, and **none of them has an entry for a dragon.**

## 4. What we take from it

**The horizon matters less than expected.** Under no policy does an answer that is sure at one horizon become another sure answer at a later one.

**The policy that plays on still decides close questions.** Answering a roam and invading when nobody is near change their best alternative with the policy. This is the same limit as in F0. An advisor has to say "against this kind of opponent".

**Leaving a lane costs an income, and the dragon pays little.** In quiet play a champion earns 200 to 330 gold and XP a minute at this time of the game, so four of them earn about 1,100. The dragon pays 75 gold, and 160 XP at its lowest level. Going at once means leaving the lanes for more than a minute. This accounts for most of the gap by its size. We did not take the gap apart.

**Following a roam was the last or nearly the last answer.** The likely reason is that the one who follows arrives later than the one who left, and loses the wave as well. We did not test it.

**Invading paid even with their jungler beside the camps.** Our scripts do not answer an invasion as a team, so nobody comes to help him. We therefore read this as a gap of the scripts and not as a fact about the map.

## 5. A result that is partly an artefact

"Fight for it" was the best answer even with two of our four at home. We had expected the opposite, so we watched it before we believed it.

The two who are near stand at the edge of the dragon's pit and throw the Orb at four enemies who are busy with it. The enemy script neither chases them nor turns around in time. The dragon itself costs the four only about 5% of their HP.

So we played both situations again with one change (`turn.py`, 48 variants, the expectation written before). Two of the four leave the dragon for 40 s and hunt the two who are near. The table shows how far "fight for it" is ahead of the best other answer, after five minutes.

| Who plays on | Four near, enemy as before | Four near, two of them turn | Two near, enemy as before | Two near, two of them turn |
|---|---:|---:|---:|---:|
| Script | +445 ± 340 | −87 ± 504 | +580 ± 418 | −106 ± 428 |
| Quiet | +1,108 ± 332 | +1,007 ± 432 | +1,472 ± 370 | +784 ± 332 |
| Only we act | +796 ± 298 | +313 ± 420 | +1,074 ± 332 | +61 ± 408 |
| Only they act | +1,235 ± 291 | +906 ± 519 | +1,327 ± 377 | +572 ± 390 |

When we play on by script, the lead of fighting is gone in both situations. When we farm afterwards, it stays. We had expected it to go with two at home and to stay with four near.

**A value belongs to the players who play on, and one better answer of the enemy took 500 to 700 gold and XP from it when both teams played on by script.** A learner that trains against these scripts will find the same hole first. This is one reason why we recommend several opponents in the curriculum.

## 6. The same decisions, judged by the winner

Two of the decisions are about a dragon, and no score has an entry for it. So we played them to the end of the game, with the script on both sides. Expected before the run: the share of wins follows the lead in gold and XP.

**First run, 240 variants of each.**

| Dragon in 60 s | Won | Gold and XP after 5 min | Dragons ahead |
|---|---:|---:|---:|
| Go at once | 47% | −907 | +0.92 |
| Push, then go | 43% | −1,116 | +0.60 |
| Leave it | 38% | +324 | −0.44 |

Leaving it was 9 points behind going at once, with an interval of 9. That contradicted the lead of 1,200 and our expectation. It was also the most striking of five comparisons, and the most striking of several is often luck. So we repeated this pair alone with 480 new variants, and kept the two results apart.

**Second run.** Go at once 46%, leave it 47%. **The nine points were gone.** Over all 720 pairs, going at once is ahead by 2.6 points with an interval of 5.0.

What remains is this. Leaving the dragon gives a lead of 1,230 ± 90 gold and XP after five minutes and of 1,460 ± 160 after ten. That lead buys no visible advantage in wins. Two explanations fit, and we cannot tell them apart:

1. *The dragon is worth about as much as the lead.* The small win model of [rewards.md](rewards.md) gives 1.3 dragons and 1,200 gold and XP nearly the same weight, some five points of win chance each.
2. *An early lead fades.* These games last another 40 minutes, and all items are bought after about 20. In the second run the lead after five minutes did not predict the winner at all (0.48, and 0.50 is a coin).

**The other decision, once only.** Fighting for the dragon won 54% of the games, farming 51%, pushing the lanes 46%, the grubs 40%. The grubs are 15 points behind with an interval of 8. We have not repeated it, and it contains the artefact of section 5.

**The lesson for the method.** To see five points of win chance between two alternatives, we need some 720 pairs of whole games. Those 1,440 games took this PC about 15 minutes. A value after some minutes needs far fewer branches, and it answers a different question. For decisions about objectives we recommend both.

## 7. What this does not say

- It says nothing about real games. The champions share one kit, an item list ends at 7,300 gold, and no part was compared with real play.
- 14 situations with 4 policies and 5 horizons are many comparisons. A single star in the table can be luck. Rows with four stars are not, inside this simulator.
- All situations begin at 8:20. A dragon late in the game, with a soul at stake, is another question.
- Both sides use the same script. A second script that defends and chases is needed before "stable" means more than "stable for these four mixtures".
- Wards and uncertainty are not studied. In the two jungle situations our alternatives do not depend on what the team knows about their jungler.

## 8. How to repeat it

From `v2/`, with the environment of `v2/env.sh`:

```bash
"$LANESIM_PY" studies/rift_macro/run.py                 # every branch and the table, about 13 minutes
"$LANESIM_PY" studies/rift_macro/run.py --read --at 480 # another horizon, from the saved values
"$LANESIM_PY" studies/rift_macro/turn.py                # section 5 with an enemy who turns, about five minutes
"$LANESIM_PY" studies/rift_macro/outcomes.py            # whole games, about 20 minutes
"$LANESIM_PY" studies/rift_macro/outcomes.py --again    # the second run, about 9 minutes
```

Summaries are in `v2/studies/rift_macro/results`. Two of the situations are in the viewer's library.
