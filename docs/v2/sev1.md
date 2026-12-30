# SEV1: does the simulator reward good macro decisions?

Status: done on 2026-12-29 on the branch `v2/mc1-mc2`, waiting for the owner's review. No training. Decisions D-177 to D-183, open questions O-94 to O-97. How the code and the statistics work is explained in [walkthroughs/sev1.md](walkthroughs/sev1.md).

## The answer in short

**Yes in part, and not yet well enough to train on in general.** We took five decisions that strong players think about, played each of them on in thousands of arranged scenes, and compared the plans in the same luck.

- **Decisions matter.** A roam from the middle at once costs the team 213 gold and 354 XP after five minutes. A detour before a recall costs 202 gold and 480 XP. One wave is about 125 gold.
- **What is best changes with the scene in some of them.** An invasion of the enemy's blue camp gains 122 gold when their jungler is at its raptors, and loses 98 when it is at its wolves. At the scuttler, coming close pays against a hurt enemy jungler and not against a healthy one. If a dragon were worth 400 gold, a weaker team should concede it and an equal or stronger one should contest it.
- **A player can use a little of it.** Staying out of an invasion when somebody has shown the enemy at its wolves gains 18 ±12 gold for each decision. Always knowing its camp would gain 31 ±19, a quarter of a wave.
- **Three things that strong players believe do not show here.** They believe that early priority in the middle helps to win a dragon. Here the share of dragons stays the same. They time a recall with care. Here the time makes little difference. They roam from the middle to win the bottom lane. Here a roam loses, even in its best case. The likely causes lie in the simulator and its scripts, and in part in our scenes and method (section 10).
- **A lead after five minutes does not have to bring wins.** Conceding a dragon that both teams want leads by 310 gold and 455 XP after five minutes. Played to the end, it won 4.0 ±3.6 points fewer games in a first book, and 1.9 ±3.0 fewer when we repeated it. So it brings no more wins that we can see, and probably fewer.

**What to repair first.** Leads fade. A team that is 4,800 gold and four levels ahead at minute 5 to 12 wins only 56% of the games. Whether the scripts or the rules are the reason is open. Until it is settled, a learner that is paid in gold and XP after five minutes would learn to give dragons away, for nothing at the end.

| Experiment | Best plan on average | Does the best plan change with the scene? | Can a player see why? | Fit for a learner? |
|---|---|---|---|---|
| 1. Priority before a dragon | farm and react, or concede if a dragon is cheap | concede or contest: yes, by team strength and the price of a dragon. When to shove: no | yes | after the reward is settled |
| 2. Recall timing | no difference that matters | a little, for reasons that we could not name | no | no |
| 3. Roaming | stay | no | nothing to see | no |
| 4. Scuttler | come close and go back | come close or stay: yes, by the enemy's answer and their jungler's HP | in part | after the enemy script can turn round |
| 5. Invasion | invade for XP, own jungle for gold | yes, by the place of the enemy jungler | where somebody shows it | **the best candidate, for a small gain** |

![What every plan gains or loses against the usual one](figures/sev1_leads.svg)

*How sure are we?* We wrote 63 claims before the books that decide them. Of the 40 that came from what strong players believe, 10 hold, 2 are contradicted, 12 effects are too small to matter and 16 stay open. Of the 23 that our own first look suggested, 20 hold on new scenes. After a correction for asking 63 questions, 27 still differ from zero, two of them against the claim (appendix A). 193.8 of 240 minutes of simulation were used.

## 1. What was asked

The owner asked on 2026-12-29 whether the full map gives players meaningful strategic reasons to do one thing and not another (D-177). Five decisions that a strong player would call important were to be tested as hypotheses: mid priority before a dragon, the time of a recall, a roam, numbers at the scuttler, and an invasion with knowledge of the enemy jungler. No learner was trained. The budget was 240 minutes of simulation.

Everything here is about **our simulator with our scripts**. All ten champions share one kit. Nobody can stun, slow or dash. Scripts play both teams, and nothing was compared with real games. A result says what pays here, and never what pays in League of Legends.

## 2. How a decision is valued

**A scene** is a real moment of a scripted game, minute 2.7 to 12, in which we change a few things: where people stand, HP, items, waves, camps. Everything else stays as the game had it. For each scene, chance draws every circumstance by itself. So the scenes of one book differ in many things at once, and the effect of each one can be read by averaging over the others.

**A plan** is a list of steps for our seats. The deciding champion follows it for 40 s to four minutes. The people it needs answer it, by orders that react to what they see. When the steps are over, the reactive script leads all ten for the rest of the time, the same after every plan.

**A future** is a set of new dice. All plans of a scene meet the same future, so plans are compared in pairs. No future is the one of the game that the scene came from, and no plan is chosen with a future that also judges it (D-176).

**What is known.** Every circumstance is marked with who can know it at the decision:

| Mark | Examples | View A, perfect state | View B, player |
|---|---|---|---|
| `player` | own HP, own gold, waves in sight, what the own team is about to do | yes | yes |
| `state` | where an unseen enemy stands, whether an enemy camp is there | yes | only what the team's observation holds |
| `orders` | when enemies will leave, which side the enemy jungler takes next | no | no |

A rule chooses a plan for each scene from what its view holds, and it is judged on scripted games that it was not fitted on. The rule adds up one number for each circumstance and one for each pair of circumstances. The gain over always playing the best single plan says whether *the best decision changes in a way that this view can see*. The difference of two views is the value of the information. A third view that also knows the orders gives an upper mark. *Because chance draws the hidden circumstances separately from what the player sees, the scenes that look the same to a player already hold every hidden state in its right share.* That is view B's sampling of hidden states.

**What is measured.** Team gold and XP, own gold and XP, minions, monsters, kills, structures, dragons, deaths, who stands near the place each second, how many enemies each team sees, wards, all at 30, 60, 90, 120, 180 and 300 s. We do not add them up. Gold that we take and gold that they lose are two columns. A dragon has a price only where we ask at which price a decision would turn. There we give two answers. One counts gold alone. The other counts a point of XP as a point of gold (*XP at par*), so 200 gold and 300 XP make 500.

**How to read ±.** 31 ±19 means that the true value most likely lies between 12 and 50 (95%). If the interval includes zero, we cannot tell the direction. The tables use this plain interval. A claim is judged by a wider one, because we looked at its book three times, and appendix A lists those.

**Verdicts.** Every claim was a sentence with a sign before its book was played.

- *Supported* or *contradicted*: the whole interval lies on one side of zero. We add *but small* when it also lies within the margin below.
- *Negligible*: the whole interval lies within the margin. That is evidence for a small effect.
- *Inconclusive*: neither. That is no evidence for anything.

The margins are 100 team gold, 150 team XP, 50 own gold and 0.05 dragons or deaths (`assumed`). One wave is about 125 gold.

**Three kinds of books.**

| Book | Scenes | For |
|---|---|---|
| Exploring | 1,600 for each experiment | Tests the 40 claims that were written before any value was computed, and suggests more |
| Confirming | up to 3,000 for each, from scripted games that no other book used | Tests the 40 claims again and the 23 that exploring suggested. Three looks, with an interval that is wider for it (2.289 standard errors and not 1.98, after Pocock) |
| Small books (section 8) | 80 to 1,600 | Ask why. Their 24 claims were committed before each book was played. |

On the 63 claims only the confirming books decide. Scenes from one scripted game are not independent, so every interval counts games.

**We did not use a model of the chance to win.** Leads in gold, XP, dragons and towers at minutes 5 to 18 say almost nothing about who wins a scripted game: 52.9% right on 384 recorded games, where a coin has 50%. So section 8.5 plays whole games for one decision instead.

## 3. Mid priority before a dragon

**The decision.** A dragon comes in 40 to 100 s. In three of four scenes our jungler and bottom lane go for it. The mid laner can shove at once and hold the river, shove close to the spawn, farm and react, or go home and come back. Or the whole team concedes the dragon and takes what is elsewhere.

| Plan, against farming and reacting | Team gold | Team XP | Own dragons | Their dragons | At the pit, median arrival |
|---|---:|---:|---:|---:|---|
| Shove now, hold the river | −56 ±31 | −164 ±36 | 0.00 ±0.02 | −0.01 ±0.02 | 87%, after 58 s |
| Shove later | −25 ±28 | −77 ±33 | 0.00 ±0.01 | −0.01 ±0.01 | 70%, after 72 s |
| Go home, come back | −13 ±31 | −175 ±37 | +0.02 ±0.01 | −0.02 ±0.01 | 72%, after 66 s |
| Concede | +218 ±33 | +201 ±39 | −0.45 ±0.02 | +0.43 ±0.02 | 8% |
| *Farm and react* | | | | | *62%, after 94 s* |

Who farms and reacts walks to the pit when the dragon appears, and not before.

**What we expected.** The later shove beats the earlier one in an even scene. Early priority pays when the enemies come early. A strong team can farm, and a weak one gains by conceding. Priority is worth most between equal teams.

**What happened.**

- **Priority wins no dragons that we can see.** When enemies contest, a mid laner who shoved at once is at the pit after 59 s, and one who farmed after 100 s. Yet their teams take the dragon equally often: 46% and 45% for a weaker team, 56% and 57% for an equal one, 71% and 71% for a stronger one. The exploring book had shown 0.13 dragons more for early priority. On new scenes it is 0.00 ±0.06. Two small books disagree (+0.12 ±0.06 in 43 contested scenes, −0.05 ±0.06 in 666), so an effect of a few hundredths is possible.
- **Going home early and being back in time may win a few.** It takes 0.08 ±0.06 dragons more in contested scenes. This does not stand after the correction for 63 claims.
- **It has a price.** The early shove loses 66 gold of minions and 164 XP.
- **When to shove, now or later, is not decided** (+59 ±127 gold in even scenes). Neither is whether early enemies change it (+49 ±91).
- **Conceding gains gold and XP for every team, and most for the weaker one.** It also gives dragons away. Against a contested dragon:

| Our team | Conceding gains, gold | XP | Dragons given up, ours and theirs | **Break-even price of a dragon,** gold alone | with a point of XP as a point of gold |
|---|---:|---:|---:|---:|---:|
| Two steps weaker (section 8.2) | +688 ±116 | +557 ±139 | 0.91 ±0.10 | **758 ±160** | **1,371 ±284** |
| One step weaker | +620 ±96 | +538 ±96 | 1.06 ±0.08 | **585 ±108** | **1,092 ±184** |
| Equal | +381 ±87 | +392 ±101 | 1.28 ±0.08 | **298 ±74** | **605 ±130** |
| One step stronger | +236 ±102 | +302 ±115 | 1.42 ±0.08 | **166 ±75** | **378 ±141** |
| Two steps stronger (section 8.2) | +218 ±119 | +123 ±117 | 1.61 ±0.08 | **136 ±75** | **212 ±132** |

A step is a level and 1,200 gold of items for four champions. Whoever believes that a dragon is worth more than the break-even price should contest it.

- **An equal or a stronger team should contest,** at every price that we have reason to believe. The lowest is 839, the lower end of what wins had told us (D-167).
- **For a weaker team it depends on the price and on what XP counts.** In gold alone a dragon of 839 is worth the fight for a team one step behind, and we cannot tell for one two steps behind. With XP at par it is not worth it for either, and at our assumed 1,298 a team two steps behind breaks about even.

![Break-even price of a dragon](figures/sev1_dragon_price.svg)

**Does the preferred plan change?** With the price of a dragon it does. At 0 gold the best single plan is to concede. At 400 conceding loses 133 ±37 gold against farming and reacting, and gains 68 ±64 when XP counts at par. From 839 on it loses under both counts. Going home is then ahead of farming by 41 ±50 gold at 1,298 and by 92 ±77 at 2,553, the upper end. When XP counts it is behind, by 135 ±73 and 83 ±95.

*Near the break-even price the scene matters most.* At 400 gold a player who chooses by the scene gains 40 ±24 gold on always playing the best single plan. At 1,298 it is −1 ±30.

With the circumstances the plan changes in two places that a player sees. **Whether the own team goes.** Conceding gains 306 ±41 gold and 353 ±51 XP when it goes. When it stays away, the dragon is mostly lost under every plan, and conceding costs 244 ±68 XP (gold −42 ±56). **How much HP the mid laner has.** Going home is worth +70 ±45 gold with half HP and −92 ±45 with nearly full HP. It also gains when the enemies come early (+112 ±64) and loses when they stay away (−95 ±43), which the player cannot know.

**Why is priority worth so little?** Three likely causes. None of them was tested by itself.

1. *Being first gives little to do.* When the dragon appears, the early mid laner's team has 0.29 ±0.06 champions more at the pit. It sees 0.18 ±0.03 enemies more, and 0.33 ±0.03 fewer of ours are seen. The scripts do count who is near and in sight when they decide to fight or to leave. But they have no rule that holds ground, or that sets up a fight because they came first. No ability denies ground, and nothing slows whoever walks in late.
2. *The wave does not hold the enemy mid laner.* In our scenes its orders say whether it goes. Only one of three kinds of enemy clears its wave first. This is a limit of our design as much as of the simulator.
3. *A dragon fight is decided by strength.* After farming, a step of strength moves the share of dragons by 12 to 14 points. No plan of the mid laner moves it by more than 6.

**Can the player see it?** What the player knows is worth +18 ±14 gold and +54 ±17 XP over the best single plan. Most of the XP comes from one thing the player is told, whether the own team goes. Knowing where the enemy jungler is adds nothing (−8 ±8).

**Uncertain.** What a dragon is worth in wins (section 8.5). Whether an enemy who answers a wave would make priority matter.

## 4. Recall timing

**The decision.** Our wave has just crashed into the enemy's middle tower. The mid laner has 300 to 1,500 gold and 40 to 95% HP. It can go home, push another wave, stay until somebody threatens it, or walk to the bottom river before it goes home.

| Plan, against going home now | Gold after 60 s | 120 s | 300 s | XP after 300 s | Dies within 120 s |
|---|---:|---:|---:|---:|---:|
| Another wave | +19 ±6 | +31 ±18 | −9 ±28 | −71 ±35 | 8% |
| Until pressed | +31 ±6 | +26 ±19 | +10 ±28 | +16 ±35 | 6% |
| Visit the bottom | −101 ±5 | −124 ±20 | −202 ±28 | −480 ±33 | 7% |
| *Home now* | | | | | *6%* |

**What we expected.** Going home at once is good when there is gold to spend. A hurt enemy mid laner is a reason to stay. So is a purse just below the price of an item. Staying long costs more and more.

**What happened.** *Of eight claims in gold, four are negligible.* Going home at once, pushing another wave and staying until pressed lie within 30 gold of each other after five minutes. The short horizon misleads. Another wave leads by 31 gold after two minutes, and nothing is left after five.

- An enemy mid laner who has just gone home changes nothing we can use (−18 ±70 gold). Neither does a dragon in 75 s, in gold (+25 ±68). In XP a dragon makes going home better by 133 ±77.
- A hurt enemy mid laner had looked like a reason to stay in the exploring book (+303 XP). On new scenes it is not certain (+83 ±121).
- With 40% HP going home gains 97 ±77 gold more than with 95%. This one does not stand after the correction for 63 claims.
- 1,500 gold against 300 moves the lead of going home by 30 ±85. That does not say much alone, so we asked what it could be.

**Why is timing worth so little?** We think that an advantage earns slowly here. In the priority book, a mid laner with one more level and 1,200 gold more of items brings its team about 190 gold in five minutes. If that worth grows evenly with time, buying the same items 30 s sooner brings about 20 gold. No experiment of this size can see that. *Timing should matter more when a fight comes at a fixed time, with the item or without it.* With a dragon in 75 s we see that in XP and not in gold.

**The visit to the bottom river is the one clear mistake.** It loses 145 gold of minions and brings no more kills.

**Does the preferred plan change?** Not in a way that we could name. Choosing by our circumstances gains nothing for the player (−13 ±14 gold, +2 ±20 XP) or for somebody who sees everything (−18 ±15, 0 ±22). Playing every plan out in the scene itself gains 34 ±32 gold and 63 ±38 XP (section 8.4). So the scenes do differ a little. Our rules do not find by what. It may be missing from our list, or the luck may hide it.

**Uncertain.** An item counts here only through what it earns in five minutes. The scripts do count it when they judge a fight, but they have no plan that uses a new item, such as looking for one. Whether 190 gold for such a lead is close to real play is not known.

## 5. Roaming from mid

**The decision.** The enemy carry and support stand at our tower, in the middle or at theirs, with 40 or 90% HP. They leave after 15 s or stay. The mid laner shoves and goes, goes at once, stays, or steps out of sight and comes back.

| Plan, against staying | Team gold | Team XP | Enemies killed in 120 s | Of ours killed | Gold from minions and structures |
|---|---:|---:|---:|---:|---:|
| Shove, then roam | −121 ±24 | −158 ±26 | +0.05 | +0.08 | −100 |
| Roam now | −213 ±28 | −354 ±36 | +0.13 | +0.17 | −191 |
| Threaten | −103 ±21 | −143 ±27 | +0.01 | 0.00 | −83 |

**What we expected.** Shove first when there is time, and go at once when the targets are about to leave. Hurt targets and targets at our tower reward a roam. A mid laner who loses its lane gives up less. A losing team may want the higher risk.

**What happened.**

- **Shoving first beats going at once** when the targets have time, as expected (+73 ±46 gold).
- **No kind of scene rewards a roam.** The rule that sees everything stays in the lane in 99% of the scenes. Hurt targets make no difference (−1 ±64). Where we expected a roam to win, it loses 215 ±75 gold.
- **It is least bad when our wave stands at their tower** (−131 ±50 gold), and worst when theirs stands at ours (−302 ±44). The player sees that. It changes the size of the loss and not the choice.
- **The risk of a roam buys nothing.** Within one scene the team's gold spreads by 602 after a roam at once and by 584 after staying. The best tenth of a scene's futures ends 170 ±72 gold lower with the roam, and the worst tenth 252 ±81 lower. So a team that is behind has no reason to gamble on it.
- Whether a losing mid laner gives up less is open (+29 ±74).

**Why?** *Leaving the lane costs more than a kill brings, the kill seldom comes, and the roam loses the fights* (section 8.1).

- After a roam at once our team is 0.08 ±0.04 kills further behind than after staying, deaths counted. The mid laner itself dies 0.12 ±0.02 times more. Champions bring 27 ±19 gold less.
- In ordinary scenes our mid laner comes near enough to attack in 35% of the roams. When it gets close, after 17 s, a target has already turned for home with little HP in 40% of them.
- A roam at once costs two waves and 660 XP in the best case. With a kill that the study made sure of, it ends 51 ±47 gold ahead and 512 ±62 XP behind.

**Can the player see it, and is it worth learning?** There is nothing to choose. A learner would find "never roam". That is right here, and it is not how strong players play.

**Uncertain.** Whether the price of leaving the lane is right. The gold and XP of minions and kills are sourced values. How much a script loses when nobody holds its wave is not compared with real play.

## 6. Numbers at the scuttler

**The decision.** Minute three. Both junglers meet at the lower scuttler. Our mid laner can go now, finish the wave first, stay and push, or come close and go back to farming. The enemy mid laner starts out before us, with us, 3, 5 or 10 s after us, or never. We measured when it arrives.

| The enemy mid laner arrives | Going now, gold | Going now, XP | Of it from champions | From minions | Champions more near the scuttler in the first minute |
|---|---:|---:|---:|---:|---:|
| 6 s before ours | −162 ±67 | −397 ±99 | +29 ±52 | −127 ±28 | +0.84 |
| 2 s after | +72 ±67 | +128 ±94 | −5 ±55 | +69 ±34 | +0.21 |
| 3 s after | +90 ±73 | +197 ±105 | +9 ±62 | +54 ±31 | +0.22 |
| 6 s after | −1 ±69 | +118 ±107 | −54 ±49 | +46 ±34 | +0.28 |
| 11 s after | +31 ±65 | +60 ±97 | −46 ±53 | +87 ±32 | +0.30 |
| Never | −61 ±65 | −292 ±109 | **+87 ±52** | **−102 ±31** | +0.74 |

All rows are over staying and pushing. When the enemy goes first, staying leaves our jungler alone against two, so the last column is a gain there too.

![The scuttler by arrival](figures/sev1_scuttler.svg)

**What we expected.** The later the enemy arrives, the more going now pays, because we have two against one for longer.

**What happened.** The value does not grow with the head start. The claim that it does is open (+38 ±73 gold), and it had looked supported in the exploring book.

**Why?** *Two things move against each other.*

- **Numbers pay, but a head start does not.** With two against one for the whole time, going now brings 87 ±52 gold from champions. An enemy who comes 6 or 11 s after us takes 137 ±64 of that away, and the fight then costs us gold. We had expected some seconds of two against one to be worth something. We do not know why they are not.
- **They pay less than the wave.** The same trip costs 102 ±31 gold of minions and 292 ±109 XP, because the enemy mid laner stays and farms.
- **The trip is good when the enemy comes as well.** Then it gives up its wave too, and for longer: our orders let go when the scuttler is taken, and its orders last until second 50.

So the enemy's answer works through the fight and through its lane, and the two pull in opposite directions.

**What the scuttler itself is worth, counted once.** In the first minute after going now, we take 4 ±2 gold less of monsters and they take 16 ±1 less. The gain is 12 gold, and all of it is what they do not get. We do not add "denied" gold to that. It is the same 16.

**The best plan is a bluff, and more than half of its gain is a fault of our scenes.** Coming close and going back gains 51 ±28 gold and 135 ±43 XP. In our scenes the enemy mid laner sets out when ours leaves the lane, and stays with the fight until second 50, although ours has turned round. A person would turn round too. So we let it:

| Coming close against staying, enemy answers 0 to 10 s after us | Gold | XP |
|---|---:|---:|
| The enemy stays with its answer (2,005 scenes of the confirming book) | +135 ±35 | +295 ±53 |
| The enemy turns round when ours does (1,200 new scenes) | **+52 ±42** | **+118 ±60** |

We had expected that nothing would be left. Our guess at why something is: the enemy still sets out later than we do, and comes back later. Going now is worth the same against both, 48 gold.

**What a player can use.** Two things move the worth of going now, and both hold on new scenes. A hurt enemy jungler makes it better by 143 ±67 gold (+66 against −77). Our wave at their tower makes it better by 284 ±119 XP. *Neither makes it the best plan.* With a hurt enemy jungler coming close is still 47 ±38 gold ahead of it, and at every position of the wave coming close is first in gold and in XP.

What turns is **whether to come at all**. Against a hurt enemy jungler, coming close gains 113 ±39 gold on staying. Against a healthy one it gains nothing (−11 ±38).

The player's own knowledge gains +18 ±12 gold over the best single plan. Seeing the enemy jungler's HP and place adds +17 ±10. Both are small.

**Uncertain.** An enemy who does not fall for the first step would leave less still. We did not try one.

## 7. Invading, and knowing where the enemy jungler is

**The decision.** Our jungler stands at its red camp. It can go to the enemy's blue camp now, finish the red one first, stay in its own jungle, place a ward at the enemy's entrance and come back, or go for the bottom lane.

| Plan, against the own jungle | Gold after 60 s | 180 s | 300 s | XP after 300 s | Their monsters' gold | Dies within 120 s |
|---|---:|---:|---:|---:|---:|---:|
| Invade now | −146 ±6 | −21 ±15 | −41 ±21 | +259 ±32 | −118 ±5 | 5% |
| Red first, then invade | −94 ±6 | +1 ±15 | −23 ±22 | +295 ±34 | −115 ±5 | 4% |
| Look, ward and leave | −117 ±3 | −77 ±11 | −101 ±18 | −106 ±22 | −4 ±2 | 0% |
| Bottom lane | −379 ±13 | −294 ±21 | −334 ±26 | −360 ±27 | +1 ±2 | 6% |
| *Own jungle* | | | | | | *0%* |

**What we expected.** With the enemy jungler far away, finish the own camp first. When it is on its way to its blue camp, go at once. Minions ahead in the lanes make it safer. Information about the enemy jungler changes the order.

**What happened.**

- **An invasion trades gold for XP.** It wins 106 gold of monsters and loses 162 of minions and structures. The two measures rank the plans differently, and we do not settle it by adding them up.
- **Where the enemy jungler goes next decides it.** With their blue camp there:

| The enemy jungler | Invade now, gold | XP |
|---|---:|---:|
| goes to its red side | **+107 ±31** | +796 ±40 |
| goes to its blue side | **−109 ±38** | +21 ±48 |

- **When it goes to its blue side, going later is better than going now** (by 96 ±50 gold). We had expected the opposite. The enemy loses as much either way. Going later keeps our red camp (40 ±11 gold) and gives less to their champions (38 ±34).
- Minions ahead in the lanes make no difference (+8 ±66 gold). Nor does our jungler's strength, in gold (+14 ±61).
- If their blue camp is gone, the invasion loses 162 ±41 gold. The player is not told whether it is there.

![The invasion by the enemy jungler's way and place](figures/sev1_invasion.svg)

**Does the simulator reward tracking?** In this book it could not. We had drawn the enemy's way apart from its place, so knowing the place said nothing about the way. So we asked again with the way left to its own script, which walks to the nearest camp and prefers the buffs a little. In this book their blue camp and our red one are always there. We wrote five claims first. Four hold, and the fifth is contradicted, as told below.

| The enemy jungler stands at | Invade now, gold | XP |
|---|---:|---:|
| its wolves, 6 s from its blue camp | **−98 ±57** | −57 ±76 |
| its raptors, 17 s | **+122 ±42** | +755 ±55 |
| its krugs, 24 s | **+52 ±43** | +730 ±63 |

**Yes, a little, for whoever knows the camp.** Take a jungler who invades, but stays out when it knows that the enemy is at its wolves:

| It knows the enemy's camp | Gold for each decision, on always invading |
|---|---:|
| in every scene | **+31 ±19** |
| only in the half of the scenes in which a ward or a teammate shows it | **+18 ±12** |
| never exactly: our fitted rule, which hears *in sight*, *near* or *far* | −3 ±3 |

*The last row is a fault of our summary and not of the simulator.* Raptors and wolves are both *near*, and an invasion gains at the one and loses at the other. The learning interface gives the position of a seen enemy itself.

*Looking for oneself is too dear.* Walking to the entrance to place a ward costs 101 ±18 gold. So information pays here when a teammate or a ward that is already there brings it.

**We expected that the red camp can be finished first when the enemy is far. It is the other way round** (−74 ±32 gold). Whoever goes later finds less, because the enemy has taken more of its own camps by then (65 ±5 gold).

**Uncertain.** The enemy's way is that of our script. A person varies it to be hard to read. The scripted hand goes under a tower only behind two of its own minions, so the bottom lane plan is no fair test of a dive.

## 8. Asking why

Small books of 80 to 1,600 scenes, with claims of their own that were committed before each was played. Three of them change one thing in the study's own code, and nothing in the engine or the scripts.

### 8.1 Why a roam does not pay

*The best case.* The targets stand at our tower with 40% HP, our two have 90%, nobody warns them, their mid laner farms and their jungler is far away. If a roam pays anywhere, it pays here. We expected it to.

| Best case, against staying in the lane | A target dies within 60 s | Team gold | Team XP |
|---|---:|---:|---:|
| *Stay* | *5%* | | |
| Shove, then roam | 12% | −175 ±35 | −274 ±43 |
| Roam now | 24% | **−294 ±43** | −663 ±57 |
| Roam now, and the target is **held for 2 s** once our mid laner is near enough to attack | 30% | **−246 ±53** | −622 ±62 |
| Roam now, and the target **drops in front of our carry with 2% of its HP** once our mid laner is close | **91%** | **+51 ±47** | **−512 ±62** |

The last two rows are the interventions. No rule of a game does what the last one does. It is the most that help with a first kill could bring.

**First we blamed the missing stun, and that was mostly wrong.** Hurt targets walk home as fast as their chasers, and no champion here can hold them. So we held one for two seconds. It kills 9 more in 100 roams and gains 45 ±21 gold of the 290 that are missing.

**Our mid laner mostly comes too late.** We followed 400 of these roams second by second (`chase.py`). It is within 1,500 of a target in 92% of them, after 18 s, and near enough to attack in 36%. In 61% of the roams that got close, a target had already fallen below 32% HP by then, and at that point the script goes home. *Coming in time is not the whole answer either.* Where our mid laner got near enough to attack, a target died in 26% of the roams, and where it did not, in 22%. We did not find out what is missing there.

**Even a sure kill hardly pays for the way.** A kill more is worth about 480 gold and 190 XP to the team. The way costs 217 gold of minions, 73 of structures and more than 600 XP, whatever happens at its end.

| | Kills more than by staying | Kills more that it would need, in gold |
|---|---:|---:|
| Shove, then roam | 0.07 | **about 0.4** |
| Roam now | 0.20 | **about 0.8** |

*This assumes that every further kill is worth the same.* In XP no roam comes even: a sure kill still leaves it 512 behind. Our guess at the reason: the dead target loses little that it would not have lost, because at 40% HP it soon goes home anyway.

### 8.2 Teams that are far ahead or behind

Two steps are two levels and 2,400 gold for each of four champions, 9,600 gold for the team. All three claims hold. A team two steps behind gains 688 ±116 gold by conceding a contested dragon, 470 ±162 more than one two steps ahead, and gives up 0.70 ±0.12 fewer dragons, because it would have lost most of them anyway. The break-even prices are in the table of section 3.

### 8.3 Do other scripts agree?

The aggressive script hunts weak enemies and takes camps while the enemy jungler is elsewhere. In these books it leads both teams.

| Main result | Reactive script (section 3 to 7) | Aggressive script, 800 scenes |
|---|---:|---:|
| Conceding a contested dragon gains gold | +414 ±55 | +455 ±109 |
| A roam at once loses gold | −213 ±28 | −198 ±55 |
| Coming close to the scuttler gains XP | +135 ±43 | +140 ±88 |
| An invasion gains XP | +259 ±32 | +247 ±63 |
| An invasion loses gold | −41 ±21 | −94 ±42 |

All signs stay, and the sizes are close. With the aggressive script an invasion may lose more gold. The two scripts share the hand that fights and farms, so this is one step towards generality and not more.

### 8.4 The scene or the dice

A learner can only learn from the scene. The dice are noise to it. So we played 80 scenes of each decision in 32 futures each and split the spread of a plan's lead into the two.

![How much of a lead is luck](figures/sev1_luck.svg)

| Lead in team gold after five minutes | Spread by the dice | Spread by the scene | Share of the scene, gold | XP |
|---|---:|---:|---:|---:|
| Conceding, before a dragon | 928 | 351 | 12% | 10% |
| Shoving at once, before a dragon | 857 | 122 | 2% | 2% |
| Another wave, after a crash | 746 | 175 | 5% | 8% |
| A roam at once | 692 | 257 | 12% | 21% |
| Going to the scuttler now | 750 | 255 | 10% | 5% |
| Invading now | 541 | 189 | 11% | **39%** |

**In one game luck moves the lead of a plan two and a half to seven times as far as the scene does,** in gold. For the invasion in XP the two are nearly alike (636 and 510), so that is where a scene says most.

**How much does it gain to try before choosing?** We played three plans of each scene in 16 futures, took the best one and judged it in the other 16. Whoever does that knows the whole state and what the enemies are about to do, but no dice of the judgement.

| Gain on always playing the best single plan | Gold | XP |
|---|---:|---:|
| Scuttler | **+74 ±34** | +12 ±48 |
| Invasion | **+49 ±31** | **+53 ±40** |
| Recall | **+34 ±32** | **+63 ±38** |
| Dragon, without a price for it | +6 ±21 | +16 ±26 |
| Roam | 0 ±14 | +21 ±25 |

*These gains were reached, so there is at least so much to win. They are no upper limit.* Sixteen futures still leave much luck in the choice, and we did not try every plan: staying until pressed is missing for the recall, and going home for the dragon. Half a wave for each decision is the order of size. The rules of section 2, which see less and are simpler, reach a part of it. For the recall they reach nothing, although the scenes differ there.

### 8.5 Does it reach the end of the game?

We played one decision to the end, with two plans for each scene: concede a dragon that both teams could contest, or farm and react. It is the decision in which the measures disagree. For the first book we expected conceding to lose about 8 points of winning. It lost 4.0 ±3.6. An interval that only just leaves out zero is thin ground, so we played the decision again on new scenes from new scripted games. We expected 4 points, and wrote down that we would say so if the interval held zero. **It does.**

| Conceding against contesting | First book, 1,300 pairs | Again, 2,000 pairs | Both together |
|---|---:|---:|---:|
| Gold after five minutes | +313 ±59 | +308 ±47 | +310 ±37 |
| XP after five minutes | +463 ±76 | +450 ±56 | +455 ±45 |
| Dragons after five minutes, ours less theirs | −1.22 ±0.05 | −1.22 ±0.04 | −1.22 ±0.03 |
| Our team wins, conceding and contesting | 49.2% and 53.2% | 49.0% and 50.9% | 49.1% and 51.8% |
| **Difference in points of winning** | **−4.0 ±3.6** | **−1.9 ±3.0** | **−2.7 ±2.3** |

*The last column is a little too sure of itself,* because we decided to go on after we had seen the first book. 2.8% of the games were not over after 75 minutes. They count as half a win.

**A clear lead in gold and XP after five minutes brings no more wins that we can see.** Even in the repeat no more than one point fits. Whether conceding loses games is likely and not shown. By the strength of our team, both books together give −0.9 ±3.9 points for a weaker team, −2.3 ±4.0 for an equal one and −5.0 ±4.0 for a stronger one. That is the order that the break-even prices of section 3 expect, but the three do not differ for certain.

**What is a dragon worth in wins?** *Within a scene* 1,000 gold more go with 4.1 ±2.7 points, 1,000 XP with 1.2 ±2.2 and a dragon with 3.7 ±2.7. These three explain the whole difference between the plans. Read this way, a dragon is worth about 900 gold, and anything from 200 to 3,200 fits. That is no better than what we knew before (O-88). It cannot tell a weaker team what to do.

**Leads fade.** A team that is one step stronger at the decision, by 4,800 gold and four levels, wins 56.0 ±2.0% of the games. An equal one wins 50.3 ±2.3%, and one that is a step weaker 45.1 ±2.3%. These games last 50 minutes in the median. We think that whatever is won in five minutes has long to be lost again, and that a dragon keeps its worth because its bonus stays.

## 9. When the measures disagree, and the risk

All rankings with their intervals are in `results/rankings.json`, for gold, XP and own gold at four horizons.

| Decision | Where the measures or the horizons disagree | What we make of it |
|---|---|---|
| Dragon | Conceding is first in gold and XP at every horizon, and last in dragons. Going home is level with farming in gold (−13 ±31) and behind it in XP (−175 ±37). | It turns on the price of a dragon (section 3). |
| Recall | After two minutes another wave leads by 31 ±18 gold. After five nothing is left of it (−9 ±28), and it is behind in XP (−71 ±35). | Two minutes are too short to judge a recall. |
| Roam | A roam at once is first in enemies killed. It is last in gold, XP and own gold at every horizon, and also last in kills once our deaths are taken off. | Counting only our kills misleads. |
| Scuttler | Coming close gains nothing after one minute (−1 gold) and 51 ±28 after five. | After one minute it is already 61 gold of minions and 116 XP ahead. Gold lost to champions (55) hides that. |
| Invasion | The own jungle is first in gold after one and two minutes, and close to invading later from three minutes on (+1 ±15, then −23 ±22). In XP both invasions are behind after one minute and ahead by about 300 from three minutes on. | An early reading would say never to invade. After three minutes we name gold and XP and leave the choice open. |

**The deciding champion's own gold mostly tells the same story as the team's.** The roam at once, the visit to the bottom river and the jungler's trip to the bottom lane are the worst plans for both. At the scuttler they differ: going now costs the mid laner 42 gold of its own and the team nothing that we can see (−6 ±27).

**Risk.** The deep books play one scene 32 times, so they show how far luck spreads a plan within a scene.

| Plan, against the usual one | The team's gold in the worst tenth of a scene's futures | in the best tenth |
|---|---:|---:|
| Concede a dragon | **+413 ±118** | +214 ±83 |
| Shove at once, before a dragon | −2 ±59 | −29 ±73 |
| Another wave, before a recall | +6 ±62 | +77 ±72 |
| Roam at once | −252 ±81 | −170 ±72 |
| Go to the scuttler now | −59 ±78 | −26 ±84 |
| Invade now | +5 ±63 | +12 ±59 |

*No plan is a gamble.* The spread within a scene changes by less than 6% from plan to plan, with one exception. **Conceding is the calm choice:** it takes a tenth off the spread (777 to 695) and helps most where things go badly.

## 10. What is wrong with the simulator, the scripts and the method

In the order in which we would deal with them. *Kind* says where the fault lies.

| | Deficiency | Kind | Evidence | What it does to a decision |
|---|---|---|---|---|
| 1 | **Leads fade.** Scripts do not turn a lead into a win. | scripts, perhaps rules | §8.5. A lead of 4,800 gold and four levels at minute 5 to 12 is worth 5 to 6 points of winning. Leads at minutes 5 to 18 name the winner in 52.9% of the games (§2). | Nothing that is won early means much in the end. Values in gold cannot be turned into chances to win. |
| 2 | **Gold and XP after five minutes do not stand for wins.** | reward | §3, §8.5. Conceding a dragon leads by 310 gold and 455 XP after five minutes, and won 2.7 ±2.3 points fewer games in both books (1.9 ±3.0 in the repeat alone) | A learner that is paid in gold and XP learns to give dragons away, for no gain at the end. |
| 3 | **Being first at a place is worth nothing that we can see.** No ability denies ground, and no rule of a script holds ground or sets up a fight because it came first. | simulator and scripts, a guess | §3. In contested scenes 41 s earlier at the pit and 0.3 champions more there at the spawn, and the same share of dragons | Priority before an objective has a price and no return. |
| 4 | **A roam cannot pay.** The way costs two waves and 660 XP, it loses the fights, and many targets go home before the third champion arrives. A missing stun is a small part of it (45 of 290 gold). | simulator and scripts, shares unknown | §5, §8.1. With a sure kill +51 ±47 gold and −512 ±62 XP | A learner would never leave its lane. Ganks and dives by laners are no fair questions either. |
| 5 | **The scripted enemy keeps to its answer.** | our scenes | §6. More than half of the bluff's gain goes away when it turns round | Tricks look better than they are, and a learner would find them first. |
| 6 | **The hand follows under a tower only behind two of its own minions.** | scripts | §7 | No test of a dive is fair. The bottom lane plan of section 7 is none. |
| 7 | **Items pay slowly.** A level and 1,200 gold on the mid laner earn about 190 team gold in five minutes, and scripts have no plan that uses a new item. We do not know whether that is too little. | unknown | §4 | 30 s of recall timing would be worth about 20 gold. |
| 8 | **Enemy choices drawn by chance hide what information is worth.** | method, repaired | §7. The same question gave no answer with drawn ways and four confirmed claims with the script's own | A question about information leaves the hidden choice to the script (D-179). |
| 9 | **Our summary of what a player sees is too coarse.** It says *near* or *far* and not which camp. | method | §7. A rule that hears it gains nothing (−3 ±3), and one that knows a shown camp gains 18 ±12 | The worth of a player's information is understated wherever a place matters. |

*Numbers 1 and 2 belong together, we think.* As long as leads fade, a lasting bonus counts for more than what comes once. Whether scripts that close a game would make early gold count is open, and it is the first thing that we would find out.

**We changed none of this.** The three interventions of section 8 live in the study's own code. The engine, the scripts, the rules and the rewards are the ones of the last commit before SEV1. We found no bug in them.

## 11. Which of these decisions suit a learner

A decision suits a learner when the best plan changes with the scene, the player can see what changes it, the gain stands out from the luck, and the simulator rewards it for reasons that we believe.

| Decision | The best plan changes with the scene | A player sees why | Gain for one who chooses | Do we believe the reasons? | Verdict |
|---|---|---|---|---|---|
| **Invasion** | yes, by the place of the enemy jungler | where somebody shows it | 18 ±12 gold by one simple rule on what was shown, 31 ±19 if the camp is always known. With drawn ways, trying first gains 49 ±31 gold and 53 ±40 XP | yes | **The best candidate, for a small gain.** The cause is known, there is a rule to beat, and luck is smallest here. |
| **Dragon, contest or concede** | in gold, by the strength of the teams | yes | 40 ±24 gold with a dragon at 400, nothing at 1,298 | the trade yes, its price no | **After the reward is settled** (1 and 2) |
| **Scuttler** | yes, come close or stay | in part, by their jungler's HP | 18 ±12 gold. Trying first gains 74 ±34 | in part, the best plan is a bluff | **After the enemy can turn round** (5) |
| **Recall** | a little, for reasons that we could not name | no | none found. Trying first gains 34 ±32 gold | unknown (7) | **Not suited** |
| **Priority before a dragon** | no | nothing to see | none | no (3) | **Not suited** |
| **Roam** | no | nothing to see | none | no (4) | **Not suited** |

**Even the best of them is hard.** Even if the enemy's camp is always known, the simple rule gains only 31 gold for each invasion. It changes the plan in a third of the scenes, and luck spreads the result of each. To tell that gain from nothing with a chance of 80% takes about 1,100 pairs of games. A learner that is paid by single games has to find it in the same noise. So it needs new dice in every episode, a judgement on more than 1,000 scenes, and first a task that it must be able to learn, to show that it learns at all (D-170, D-174).

## 12. What it cost

All simulation ran inside a ledger that refuses what does not fit (`compute.json`). **193.8 of 240 minutes were used.**

| | Runs | Minutes |
|---|---|---:|
| Exploring books | five, one of them twice: the first scuttler book ended in an error and is counted | 29.6 |
| Confirming books | five, 3,000 scenes each, 66,000 futures | 53.1 |
| Small books of section 8 | fifteen, 65,800 futures, and 800 roams followed second by second | 61.3 |
| Whole games | two, 1,300 and 2,000 pairs | 49.8 |

*Speed.* About 20 futures of five minutes in a second, or two whole games, on 8 threads of a 12-thread desktop that was also used for other work. A small part of the time ran beside other light programs of ours, so these are no benchmark figures.

*Early stopping.* A confirming book ends after 1,000 or 2,000 scenes when every claim is decided. None did, because each held some claims that stay open at this size.

*How far the scenes count.* 3,000 scenes come from 252 to 256 scripted games, and scenes of one game are a little alike. That costs at most a tenth of their weight: 1.11 scenes count for one independent scene in the worst case, and 1.00 in the best.

## 13. Limits

- **Scripts play everybody after the plan is over, and most of the champions during it.** A value holds for these scripts. The aggressive ones agree on four main results (section 8.3). That is two kinds of script and not people.
- **The plans are ours.** A plan that loses here may have a better version that we did not write. We watched single games second by second, and an independent reviewer read the design. Both found faults in the first plans, before any value was computed ([walkthroughs/sev1.md](walkthroughs/sev1.md) §6).
- **Scenes are arranged.** The circumstances are drawn by chance and apart from each other, also where a real game ties them together. That is what lets a book tell causes apart, and it hid the worth of tracking until we asked again.
- **The interval of a claim is not corrected for 63 claims.** After Holm's correction 27 of them still differ from zero. The tables say which do not.
- **The rules that choose a plan are linear with pairs.** A sharper one could gain more. Playing three plans out 16 times, which needs no such rule, gains more in some decisions (section 8.4), and that is no upper limit either.
- **Five minutes, except for one decision** that was played to the end of the game, twice, because the first answer was thin. We chose that after seeing it.
- **What was looked at after a result:** the parts of each lead (`why.py`), the circumstances that moved a lead in both books, the break-even prices, the rule that only asks for the place of the enemy jungler, and the rankings. None of these was a claim beforehand.

## 14. What we propose

None of it is started. The first three need no training.

| | Step | Why | Size |
|---|---|---|---|
| 1 | **Scripts that close a game:** group after a won fight, take what a lead can take. Then the 384 recorded games and the whole games of section 8.5 again. | Deficiencies 1 and 2. If leads then decide games, gold and XP can be read again as a step towards a win. If not, the rules come next. | about half an hour of games |
| 2 | **The worth of a dragon in wins,** with those scripts | It decides whether weaker teams should contest, and it is the largest unknown in every reward so far (O-88). | about 5,000 pairs of whole games, an hour. 3,300 pairs leave ±2.3 points |
| 3 | **Why a roam is so dear,** one cause at a time: the price of an unattended wave, the way, the moment at which targets turn home | Deficiency 4. It says whether crowd control is worth building (O-81). | small books, minutes each |
| 4 | **A learner on the invasion,** only if the owner wants one (O-97) | The one decision here in which hidden information pays for reasons that we understand | one seed, with its own budget |

**We advise against** learners on roams, recalls or priority in this simulator as it stands. They would learn its faults.

## 15. How to repeat it

From the repository root after `source v2/env.sh`. The played books stay in `runs/v2/sev1`, which git ignores, and what was read from them is in `v2/studies/sev1/results`.

| Program in `v2/studies/sev1` | What it gives |
|---|---|
| `study.py explore`, `confirm`, `read` | The ten large books and their tables |
| `targeted.py play`, `read` | The small books of section 8, and what was expected of each |
| `whole.py play`, `read` | Section 8.5 |
| `chase.py` | How near a roaming mid laner comes |
| `why.py --book confirm`, `verdicts.py` | The parts of each lead, break-even prices, the claims, the rankings |
| `details.py` | The numbers of this report that stand in no other table |
| `figures.py` | The figures |
| `look.py` | One scene, second by second |
| `winning.py` | Why there is no modelled chance to win |
| `compute.py` | The minutes spent |

`playout.py` branches any scripted game of the full map and knows none of the five questions. A new question is a new `Scenario` ([walkthroughs/sev1.md](walkthroughs/sev1.md) §1).

## Appendix A. All 63 claims

Differences in the confirming books, with intervals that are wider for three looks (2.289 standard errors). A star marks a claim that the exploring book suggested. *Not after Holm* means that it would not stand if all 63 were judged together. The tables come from `verdicts.py`.

### Priority before a dragon

| | Claim | Difference | Exploring | Verdict |
|---|---|---:|---:|---|
| P1 | In neutral scenes the shove close to the spawn beats the shove at once | +59 ±127 gold | +245 | Inconclusive |
| P2 | Priority helps to get the dragon: a later shove takes more dragons than farming and reacting | +0.01 ±0.04 dragons | +0.03 | Negligible |
| P3 | The shove at once gains on the later one when the enemies come early | +49 ±91 gold | +69 | Inconclusive |
| P4 | A much stronger team needs priority less than an equal one | +4 ±92 gold | -66 | Negligible |
| P5 | A much weaker team gains more by conceding than an equal one | +140 ±122 gold | +208 | Supported (not after Holm) |
| P6 | A much weaker team is better off conceding than contesting | +459 ±81 gold | +507 | Supported |
| P7 | Going home with 1,400 gold gains on farming, compared with going home without gold | +98 ±85 gold | +16 | Supported (not after Holm) |
| P8 | Priority is worth more when the enemies contest than when they stay away | +51 ±69 gold | +32 | Inconclusive |
| P9* | Priority from the crash on takes more dragons than farming and reacting when the enemies contest | -0.00 ±0.06 dragons | +0.13 | Inconclusive |
| P10* | Going home early and being back at the pit takes more dragons than farming and reacting when the enemies contest | +0.08 ±0.06 dragons | +0.17 | Supported (not after Holm) |
| P11* | Conceding gains gold on contesting | +414 ±64 gold | +375 | Supported |
| P12* | Conceding gains more gold for a weaker team than for a stronger one | +384 ±161 gold | +453 | Supported |
| P13* | The shove at once costs XP against farming and reacting | -164 ±41 XP | -127 | Supported |

### Recall timing

| | Claim | Difference | Exploring | Verdict |
|---|---|---:|---:|---|
| R1 | After a crash with gold to spend, going home at once beats another wave | +13 ±40 gold | +26 | Negligible |
| R2 | Staying gains when the enemy mid is hurt | -64 ±95 gold | +60 | Inconclusive |
| R3 | Staying gains when the enemy mid has just gone home | -18 ±70 gold | +14 | Negligible |
| R4 | Going home gains more with 1,500 gold than with 300 | +30 ±85 gold | -32 | Inconclusive |
| R5 | Going home gains more with little HP than with nearly full HP | +97 ±77 gold | +55 | Supported (not after Holm) |
| R6 | Going home at once gains when a dragon comes in 75 s | +25 ±68 gold | +12 | Negligible |
| R7 | Staying too long costs: until pressed is worse than going home at once | +10 ±32 gold | -26 | Negligible |
| R8 | The visit to the bottom lane gains when their carry and support are hurt | -51 ±67 gold | -31 | Inconclusive |
| R9* | Staying gains XP when the enemy mid is hurt | +83 ±121 XP | +303 | Inconclusive |
| R10* | Going home at once gains XP when a dragon comes in 75 s | +133 ±77 XP | +222 | Supported |
| R11* | The visit to the bottom lane loses gold against going home at once | -202 ±32 gold | -222 | Supported |
| R12* | Going home at once beats another wave in XP | +71 ±40 XP | +86 | Supported, but small |

### Roaming

| | Claim | Difference | Exploring | Verdict |
|---|---|---:|---:|---|
| M1 | When the targets have time, shoving first beats going now | +73 ±46 gold | +32 | Supported |
| M2 | Going now gains on shoving first when the targets leave in 15 s | -39 ±59 gold | -83 | Negligible |
| M3 | Roaming gains more on hurt targets | -1 ±64 gold | -34 | Negligible |
| M4 | Roaming gains more on targets at our tower than at theirs | +74 ±71 gold | +48 | Supported (not after Holm) |
| M5 | A mid laner who loses the lane gains more by going than one who wins it | +29 ±74 gold | -67 | Inconclusive |
| M6 | A roam pays less when the enemy mid follows | +74 ±78 gold | +120 | Inconclusive |
| M7 | A roam pays less when the targets are warned | +60 ±67 gold | +9 | Inconclusive |
| M8 | With hurt targets in the open, a roam beats staying | -215 ±75 gold | -227 | Contradicted |
| M9* | A roam at once loses gold against staying | -213 ±33 gold | -200 | Supported |
| M10* | A roam after a shove loses gold against staying | -121 ±28 gold | -126 | Supported |
| M11* | A roam at once kills more enemies than staying | +0.13 ±0.02 deaths at 120 s | +0.09 | Supported |
| M12* | Shoving first loses less XP than going at once | +197 ±37 XP | +169 | Supported |

### Numbers at the scuttler

| | Claim | Difference | Exploring | Verdict |
|---|---|---:|---:|---|
| S1 | Going now gains more when the enemy mid takes 5 s or more than when it answers at once or goes first | +38 ±73 gold | +103 | Inconclusive |
| S2 | Going now beats staying when the enemy mid stays or comes 5 s or more later | -49 ±51 gold | -27 | Inconclusive |
| S3 | Going now gives our team more of the river's monsters than staying | +12 ±3 gold at 60 s | +11 | Supported, but small |
| S4 | Going now gains more with a scuttler than without one | -62 ±80 gold | -72 | Inconclusive |
| S5 | Going now gains less against a stronger enemy mid | -49 ±84 gold | -67 | Inconclusive |
| S6 | With their wave at our tower, finishing the wave first gains on going now | -75 ±83 gold | -24 | Inconclusive |
| S7 | Staying earns the mid laner itself more minions than going now | +2.7 ±0.2 minions at 120 s | +2.4 | Supported |
| S8 | Going now gains more when the enemy jungler is hurt | +143 ±67 gold | +94 | Supported |
| S9* | Coming close gains XP on staying | +135 ±50 XP | +121 | Supported |
| S10* | Coming close gains more when the enemy mid takes 3 or 5 s than when it goes first | +333 ±98 gold | +379 | Supported |
| S11* | Going now loses against staying when the enemy mid is already on its way | -162 ±77 gold | -223 | Supported |
| S12* | Going now gains more when the enemy mid takes 3 or 5 s than when it takes 10 s or never comes | +59 ±81 gold | +120 | Inconclusive |
| S13* | Going now gains more XP with our wave at their tower than with theirs at ours | +284 ±119 XP | +420 | Supported |

### Invasion

| | Claim | Difference | Exploring | Verdict |
|---|---|---:|---:|---|
| I1 | With the enemy jungler far away, finishing the red camp first beats invading at once | +59 ±89 gold | +39 | Inconclusive |
| I2 | Invading now gains on invading later when the enemy goes to its blue camp | -114 ±68 gold | -73 | Contradicted |
| I3 | An invasion gains more with the enemy jungler far away than close by | -28 ±75 gold | -96 | Inconclusive |
| I4 | An invasion gains more with our minions ahead in mid and bottom than behind | +8 ±66 gold | +32 | Negligible |
| I5 | An invasion gains more when our jungler is the stronger one | +14 ±61 gold | +82 | Negligible |
| I6 | An invasion of a full camp takes monsters from the enemy | -112 ±4 gold at 120 s | -111 | Supported |
| I7 | An invasion of a full camp with the enemy jungler far away beats the own jungle | -24 ±61 gold | -97 | Negligible |
| I8 | An invasion makes our jungler die more often when the enemy jungler is close | +0.00 ±0.03 deaths at 120 s | -0.01 | Negligible |
| I9* | An invasion gains more XP when the enemy jungler goes to its red side | +776 ±72 XP | +864 | Supported |
| I10* | An invasion gains more gold when the enemy jungler goes to its red side | +216 ±53 gold | +223 | Supported |
| I11* | An invasion beats the own jungle in gold when the enemy jungler goes to its red side | +107 ±36 gold | +98 | Supported |
| I12* | An invasion loses gold against the own jungle when the enemy jungler goes to its blue side | -109 ±44 gold | -125 | Supported |
| I13* | Going to the bottom lane loses gold against the own jungle | -334 ±30 gold | -305 | Supported |

### Circumstances that moved a lead in both books

A list to look for causes in, and no second test, because some of these differences are claims above. Levels go from the first to the last one drawn.

| Decision | Circumstance | Plan | Measure | Lead at the first level | Lead at the last level |
|---|---|---|---|---:|---:|
| priority | wave: -6 to 6 | go home | xp | -293 ±60 | -128 ±65 |
| priority | health: 0.5 to 0.95 | go home | gold | +70 ±45 | -92 ±45 |
| priority | team strength: -1 to 1 | concede | gold | +318 ±64 | +138 ±56 |
| priority | team strength: -1 to 1 | concede | xp | +276 ±64 | +151 ±66 |
| priority | allies: go to stay | concede | gold | +306 ±41 | -42 ±56 |
| priority | allies: go to stay | concede | xp | +353 ±51 | -244 ±68 |
| priority | enemies: stay to go early | shove now | gold | -83 ±40 | +33 ±57 |
| priority | enemies: stay to go early | go home | gold | -95 ±43 | +112 ±64 |
| priority | enemies: stay to go early | concede | gold | +89 ±51 | +422 ±68 |
| priority | enemies: stay to go early | go home | xp | -242 ±53 | -80 ±72 |
| recall | dragon: False to True | another wave | xp | -5 ±34 | -138 ±58 |
| recall | dragon: False to True | visit the bottom | xp | -372 ±34 | -590 ±58 |
| roam | they leave in: 15 to 75 | shove, then roam | xp | -112 ±34 | -204 ±40 |
| roam | their mid: farms to follows | roam now | xp | -373 ±59 | -256 ±56 |
| roam | wave: -6 to 6 | roam now | gold | -302 ±44 | -131 ±50 |
| roam | wave: -6 to 6 | shove, then roam | xp | -247 ±49 | -98 ±50 |
| roam | wave: -6 to 6 | roam now | xp | -572 ±57 | -216 ±55 |
| roam | they are warned: False to True | roam now | xp | -400 ±42 | -265 ±59 |
| skirmish | they answer in: -5 to 99 | come close | gold | -206 ±70 | -20 ±67 |
| skirmish | scuttler: True to False | wave first | gold | -39 ±30 | +40 ±50 |
| skirmish | scuttler: True to False | wave first | xp | -55 ±46 | +86 ±76 |
| skirmish | wave: -5 to 5 | go now | xp | -190 ±75 | +94 ±69 |
| skirmish | wave: -5 to 5 | wave first | xp | -130 ±68 | +131 ±69 |
| skirmish | wave: -5 to 5 | come close | xp | +30 ±69 | +207 ±75 |
| skirmish | their jungler health: 0.5 to 0.9 | go now | gold | +66 ±39 | -77 ±40 |
| invade | their path: their red side to their blue side | invade now | gold | +37 ±28 | -121 ±32 |
| invade | their path: their red side to their blue side | red first, then invade | gold | +26 ±29 | -73 ±33 |
| invade | their path: their red side to their blue side | invade now | xp | +549 ±41 | -36 ±42 |
| invade | their path: their red side to their blue side | red first, then invade | xp | +521 ±44 | +66 ±42 |
| invade | their blue: True to False | invade now | gold | -1 ±26 | -162 ±41 |
| invade | their blue: True to False | red first, then invade | gold | +25 ±26 | -166 ±39 |
| invade | their blue: True to False | invade now | xp | +408 ±36 | -187 ±51 |
| invade | their blue: True to False | red first, then invade | xp | +441 ±38 | -141 ±50 |
| invade | our red: whole to gone | bottom lane | xp | -408 ±47 | -288 ±53 |
| invade | bot wave: -6 to 6 | bottom lane | xp | -518 ±46 | -221 ±54 |
| invade | jungle strength: -1 to 1 | invade now | xp | +211 ±51 | +333 ±52 |
| invade | jungle strength: -1 to 1 | red first, then invade | xp | +206 ±50 | +424 ±55 |
| invade | health: 0.5 to 0.9 | invade now | xp | +180 ±45 | +337 ±43 |
| invade | health: 0.5 to 0.9 | red first, then invade | xp | +229 ±45 | +360 ±44 |
