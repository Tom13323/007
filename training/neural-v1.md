# Neural v1

A neural network that plays every bot seat. It was trained on 2026-11-13 over **50,000 simulated games**, starting
from 115 games I had really played.

- Weights: `REINFORCED_BOT/models/reinforced_bot.npz`
- Code that plays it: `007-premode-pygame-v15.py` (class `NetBot`)
- The training scripts and my game records are not in this repository. This page describes what they did.

**Why a network?** With 3 or 5 players the [old bot](old-bot.md) relies on a scoring formula I wrote by hand. A
network can learn which positions are good from the results of many games, and one network can play with 2, 3 and
5 players.

## 1. What it sees and what it answers

**Input: 124 numbers.** 23 for the bot itself, 23 for each of up to four opponents, and 9 about the table.

| For each player | For the table |
|---|---|
| bullets, and whether they are enough for Shoot, Bomb, Machine Gun | players still alive |
| Reflect still available | game size (2, 3 or 5) |
| Defense streak (counted up to 5) | round number (counted up to 50) |
| last move | cost of a Bomb |
| share of each move so far in this game | |
| is this the human? did they attack me last round? | |

Opponents are sorted by bullets, so the most dangerous one is always in the same place.

**Output: 12 probabilities.** Reload, Defense, Bomb, Reflect, Shoot at each of four opponents, Machine Gun at each
of four opponents. Illegal moves are blocked first. The bot then draws its move from the probabilities.

**Size:** two hidden layers of 256.

## 2. How it was trained

**Step 1: two copies of me.** The bot needs someone to practise against. From my 115 games (1,314 decisions) I made
two models that imitate me:

| | Model A | Model B |
|---|---|---|
| What it is | a small neural network (64, 64) | a table that counts what I did in each situation |
| Used for | training **and** testing | testing only |
| Error on 23 games it had not seen (guessing: 1.38) | 0.88 | 1.20 |

Model B exists to catch overfitting. If the bot improves against A but not against B, it has only learned the
quirks of A.

**Step 2: warm start.** The network first learns to imitate the old bot's 3,966 decisions in those games. It then
starts training at about the old bot's level instead of with random moves.

**Step 3: reinforcement learning (PPO).** Repeat 100 times: play 500 games, then make moves that turned out better
than expected more likely, and moves that turned out worse less likely.

Who sits at the table:

| Seat | Player |
|---|---|
| "Me" | model A in 75 % of the games, a little different every time |
| Every other seat | the current network 45 %, an older copy of it 30 %, the old bot on Hard 25 % |

Playing against itself punishes its own tricks. Older copies stop it from forgetting how to beat earlier styles.
The old bot keeps it from learning things that only work against networks.

## 3. What went wrong first

The first four attempts all learned to **stall**: defend, and wait for the others to die. Each fix below stayed.

| Run | What happened | Fix |
|---|---|---|
| 1 | Games stop after 60 rounds, and an unfinished game cost only −0.2. Stalling was better than a likely loss, and about 70 % of games hit the limit | an unfinished game costs −1, like a loss |
| 2 | A discount of 0.99 made a loss far in the future look smaller. About half of the games still hit the limit | no discount |
| 3 | It defended 78 % of the time. With four such bots at the table, 61 % of games hit the limit | every round costs 0.01 |
| 4 | Better, but it was still drifting toward passive play (24 %) | a penalty for moving too far from the old bot's style (the anchor) |
| 5 | Two anchor strengths, 0.2 and 0.6, both under 10 % | 0.2 was chosen; with 0.6 it played like the old bot and was not harder for model A |

## 4. Why these settings

| Setting | Value | Why |
|---|---|---|
| Win / loss | +1 / −1 | only winning counts, not the place |
| Unfinished after 60 rounds | −1 | run 1 |
| Discount | 1.0 | run 2 |
| Cost per round | 0.01 | run 3; small enough that a long win is still better than a loss |
| Anchor to the warm start | 0.2 | run 4 |
| Entropy bonus | 0.02 | keeps some randomness. A predictable bot is easy to beat when everyone moves at once |
| Players per game (2 / 3 / 5) | 13 / 27 / 60 % | the mix I really play |
| Learning rate, clip, λ, passes, batch | 0.0003, 0.2, 0.95, 4, 1024 | common values for PPO, not tuned for 007 |

A saved version could only be chosen if at most 10 % of its 5-player games were unfinished after 60 rounds. Among
those, the one with the best win rate against model B was picked: the last one, after 50,000 games.

## 5. Results

How often model A ("me") wins when **every** bot seat is the same bot. Lower means a harder bot. About 1,000 games each.

| | 1 vs 1 | 1 vs 2 | 1 vs 4 |
|---|---|---|---|
| Old bot (Hard, no memory) | 38.8 % | 34.5 % | 35.7 % |
| **Neural v1** | **32.0 %** | **28.1 %** | **29.2 %** |

Compared with the old bot, it gained about as much against model B (+0.11) as against model A (+0.13), so it did
not just memorise model A.

## 6. Limits

- **It never uses the Machine Gun.** In the 210 real games I have played against it, no bot fired one. It almost
  never reached 10 bullets in training, so it never found out what they are good for.
- **It cannot break a player who only defends.** Those games can go on for a very long time.
- It defends a lot: 42 to 48 % of its moves in the test above, against 32 to 34 % for the old bot.
- It does not learn between games.

[Neural v2](neural-v2.md) was built to fix the first two.
