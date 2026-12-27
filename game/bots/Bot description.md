# The bots: how they work and how they were trained

| Bot | Buttons | Idea | Learns from your games? | Code | Training |
|---|---|---|---|---|---|
| **Old bot** | Easy, Normal, Hard | calculates the best moves, then uses your habits | yes, after every game | [old_bot.py](old_bot.py) | [train_old_bot.py](../../training/train_old_bot.py) |
| **Neural v1** | Neural v1 | a network trained on 50,000 simulated games | no | [neural_v1.py](neural_v1.py) | [train_neural_v1.py](../../training/train_neural_v1.py) |
| **Neural v2** | Neural v2 | a second network, 600,000 games, trained to break a player who only defends | no | [neural_v2.py](neural_v2.py) | [train_neural_v2.py](../../training/train_neural_v2.py) |

My own game records are not in this repository. The training programs use the games you have played (folder `my_games/`).

---

# 1. The old bot

It has no neural network. Most of it is **calculated** from the rules, and a smaller part **learns** from your games.

| Situation | What it does |
|---|---|
| One opponent left | plays the solved 2-player game, then leans toward your habits |
| Two or more opponents left | predicts every opponent, tries each of its own moves with the real rules, and scores the results |
| After every game | updates its **memory** of you and **tunes** two numbers |

## The solved 2-player game

With two players, a position is: my bullets, your bullets, my Reflect, your Reflect. Bullets are counted from 0 to 12, which gives 13 × 13 × 2 × 2 = **676 positions**. Each one has a value V: +1 = I surely win, 0 = even, −1 = I surely lose.

One position is a small table: the rows are my actions, the columns are yours, and a cell holds the result, or 0.985 × V of the next position if the game goes on. This is 1 bullet against 1, both with Reflect:

| me \ you | Reload | Defense | Shoot | Reflect |
|---|---|---|---|---|
| **Reload** | 0.000 | +0.066 | −1 | +0.132 |
| **Defense** | −0.066 | 0.000 | +0.207 | +0.046 |
| **Shoot** | +1 | −0.207 | 0.000 | −1 |
| **Reflect** | −0.132 | −0.046 | +1 | 0.000 |

Linear programming finds the mix whose worst case is as good as possible: here Reload 16 %, Defense 79 %, Shoot 5 %. Whatever you do against it, you cannot do better than 0 on average. All values start at 0 and every position is solved again and again until nothing changes any more (value iteration, 101 sweeps). `train_old_bot.py solve` does this once; the result is stored in `old_bot.py`.

## Your habits

A perfect mix is safe, but it does not punish habits. So the bot counts what you do, grouped by your bullets, your last move, and how many rounds in a row you have defended. It leans toward the best answer to your likely next move, but only so far that a perfect opponent could not gain more than a small limit (`tol`).

## Three and five players

There is no table for this case. The bot predicts everybody's move, draws 60 to 160 combinations of these moves, plays each of its own moves against all of them, and scores the results: with V if two players are left, otherwise with a hand-written formula (fewer rivals, own bullets and an unused Reflect are good; rivals with many bullets are bad).

## Memory: what is kept between games

Saved in `my_games/old_bot/`, one file per bot seat (`bot1_memory.json` to `bot4_memory.json`). A seat learns only from games it played in. The memory has two parts:

| Part | What is stored | How the next game uses it |
|---|---|---|
| Model of you | how often you did what in which situation; older games fade by 3 % per game | the bot starts the next game with these counts instead of knowing nothing |
| Lessons | whether the bot's own move in a situation was followed by a win or a loss | the move becomes a little more or less likely there, at most 35 % |

Every finished game is also written to `game_records.jsonl`. REPLAY and the tuning read it.

## Tuning: two numbers that are set again

After every game, `update_params()` tries other values for two numbers on **all your recorded games**, without simulating anything. Each number moves by at most one small step per game, and only if the recorded games show a clear gain.

| Number | What it decides | Chosen by |
|---|---|---|
| `STREAK_PRIOR_WEIGHT` | how strongly the bot believes its first guess about your Defense runs (you defend again after 1 / 2 / 3 / 4+ Defenses: 50 / 33 / 15 / 5 %) | how well your next moves are predicted |
| `PATTERN_ROUNDS` | how strongly it uses this pattern against you | how well its moves would have done against your real moves |

In short: **memory** stores what you do, **tuning** decides how much the bot relies on it.

## Difficulty

| | Easy | Normal | Hard |
|---|---|---|---|
| Random mistakes | 35 % | 3 % | 0 |
| How strongly it uses your habits (`exploit`) | 0 | 0.5 | 0.85 |
| How much risk it may take for that (`tol`) | 0 | 0.12 | 0.30 |
| How random its choice between good moves is, 3+ players (`tau`) | 0.45 | 0.12 | 0.05 |

**Limits:** the formula for 3 and 5 players was written by hand and never fitted to games, and there the bot looks only one round ahead. That is why I tried neural networks next.

---

# 2. Neural v1

Trained on 2026-11-13 over **50,000 simulated games**, starting from 115 games I had really played.

**Why a network?** With 3 or 5 players the old bot relies on a scoring formula I wrote by hand. A network can learn which positions are good from the results of many games, and one network can play with 2, 3 and 5 players.

## What it sees and what it answers

**Input: 124 numbers.** 23 for the bot itself, 23 for each of up to four opponents (bullets, Reflect, Defense streak, last move, share of each move so far, did they attack me last round), and 9 about the table (players alive, game size, round, cost of a Bomb). **Output: 12 probabilities**: Reload, Defense, Bomb, Reflect, Shoot at each of four opponents, Machine Gun at each of four opponents. Illegal moves are removed first, then one move is drawn. The network has two hidden layers of 256.

## How it was trained

1. **Two copies of me.** The bot needs someone to practise against. Model A is a small network that imitates my moves, used for training and testing. Model B is a table that counts what I did, used only for testing: if the bot improves against A but not against B, it has only learned the quirks of A.
2. **Warm start.** The network first imitates 3,966 real decisions of the old bot, so it starts at about the old bot's level.
3. **Reinforcement learning (PPO).** 100 times: play 500 games, then make moves that turned out better than expected more likely, and worse ones less likely. My seat is played by model A in 75 % of the games; every other seat by the current network (45 %), an older copy of it (30 %) or the old bot on Hard (25 %).

## What went wrong first

The first four attempts all learned to **stall**: defend, and wait for the others to die. Each fix stayed.

| Run | What happened | Fix |
|---|---|---|
| 1 | an unfinished game cost only −0.2, so stalling was better than a likely loss | an unfinished game costs −1, like a loss |
| 2 | with a discount of 0.99, a loss far in the future looked smaller | no discount |
| 3 | it defended 78 % of the time | every round costs 0.01 |
| 4 | still drifting toward passive play | a penalty for moving too far from the old bot's style (the anchor, 0.2) |

## Result

How often model A ("me") wins when every bot seat is the same bot. Lower means a harder bot. About 1,000 games each.

| | 1 vs 1 | 1 vs 2 | 1 vs 4 |
|---|---|---|---|
| Old bot (Hard, no memory) | 38.8 % | 34.5 % | 35.7 % |
| **Neural v1** | **32.0 %** | **28.1 %** | **29.2 %** |

**Limits:** it never uses the Machine Gun, because it almost never had 10 bullets in training, and it cannot break a player who only defends. Neural v2 was built to fix both.

---

# 3. Neural v2

Trained on 2026-12-19 over **600,000 simulated games** (2.6 hours). The goal: use the Machine Gun against a player who only defends, and still catch players while they reload. The method is the same as for v1.

## What changed

| | v1 | v2 | Why |
|---|---|---|---|
| Real games used | 115 | 396 | I had played more |
| Simulated games | 50,000 | 600,000 | |
| Inputs | 124 | 154 | long Defense runs and late rounds no longer look the same, and everybody's recent moves are visible |
| Opponent that only defends ("the turtle") | none | 10 % of the games | v1 had never met one; it is built from my 128 real Defense runs |
| Starting bullets | always 0 | random in 20 % of the games | otherwise the bot almost never holds 10 bullets |
| Cost per round | 0.01 | 0.015 | a slightly stronger push to finish games |
| Anchor to the old bot's style | 0.2 | 0.15 | the old bot rarely saves up for a Machine Gun |

## How the final version was chosen

A copy was tested every 25,000 games. To be chosen it had to pass six checks: at most 10 % unfinished games, as strong as v1 against model B, as good as v1 at catching a reload, at least 80 % kills against a player who defends for 50 to 200 rounds, Machine Gun with 10 bullets against 0 in at least 95 %, and not more Defense than v1. Only two of the 25 versions passed everything; both played 1,000 more games per setting, and the slightly better one was kept (after 500,000 games).

## Result

| About 1,000 games per setting | v2 | v1 | Old bot |
|---|---|---|---|
| Win rate against model B | **.446** | .417 | .367 |
| Win rate against model A | **.403** | .383 | .284 |
| Kills a long Defense wall | **.957** | .318 | .527 |
| Share of Defense | .421 | .492 | .332 |
| 1 vs 1 against the old bot | **.674** | .599 | – |

**Limits:** it cannot adapt when I change my style, the Machine Gun is still rare in real games, and with five players it is about as strong as v1.
