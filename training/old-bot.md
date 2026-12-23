# The old bot (Easy, Normal, Hard)

This bot has no neural network. Most of it is **calculated** from the rules, and a smaller part **learns** from
the games you play against it. It has three parts:

| Situation | What it does |
|---|---|
| One opponent left | Plays the solved 2-player game, then leans toward your habits |
| Two or more opponents left | Predicts every opponent, tries each of its own moves against samples of those predictions, and scores the results |
| After every game | Updates its memory of you and re-tunes two numbers |

The code is in `007-premode-pygame-v15.py` (class `ThinkingBot`) and `007-train-bot.py`.

## 1. The solved 2-player game

**The position.** With two players, everything that matters is: my bullets, your bullets, whether I still have
Reflect, whether you still have it. Bullets are counted from 0 to 12, which gives 13 × 13 × 2 × 2 = **676 positions**.

**The value V.** Each position gets one number: +1 = I surely win, 0 = even, −1 = I surely lose. For example, with
Reflect unused on both sides, 1 bullet against 0 is worth +0.21, and 10 against 0 is worth +1, because nothing
stops the Machine Gun.

**One position is a small table.** The rows are my actions, the columns are yours. A cell holds the result if the
round ends the game, and otherwise 0.985 × V of the next position. This is 1 bullet against 1, both with Reflect:

| me \ you | Reload | Defense | Shoot | Reflect |
|---|---|---|---|---|
| **Reload** | 0.000 | +0.066 | −1 | +0.132 |
| **Defense** | −0.066 | 0.000 | +0.207 | +0.046 |
| **Shoot** | +1 | −0.207 | 0.000 | −1 |
| **Reflect** | −0.132 | −0.046 | +1 | 0.000 |

**From the table to probabilities.** Linear programming finds the mix whose worst case is as good as possible. Here
that is Reload 16 %, Defense 79 %, Shoot 5 %. Whatever you do against this mix, you cannot do better than 0 on average.

**How V is found.** A cell needs V of the next position, which needs V of its own next positions. So all values
start at 0, every position is solved again and again, and each new value is stored (value iteration). After 101
sweeps no value changes by more than 0.0002. The result is stored in the game file.

## 2. The model of you

A perfect-play mix is safe, but it does not punish habits. So each bot counts what you do, grouped by your
bullets, your last move, and how many rounds in a row you have defended. From these counts it predicts your next
move and leans toward the best answer.

The lean has a limit: if the new mix could lose more than a fixed amount against a perfect opponent (`tol`), the
bot leans less until it is back within the limit.

## 3. Three and five players

There is no table for this case. The bot instead:

1. predicts each opponent's move, from its solved 2-player mix against the opponent's richest rival, blended with
   what that opponent has really done;
2. draws 60 to 160 combinations of everyone's moves from these predictions (Monte Carlo);
3. plays each of its own moves against every combination with the real rules;
4. scores each result. If two players are left, the score comes from V. Otherwise it is a hand-written formula:
   fewer rivals, own bullets and an unused Reflect are good; rivals with many bullets are bad;
5. turns the average scores into probabilities and draws its move.

## 4. What it learns after every game

- **Your moves** are added to its memory of you. Older games fade by 3 % per game.
- **Its own moves** get credit or blame. If a move in some situation came before a loss, it becomes a little less
  likely there; before a win, a little more likely. The change is at most 35 %.
- **Two numbers are re-tuned** on your recorded games: how strongly it believes its first guess about your
  Defense runs (`STREAK_PRIOR_WEIGHT`), and how much that guess counts as evidence (`PATTERN_ROUNDS`). Each moves
  by at most one small step per game, and only if the recorded games show a clear gain.

## 5. Why these settings

| Setting | Value | Why |
|---|---|---|
| Discount per round | 0.985 | winning sooner is a little better, and the values settle |
| Bullets counted up to | 12 | the Machine Gun needs 10, so more bullets change little; this keeps the table small |
| Chance that you defend again after 1 / 2 / 3 / 4+ Defenses | 50 / 33 / 15 / 5 % | my own estimate of how people play. Real games correct it |
| Extra value of a bullet while the bot keeps defending | 0.04 per round, at most 3 rounds | pushes the bot out of long Defense runs. In tests it cost about 3 points of win rate against simple bots |
| No Defense or Reflect when every opponent has 0 bullets | always | nobody can attack, so both would waste the round |
| Largest change from past games | ±35 % | blaming every late move of a lost game is crude, so one game must not change much |

The difficulty levels change four numbers:

| | Easy | Normal | Hard |
|---|---|---|---|
| Random mistakes | 35 % | 3 % | 0 |
| How strongly it uses your habits (`exploit`) | 0 | 0.5 | 0.85 |
| How much risk it may take for that (`tol`) | 0 | 0.12 | 0.30 |
| How random its choice between good moves is, 3+ players (`tau`) | 0.45 | 0.12 | 0.05 |

## 6. How strong it is

2-player test games, 200 per cell. The score is wins plus half of the draws, so 0.5 is even. Luck moves it by about ±0.035.

| Opponent | Hard | Normal | Easy |
|---|---|---|---|
| Random moves | 0.735 | 0.69 | 0.645 |
| A scripted "sensible human" | 0.63 | 0.535 | 0.52 |
| My previous bot (v8) | 0.77 | 0.71 | 0.66 |
| Always Defense, or always Reload | 1.00 | 1.00 | 1.00 |

## 7. Limits

- The scoring formula for 3 and 5 players was written by hand and never fitted to games. This is the weakest part.
- It looks only one round ahead when three or more players are alive.
- The solved table is optimal only for two players, and only with bullets counted up to 12.
- With few recorded games, its memory of you is almost empty and the estimates above do most of the work.

These limits are why I tried neural networks next: [Neural v1](neural-v1.md).
