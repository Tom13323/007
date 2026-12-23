# Neural v2

The second network, trained on 2026-12-19 over **600,000 simulated games** (2.6 hours). The goal: **use the Machine
Gun against a player who only defends, and still catch players while they reload**, which was the strength of
[Neural v1](neural-v1.md).

- Weights: `REINFORCED_BOT/v2/models/reinforced_bot_v2.npz`
- Code that plays it: `007-premode-pygame-v15.py` (class `NetBot2`)
- The training scripts and my game records are not in this repository. This page describes what they did.

The method is the same as for v1: two copies of me, a warm start from the old bot, then PPO. This page is about
what changed and why.

## 1. What changed from v1

| | v1 | v2 | Why |
|---|---|---|---|
| Real games used | 115 | 396 | I had played more |
| Simulated games | 50,000 | 600,000 | |
| Inputs | 124 | 154 | see below |
| Opponent that only defends | none | 10 % of the games | v1 had never met one |
| Starting bullets | always 0 | random in 20 % of the games | otherwise the bot almost never holds 10 bullets, so it cannot learn what they do |
| Cost per round | 0.01 | 0.015 | a slightly stronger push to finish games |
| Anchor to the old bot's style | 0.2 | 0.15 | the old bot rarely saves up for a Machine Gun, so v2 needed more freedom |
| Checks before a version may be chosen | 1 | 6 | see section 4 |

**The new inputs**

- **Defense streak as s / (s + 5).** v1 counted it only up to 5, so 6 rounds and 60 rounds of Defense looked the
  same. The new number keeps growing (5 rounds = 0.5, 20 = 0.8, 100 = 0.95) but never passes 1.
- **Round number as r / (r + 20)**, for the same reason.
- **Recent moves of every player.** Each older round counts 7 % less, so the bot can notice when someone changes
  their style during a game.

## 2. The opponents

| Seat | Player |
|---|---|
| "Me" | model A 65 %, the turtle 10 %, another bot 25 % |
| Every other seat | the current network 45 %, an older copy 30 %, the old bot on Hard with my saved habits 25 % |

**The turtle** plays the long Defense runs that v1 could not break. It is built from my 128 real Defense runs of 5
or more rounds: collect a few bullets, defend for as long as one of those runs lasted, and end the run the way I did
(81 % of the time with a Reload). In a third of its games it defends for 50 to 200 rounds.

20 games in which I tested the bots with very long Defense runs were kept out of models A and B. They were not my
normal play.

## 3. Why these settings

| Setting | Value | Why |
|---|---|---|
| Win / loss / everyone left dies together | +1 / −1 / 0 | only winning counts |
| Unfinished after 60 rounds | −1 | v1: a mild penalty teaches stalling |
| Discount | 1.0 | v1: a discount teaches stalling |
| Cost per round | 0.015 | a first run used 0.15 by mistake. Dying quickly then scored better than winning a long game, and the bot became weaker, so that run was stopped |
| Entropy bonus | 0.02 | unchanged: stay hard to predict |
| Random starting bullets | 0–9 in 15 % of the games; 0–4 with Reflect used or unused in 5 % | makes rare positions common. All tests start normally |
| Network size | 256, 256 | unchanged. The problem was what v1 had seen, not its size |
| Learning rate, clip, λ, passes, batch | 0.0003, 0.2, 0.95, 4, 1024 | common values for PPO, not tuned for 007 |

## 4. How the final version was chosen

A copy was saved and tested every 25,000 games. To be chosen, it had to pass all six checks:

| Check | Rule |
|---|---|
| Unfinished 5-player games | at most 10 % |
| Win rate against model B | not worse than v1 (0.02 tolerance) |
| Catching me while I reload | not worse than v1 (0.02 tolerance) |
| Killing a player who defends for 50–200 rounds | at least 80 % of the games |
| Machine Gun with 10 bullets against 0 | at least 95 % |
| Share of Defense | not more than v1 (0.02 tolerance) |

Only two of the 25 saved versions passed everything. Both played 1,000 more games per setting, and the slightly
better one was kept: the version after 500,000 games.

![What changed during training](figures/v2_training_curves.png)

Most of the improvement came in the first 25,000 games. After that the results mostly move up and down with luck.

## 5. Results

About 1,000 games per setting. Luck moves a win rate by about ±0.015.

| | v2 | v1 | Old bot |
|---|---|---|---|
| Win rate against model B | **.446** | .417 | .367 |
| Win rate against model A | **.403** | .383 | .284 |
| Kills a long Defense wall | **.957** | .318 | .527 |
| Dies while reloading (model A), per reload | .156 | .145 | **.174** |
| Share of Defense | .421 | .492 | .332 |
| Unfinished after 60 rounds | .014 | .034 | .004 |
| 1 vs 1 against the old bot | **.674** | .599 | – |

![v2 compared with v1 and the old bot](figures/v2_vs_previous_bots.png)

In the charts, "you" means me, the player the two models imitate.

## 6. Against the real me

The tests above use models of me. These are my real games, counted on 2026-12-22:

| My win rate | Old bot (Hard) | Neural v1 | Neural v2 |
|---|---|---|---|
| 1 vs 1 | 44 % (15 of 34) | 26 % (8 of 31) | 48 % (14 of 29) |
| 1 vs 4 | 27 % (39 of 144) | 20 % (35 of 179) | 27 % (41 of 150) |

So v2 did **not** turn out harder for me than v1, although it scored better in most tests. I played these games at
different times, and the old bot's games include earlier versions of the game, so this is not a clean comparison.
It still points to the main limit: the network learned to beat a copy of how I used to play.

## 7. Limits

- It cannot adapt when I change my style, because it does not learn between games.
- The Machine Gun is still rare in real games: a bot fired one in 1 of 179. It is reliable only when the opponent
  has 0 bullets.
- With five players it is about as strong as v1 in the tests. The gain came from games with two and three players.
- With three players left and me holding the most bullets, its shots often go to the other bots instead of to me.
