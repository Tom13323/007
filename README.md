# 007: Only one shall stand
Author: Tom13323

*How's your luck? Wanna gamble?* A game of simultaneous decisions: you against 1, 2 or 4 bots. Every round everyone secretly picks one action at the same time. The last player alive wins.

### ▶ [Play the campfire version](https://tom13323.github.io/007/v21/) (pixel art, animation, sound)
### ▶ [Play the classic version](https://tom13323.github.io/007/) (simple screens, loads fast)

No installation. Both have the same rules, bots and neural networks.

![The friends have just sat down at the campfire](docs/screenshot.png)

## How to play

007 is rock-paper-scissors with bullets. Shoot beats Reload, Defense beats Shoot, and Reload beats Defense (you gain a bullet, they gain nothing). You must Reload before you can Shoot, and everybody's bullets are public.

| Action | Key (classic website) | Cost and effect |
|---|---|---|
| Reload | 1 (R) | +1 bullet, defenseless |
| Shoot | 2 (S) | -1 bullet, attacks one player |
| Defense | 3 (D) | free, blocks Shoot and Bomb |
| Bomb | 4 (B) | -1 bullet for every living opponent, shoots at all of them |
| Reflect | 5 (E) | once per game; Shoot and Bomb bounce back and the attackers die |
| Machine Gun | 6 (M) | -10 bullets, goes through Defense and Reflect |

Two shots at each other cancel. Machine Gun against Machine Gun: both die. One more rule is hidden in the game.

**New here?** Click **Sample game**: five guided rounds that show you what to press.

## The bots

| Button | How it plays | Learns from your games? | How it was made |
|---|---|---|---|
| Easy, Normal, Hard | The old bot: the solved 2-player game, a model of your habits, and look-ahead with 3 and 5 players | yes | [Section 1](game/bots/Bot%20description.md#1-the-old-bot) |
| Neural v1 | A neural network, trained on 50,000 simulated games | no | [Section 2](game/bots/Bot%20description.md#2-neural-v1) |
| Neural v2 | A second network, 600,000 games, trained to break a player who only defends | no | [Section 3](game/bots/Bot%20description.md#3-neural-v2) |

How the bots work and how they were trained is explained in one document: **[Bot description](game/bots/Bot%20description.md)**.

After a match, **Replay** shows for every round how likely each bot was to choose each action.

## Run it on your computer

You need Python 3.9 or newer.

```
pip install -r requirements.txt
python play.py              # the campfire
python play.py --classic    # simple screens
python play.py --help       # all options
```

The first start unpacks the pictures and sounds from the website's archive into `assets/`. Your games are saved in `my_games/` on your computer (on the websites: in your browser). Nothing is sent anywhere.

## Map of the code

```
play.py                            START HERE: Game Setup -> match -> save the game
game/
├── rules.py                       THE RULES: what every action costs and who is out
├── settings.py                    where the files are, command line options
├── bots/                          THE BOTS
│   ├── Bot description.md         how the bots work and how they were trained
│   ├── old_bot.py                 Easy, Normal, Hard: solved game, your habits, memory, tuning
│   ├── neural_v1.py               the first network
│   └── neural_v2.py               the second network
├── screens/                       THE SCREENS of both looks
│   ├── table.py                   colours, letters, icons; the simple table and its buttons
│   ├── match.py                   your turn, the round animation, the match, replay, result
│   └── menu.py                    sample game; the simple title page and Game Setup
└── campfire/                      THE CAMPFIRE LOOK
    ├── opening.py                 title page, paper with the rules, Game Setup
    ├── scenery.py                 pixel letters, forest, friends, walk to the fire
    ├── start_and_end.py           the friends say hello, "Are you ready?", farewell
    ├── view.py                    the scene during a match
    ├── acting.py                  what everybody does, and when
    ├── buttons_and_notes.py       action buttons, notes, clock, speech bubbles
    └── shots_and_sounds.py        bullets, shields, Machine Gun; fire, crickets, claps
training/                          HOW THE BOTS WERE MADE
├── train_old_bot.py               solves the 2-player game, rebuilds the old bot's memory
├── train_neural_v1.py             the training of Neural v1
├── train_neural_v2.py             the training of Neural v2
└── train_shared.py                what both networks share: players, one game, PPO
neural_network_bot/                THE TWO TRAINED NETWORKS
├── neural_v1.npz
└── neural_v2.npz
single_file/                       THE SAME PROGRAMS IN ONE FILE EACH
├── 007-premode-pygame-v15_final.py     version 15: the classic look
└── 007-friends-pygame-v21_final.py     version 21: the campfire (to read; play it with play.py)
docs/                              THE TWO WEBSITES (GitHub Pages needs this name), see docs/Websites and Sounds.md
├── index.html, classic/           the classic version
└── v21/                           the campfire version
```

Every file begins with an explanation of what it does and which parts it has. `rules.py` knows nothing about bots or screens; the bots use it to look ahead, and the screens draw what it returns. To see how a round works, start with `resolve_round()` in `game/rules.py`, then `run_match()` in `game/screens/match.py`.

## Use of AI

Parts of the code and documentation were written with help from Claude (Anthropic), running in Claude Code, under my direction. The first drawings of the friends were made with ChatGPT and then redrawn for the game.

## Credits

- Built with [pygame](https://www.pygame.org) (LGPL) and [NumPy](https://numpy.org) (BSD). The networks were trained with [PyTorch](https://pytorch.org). [pygbag](https://github.com/pygame-web/pygbag) runs the campfire version in the browser.
- Sounds: listed in [Websites and Sounds](docs/Websites%20and%20Sounds.md)

## Licence

MIT License. See `LICENSE`.
