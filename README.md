# 007: Only one shall stand
Author: Tom13323

## ▶ [Play the pixel art version (v21)](https://tom13323.github.io/007/v21/): a campfire, animated characters and sound

## ▶ [Play the classic version (v15)](https://tom13323.github.io/007/): clean and simple screens, loads fast

No installation. The classic version is version 15: the same rules, bots and neural networks as the desktop game.
Version 21 is version 15 with pixel art, animation and sound added; the gameplay is the same (only the keys are now 1 to 6, and there is an optional 2-second Fast mode).

*How's your luck? Wanna gamble?*

A multi-round, simultaneous-decision game: you against 1, 2 or 4 bots. Every round, everyone secretly picks
one action at the same time. The last player alive wins.

## How to play

At its core 007 is rock-paper-scissors with bullets. Shoot beats Reload (a reloading player is defenseless),
Defense beats Shoot (the shot is blocked), Reload beats Defense (you gain a bullet, they gain nothing). You
must Reload before you can Shoot, and everyone's bullets are public, so the others can guess what you can afford.

| Key | Action | Cost and effect |
|---|---|---|
| R | Reload | +1 bullet, defenseless |
| S | Shoot | -1 bullet, attack one player |
| D | Defense | free, blocks Shoot and Bomb |
| B | Bomb | -(living players - 1) bullets, shoots everyone else |
| E | Reflect | once per game; Shoot and Bomb bounce back and the attackers die |
| M | Machine Gun | -10 bullets, goes through Defense and Reflect |

Two shots at each other cancel. Machine Gun against Machine Gun: both die. One more rule is hidden in the game.

**New here?** Press **Sample game** on the Instruction page: a guided five-round game that shows you what to press.

## Five opponents

| Button | What plays | Learns from your games? | How it was made |
|---|---|---|---|
| Easy, Normal, Hard | The old bot: a solved 2-player game, a model of your habits, and look-ahead for 3 and 5 players | Yes, after every game | [training/old-bot.md](training/old-bot.md) |
| Neural v1 | A neural network trained with PPO on 50,000 simulated games | No | [training/neural-v1.md](training/neural-v1.md) |
| Neural v2 | A second network, 600,000 games, trained to break a player who only defends | No | [training/neural-v2.md](training/neural-v2.md) |

Each of these three documents explains how the bot was built or trained, why each setting was chosen, how it was
tested, and where it is still weak.

## New in version 15

- **Two neural networks** to play against, in the desktop game and on the website.
- **Replay with probabilities.** After a game, press REPLAY: every round shows how likely each bot was to choose
  each action, and for Shoot and Machine Gun how likely each target was. The move it made is highlighted.
- **Sample game**, the guided first game.

## Run it on your computer

You need Python 3.

```
pip install -r requirements.txt
python 007-premode-pygame-v15.py               # play
python 007-premode-pygame-v15.py --selftest    # check the rules, the solver, the bots and the networks
```

`requirements.txt` installs pygame and numpy. Only the neural networks need numpy; without it their buttons are
grey and the rest works.

In the game, Space skips the animation of a round. Options: `--mode 1|2|4`,
`--difficulty easy|normal|hard|neural|neural2`, `--timer 2|3|5|10`, `--skip-tutorial`, `--data-dir DIR`.

Your game records stay on your computer (on the website: in your browser). Nothing is sent anywhere.

## Where things are

| Path | What |
|---|---|
| `007-premode-pygame-v15.py` | The game: rules, bots, networks, screens (current version) |
| `REINFORCED_BOT/models/reinforced_bot.npz` | Neural v1, the trained weights |
| `REINFORCED_BOT/v2/models/reinforced_bot_v2.npz` | Neural v2, the trained weights |
| `training/` | How the three kinds of bot were made |
| `007-train-bot.py` | Re-tunes the old bot from your recorded games. The game runs it after every match |
| `docs/` | The website (JavaScript) |

Keep the folders as they are: the game looks for the two networks in `REINFORCED_BOT/`.

## How the website is tied to the game

The website is a JavaScript port, so it could drift away from the Python game. Three things prevent that:

1. `docs/tools/export_from_python.py` reads the solved table, both networks and the sample game straight out of
   `007-premode-pygame-v15.py` and the `.npz` files.
2. `docs/version.json` stores a fingerprint of the game file and of both networks.
3. `docs/tests/run_tests.js` fails if a fingerprint no longer matches. With recorded games available, it also
   checks that both versions compute the same bot decisions.

## Use of AI

Parts of the code and documentation were written with help from Claude (Anthropic), running in Claude Code,
under my direction.

## Credits

- Built with [pygame](https://www.pygame.org) (LGPL) and [NumPy](https://numpy.org) (BSD).
- The networks were trained with [PyTorch](https://pytorch.org).

## Licence

MIT License. See `LICENSE`.
