# 007 v15: website version

The same game as `007-premode-pygame-v15.py`, rewritten in JavaScript so it runs in any browser: no installation
and no server. Open `index.html` (double-click it) to play, or go to https://tom13323.github.io/007/.

## Files

| File | What |
|---|---|
| `index.html` | the page |
| `js/core.js` | rules, solved 2-player game, opponent model, old bot, learning, re-tuning, neural networks |
| `assets/forest_bg.png` | background of the title page |
| `js/ui.js` | the screens (canvas, 1280 x 720), same layout and controls as the pygame game |
| `js/v2p.js` | the 676 solved values of the 2-player game (exported) |
| `js/v15data.js` | the weights of Neural v1 and v2 and the script of the sample game (exported) |
| `version.json` | fingerprints of the game file and the networks this website was made from |

Everything is calculated in the visitor's browser. Game records and the bots' memory are saved in its
`localStorage`. The old bots learn from each visitor's games; the neural networks do not.

Differences from the desktop game:

- QUIT on the game-over screen returns to the title page, because a web page cannot close itself.
- The probabilities shown in REPLAY are kept only until the next game, because browser storage is small.

## Same results as the Python game

```
python docs/tools/export_from_python.py    # writes the exported files and the expected results (tests/cases/)
node docs/tests/run_tests.js               # compares the JavaScript with them
```

After any change to the game, run both again. `run_tests.js` fails if the game file or a network no longer matches
`version.json`.

The tests compare the rules engine, the solved 2-player mixes for every position, the position scores, every
decision of the old bot and of both networks in recorded games, the learned memory and the re-tuning. Numbers must
agree to 1e-9. For the networks it is 1e-4, because Python calculates them with 32-bit numbers.

`tests/cases/` contains real game records and stays private (it is in `.gitignore`). Without it, only the checks of
`version.json` and the sample game run. `export_from_python.py --site-only` works without game records.

## Test options

Add them to the address, for example `index.html?autoplay=1&fast=1`: `autoplay=1` (a scripted player), `fast=1`,
`skiptutorial=1`, `storage=memory` (save nothing), `mode=1|2|4`, `difficulty=easy|normal|hard|neural|neural2`,
`timer=2|3|5|10`, `seed=N`, `page=2`, `mouse=x,y`, `timerframes=1` and `hold=gameover` (for headless screenshots).
