"""
007 - Only one shall stand
==========================
A multi-round, simultaneous-decision game for 2, 3 or 5 players: you against 1, 2 or 4 bots.  Every round everybody
secretly picks one action at the same time; the last player alive wins.  This file starts the game: the window, then
Game Setup, matches, and saving every finished game.

File map
    play.py                            start: Game Setup -> match -> save the game
    game/
        rules.py                       LAYER 0 - what every action costs and who is out
        settings.py                    where the files are, command line options
        bots/                          THE BOTS
            old_bot.py                 Easy, Normal, Hard: solved game, your habits, memory, tuning
            neural_v1.py               the first network
            neural_v2.py               the second network
            Bot description.md         how the bots work and how they were trained
        screens/                       THE SCREENS of both looks
            table.py                   colours, letters, icons; the simple table and its buttons
            match.py                   your turn, the round animation, the match, replay, result
            menu.py                    sample game; the simple title page and Game Setup
        campfire/                      THE CAMPFIRE LOOK
            opening.py                 title page, paper with the rules, Game Setup
            scenery.py                 pixel letters, forest, friends, walk to the fire
            start_and_end.py           the friends say hello, "Are you ready?", farewell
            view.py                    the scene during a match
            acting.py                  what everybody does, and when
            buttons_and_notes.py       action buttons, notes, clock, speech bubbles
            shots_and_sounds.py        bullets, shields, Machine Gun; fire, crickets, claps

Command line
    python play.py              the campfire   (needs pygame; the Neural bots also need numpy)
    python play.py --classic    simple screens, as in version 15
    python play.py --help       all options
"""

import importlib
import os
import sys
import threading
import types

import pygame

from game.bots.neural_v1 import NN_RECORD_DIFFICULTY, NeuralStore
from game.bots.neural_v2 import NN2_RECORD_DIFFICULTY
from game.bots.old_bot import BotStore, apply_params, get_v2p, make_record
from game.campfire.start_and_end import play_farewell, play_opening
from game.campfire.view import LATE_GAMES
from game.rules import alive_players
from game.screens.match import game_over, mode_stats, replay_game, run_match
from game.screens.menu import menu, tutorial
from game.screens.table import Ctx, DIFF_LABEL, H, QuitGame, ReturnToMenu, W, load_fonts
from game.settings import GAMES_DIR, OPTS, ROOT, parse_args, unpack_assets

# ============================================================================
#  RE-TUNING THE OLD BOT AFTER A GAME
# ============================================================================
_RETUNE = {"thread": None, "done": False}


def retune_in_background(store_dir):
    """Start the after-game re-tuning in a background thread.

    The re-tuning re-scores every recorded game and takes several seconds, which would otherwise delay
    the game-over screen.  The thread works on a second copy of the package, because the tuning
    temporarily changes its variables and a game started meanwhile must not be disturbed.  The new
    values are applied when the next game starts.  It is not a daemon thread, so quitting waits until
    the result is saved.
    """
    old = _RETUNE["thread"]
    if old is not None and old.is_alive():
        old.join()

    def work():
        """Do the re-tuning on a second copy of the package."""
        try:
            package = types.ModuleType("game_copy")
            package.__path__ = [os.path.join(ROOT, "game")]
            sys.modules["game_copy"] = package
            bot = importlib.import_module("game_copy.bots.old_bot")
            store = bot.BotStore(store_dir)
            bot.update_params(store, store.records(), max_step=1)
            _RETUNE["done"] = True
        except Exception as err:  # tuning must never break the game
            print(f"[007] parameter update skipped: {err}", file=sys.stderr)

    _RETUNE["thread"] = threading.Thread(target=work, name="retune", daemon=False)
    _RETUNE["thread"].start()


# ============================================================================
#  ENTRY POINT
# ============================================================================
def main(argv=None):
    """Start the game."""
    args = parse_args(argv if argv is not None else sys.argv[1:])
    vars(OPTS).update(vars(args))
    if not args.classic:
        unpack_assets()
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("007 - Only one shall stand")
    try:
        pygame.key.stop_text_input()  # keep a Chinese / other input method from swallowing the hotkeys
    except Exception:
        pass
    ctx = Ctx(screen, load_fonts(), pygame.time.Clock())
    folder = args.games_folder or GAMES_DIR
    ctx.store = BotStore(os.path.join(folder, "old_bot"))
    ctx.nn_store = NeuralStore(os.path.join(folder, "neural_v1"))  # the networks do not learn: only the games are saved
    ctx.nn2_store = NeuralStore(os.path.join(folder, "neural_v2"))
    apply_params(ctx.store.load_params())  # tuned variables from the last training / game
    ctx.stats_old = BotStore.summary(ctx.store.records())
    ctx.stats_nn = BotStore.summary(ctx.nn_store.records())
    ctx.stats_nn2 = BotStore.summary(ctx.nn2_store.records())
    ctx.stats = ctx.stats_old
    cfg = {"opponents": args.mode, "difficulty": args.difficulty, "timer": args.timer}
    games = 0
    try:
        get_v2p()  # make sure the solved table is ready
        opening_start = "paper_back" if args.skip_tutorial else "title"
        if args.classic and not args.skip_tutorial:
            tutorial(ctx)
        while True:
            cfg = menu(ctx, cfg) if args.classic else play_opening(ctx, cfg, opening_start)
            opening_start = "paper_back"  # after a match the paper comes out on Game Setup
            while True:
                neural2 = cfg["difficulty"] == "neural2"
                neural = cfg["difficulty"] == "neural" or neural2
                store = (ctx.nn2_store if neural2 else ctx.nn_store) if neural else ctx.store
                ctx.stats = mode_stats(ctx, cfg)  # the game-over screen shows this mode's record
                ctx.cfg = dict(cfg)
                ctx.cfg["label"] = (
                    f"1 vs {cfg['opponents']} Bot{'s' if cfg['opponents'] > 1 else ''}"
                    f"  |  {DIFF_LABEL[cfg['difficulty']]}  |  {cfg['timer']}s"
                    + f"  |  game #{ctx.stats['games'] + 1}"
                    + "  |  Space = skip"
                )
                if _RETUNE["done"]:  # new values from the background retune
                    _RETUNE["done"] = False
                    apply_params(ctx.store.load_params())
                try:
                    players, rounds, history = run_match(ctx)
                except ReturnToMenu:
                    ctx.in_match = False
                    ctx.bot_names = {}
                    break
                games += 1
                # record the match and let every bot that played learn from it
                live = alive_players(players)
                rcfg = (
                    dict(cfg, difficulty=NN2_RECORD_DIFFICULTY if neural2 else NN_RECORD_DIFFICULTY) if neural else cfg
                )
                rec = make_record(
                    store.next_id(), rcfg, len(players), history, live[0]["id"] if len(live) == 1 else None
                )
                if ctx.last_mixes:
                    rec["mixes"] = ctx.last_mixes  # every bot's probabilities of every round (REPLAY)
                try:
                    store.add_game(rec)
                except OSError as err:
                    print(f"[007] could not save the game record / bot memory: {err}", file=sys.stderr)
                    rec = None
                if neural2:  # the network does not learn: record only
                    ctx.stats_nn2 = BotStore.summary(store.records())
                elif neural:
                    ctx.stats_nn = BotStore.summary(store.records())
                else:
                    retune_in_background(ctx.store.dir)  # takes seconds: runs in the background
                    ctx.stats_old = BotStore.summary(store.records())
                ctx.stats = mode_stats(ctx, cfg)
                res = game_over(ctx, players, rounds, rec, late=bool(ctx.view) and games % LATE_GAMES == 0)
                while res == "replay":
                    replay_game(ctx, rec)
                    res = game_over(ctx, players, rounds, rec)
                if res == "quit":
                    if ctx.view:
                        play_farewell(ctx)
                    return 0
                if res == "menu":
                    break
    except QuitGame:
        return 0
    finally:
        pygame.quit()


if __name__ == "__main__":
    sys.exit(main())
