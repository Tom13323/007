"""
Settings: where everything is, and the command line options
===========================================================
Every path starts at the folder of this project, never at a drive or a user name, so the game finds its files on any
computer as long as the folders stay together.
"""

import argparse
import os
import shutil
import tarfile

# ============================================================================
#  WHERE EVERYTHING IS
# ============================================================================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "assets")  # pictures, sounds and timetables (unpacked by the first start)
DATA = os.path.join(ASSETS, "data")
PACKED = os.path.join(
    ROOT, "docs", "v21", "007v21.tar.gz"
)  # the website's archive: it holds the same pictures and sounds
GAMES_DIR = os.path.join(ROOT, "my_games")  # your saved games; made by the first game, stays on your computer


def unpack_assets():
    """Fill the folder assets/ from the website's archive on the first start, so that nothing is stored twice."""
    if os.path.isdir(ASSETS):
        return
    print("[007] first start: unpacking pictures and sounds ...")
    part, inside = ASSETS + ".part", "assets/assets/"  # renamed at the end: a half-filled folder is never used
    shutil.rmtree(part, ignore_errors=True)
    with tarfile.open(PACKED) as tar:
        for member in tar:
            name = member.name[len(inside) :]
            if member.isfile() and member.name.startswith(inside) and ".." not in name:
                path = os.path.join(part, *name.split("/"))
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as f:
                    shutil.copyfileobj(tar.extractfile(member), f)
    os.rename(part, ASSETS)


# ============================================================================
#  COMMAND LINE OPTIONS
# ============================================================================
FAST_TIMER = 2  # Fast mode: seconds for every choice


def parse_args(argv):
    """Read the command-line options."""
    ap = argparse.ArgumentParser(description="007 - only one shall stand")
    ap.add_argument("--classic", action="store_true", help="simple screens instead of the campfire")
    ap.add_argument("--mode", type=int, choices=(1, 2, 4), default=4, help="number of opponents")
    ap.add_argument("--difficulty", choices=("easy", "normal", "hard", "neural", "neural2"), default="normal")
    ap.add_argument(
        "--timer",
        type=int,
        choices=(FAST_TIMER, 3, 5, 10),
        default=10,
        help=f"seconds for a choice; {FAST_TIMER} = Fast mode",
    )
    ap.add_argument("--skip-tutorial", action="store_true", help="start on Game Setup")
    ap.add_argument("--no-sound", action="store_true", help="no sounds")
    ap.add_argument("--games-folder", metavar="DIR", help="where your games are saved (default: my_games)")
    return ap.parse_args(argv)


# The options in force.  Until main() reads the real command line these are the defaults, taken from
# parse_args() itself so that there is only one list of options and default values.
OPTS = parse_args([])
