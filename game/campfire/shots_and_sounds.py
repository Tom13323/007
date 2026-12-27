"""
CAMPFIRE - SHOTS AND SOUNDS
===========================
    SOUNDS    crickets and fire in the background, claps, and one sound for each kind of shot
    SHOTS     bullets, shields, hits and the Machine Gun in crayon (a part of CampView)
"""

import os
import random
import sys

import pygame

from ..screens.table import ACT_COLOR, C_RED, lerp, lerp_col
from ..settings import ASSETS, OPTS
from .buttons_and_notes import ACT_ART
from .scenery import pic, put

# ============================================================================
#  SOUNDS
# ============================================================================
# A computer without sound just stays silent.  --no-sound switches everything off.
FIRE_VOLUME, CRICKET_VOLUME = 0.13, 0.06  # background sounds: 0 = silent, 1 = as loud as the files
# the shots: (file in assets/sounds/, volume); "" = silent
SHOT_SOUNDS = {
    "bomb": ("bomb.ogg", 1.0),
    "block": ("block.ogg", 0.9),
    "out": ("out.ogg", 0.9),
    "mg": ("mg.ogg", 0.8),
    "shoot": ("shoot.ogg", 0.8),
    "reflect": ("reflect.ogg", 0.8),
}  # reflect is shoot backwards
_SOUNDS = {}


def play_sound(name, volume=0.8, background=False):
    """Play a sound of assets/sounds/ (background: only load it); a computer without sound just stays silent."""
    if OPTS.no_sound:
        return None
    if name not in _SOUNDS:
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            if pygame.mixer.get_num_channels() < 24:  # claps and shots over the background
                pygame.mixer.set_num_channels(24)
            _SOUNDS[name] = pygame.mixer.Sound(os.path.join(ASSETS, "sounds", name))
        except (pygame.error, OSError, NotImplementedError) as err:
            print(f"[007] no sound ({err})", file=sys.stderr)
            _SOUNDS[name] = None
    if _SOUNDS[name]:
        _SOUNDS[name].set_volume(volume)
        if volume and not background:
            _SOUNDS[name].play()
    return _SOUNDS[name]


def background(number, name, volume):
    """Let a background sound run in a loop (volume 0: fade it out).  number = its own channel, 0 or 1."""
    sound = play_sound(name, volume or 1.0, True)
    if not sound:
        return
    pygame.mixer.set_reserved(2)  # short sounds never take these channels
    channel = pygame.mixer.Channel(number)
    if volume and not channel.get_busy():
        channel.play(sound, loops=-1, fade_ms=1500)
    elif not volume and channel.get_busy():
        channel.fadeout(1500)


# ============================================================================
#  SHOTS
# ============================================================================
class Shots:
    """The part of CampView that draws the shots planned by build_schedule()."""

    def effects(self, sched, t):
        """Crayon versions of the pieces planned by build_schedule (same times, same places)."""
        kind_of = {ACT_COLOR[a]: n for a, n in ACT_ART.items()}
        for it in sched:
            f = (t - it["t0"]) / it["dur"]
            if not 0 <= f <= 1:
                continue
            if it["k"] in ("bullet", "beam"):
                (x0, y0), (x1, y1) = ((v / 2 for v in it[k]) for k in ("p0", "p1"))
                if it["k"] == "beam":
                    put(self.s, self.beam(round(x0), round(y0), round(x1), round(y1), min(4, int(f * 5))), 0, 0)
                    continue
                for j in range(6, 0, -1):  # a chalk trail, bright enough for the dark ground
                    if f > 0.05 * j:
                        x, y = round(lerp(x0, x1, f - 0.05 * j)), round(lerp(y0, y1, f - 0.05 * j))
                        size = 3 if j < 3 else 2
                        pygame.draw.rect(
                            self.s,
                            lerp_col(it["col"], (74, 52, 70), 0.12 * j),
                            (x - size // 2, y - size // 2, size, size),
                        )
                self.art(self.halo(f"bullet{kind_of.get(it['col'], 3)}"), lerp(x0, x1, f), lerp(y0, y1, f))
                continue
            x, y = (v / 2 for v in it["p"])
            if it["k"] == "ring":
                self.art(f"ring{min(4, int(f * 5))}", x, y, 1 - f**3)
            elif it["k"] == "burst":
                self.art(self.tint(f"hit{min(4, int(f * 5))}", it["col"]), x, y, 1 - f * f)
            elif it["k"] == "shield":  # on the side the bullet came from
                src = next(
                    (
                        b["p0"]
                        for b in sched
                        if b["k"] == "bullet" and b["p1"] == it["p"] and abs(b["t0"] + b["dur"] - it["t0"]) < 1e-6
                    ),
                    None,
                )
                dx, dy = (src[0] - it["p"][0], src[1] - it["p"][1]) if src else (1, 0)
                im = pic(f"paper/arc{2 if it['col'] == ACT_COLOR['reflect'] else 1}{min(2, int(f * 3))}")
                turn = (0 if dx >= 0 else 180) if abs(dx) >= abs(dy) else (90 if dy < 0 else 270)
                ox, oy = {0: (25, 0), 180: (-25, 0), 90: (0, -30), 270: (0, 26)}[turn]
                self.art(
                    pygame.transform.rotate(im, turn) if turn else im, x + ox, y + oy, 1 - f * f
                )  # quarter turns keep the pixels

    def halo(self, name):
        """A crayon drawing with a cream edge, so that it stands out on the dark ground."""
        key = ("halo", name)
        if key not in self.cache:
            src = pic("paper/" + name)
            edge = pygame.mask.from_surface(src).to_surface(setcolor="#fff3d6", unsetcolor=(0, 0, 0, 0))
            im = pygame.Surface((src.get_width() + 2, src.get_height() + 2), pygame.SRCALPHA)
            for dx, dy in ((0, 1), (2, 1), (1, 0), (1, 2)):
                im.blit(edge, (dx, dy))
            im.blit(src, (1, 1))
            self._keep(key, im)
        return self.cache[key]

    def tint(self, name, col):
        """A crayon drawing in another colour."""
        if col == C_RED:
            return name
        key = ("tint", name, col)
        if key not in self.cache:
            self._keep(
                key,
                pygame.mask.from_surface(pic("paper/" + name), 60).to_surface(setcolor=col, unsetcolor=(0, 0, 0, 0)),
            )
        return self.cache[key]

    def beam(self, x0, y0, x1, y1, k):
        """The Machine Gun: a thick crayon stroke stamped pixel by pixel along its path (made once)."""
        key = ("beam", x0, y0, x1, y1, k)
        if key not in self.cache:
            r, im = random.Random(k), pygame.Surface((640, 360), pygame.SRCALPHA)
            n, half = max(abs(x1 - x0), abs(y1 - y0), 1), (2, 4, 5, 4, 2)[k]
            steep = abs(y1 - y0) > abs(x1 - x0)
            for i in range(n + 1):
                x, y = round(lerp(x0, x1, i / n)), round(lerp(y0, y1, i / n))
                for d in range(-half, half + 1):
                    if d == 0 or r.random() < 1.15 - abs(d) / (half + 1):
                        im.set_at(
                            (x + d, y) if steep else (x, y + d),
                            "#fff3e2" if d == 0 else r.choice(("#f0545a", "#e0434c", "#f0545a")),
                        )
            self._keep(key, im)
        return self.cache[key]
