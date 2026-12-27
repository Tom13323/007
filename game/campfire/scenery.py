"""
CAMPFIRE - THE SCENERY
======================
The pictures behind everything at the campfire.  All of it is drawn at 640x360 and doubled to the window size.

    PIXEL LETTERS      the letters of all papers, stored as numbers: thin, bold and large
    PICTURES           loading a picture of assets/ and putting it on the canvas
    NIGHT FOREST       sky, stars, moving plants and the far fire (behind the title page and the papers)
    FRIENDS            who sits at the fire (drawn by lot), and how they sit, blink and wave
    WALK AND CAMP      the player walks through the forest, sits down, and the fire burns (class Journey)
"""

import json
import math
import os
import random
from bisect import bisect_right
from functools import lru_cache
from math import sin, tau
from pathlib import Path

import pygame

from ..settings import ASSETS, DATA, GAMES_DIR

# ============================================================================
#  PIXEL LETTERS
# ============================================================================
# Thin (mode 0), bold (1), large (2) and large bold (3).  No smoothing, every letter on one straight line and
# always drawn the same way, so small text stays easy to read.
LETTER_COLOR = "#1f2340"
# One byte per column, low bit is the top.  Capitals and digits use rows 0-6, small letters 2-6, tails row 7-8.
font = {}


def glyphs(chars, cols, into=font):
    """Store letters: each one is a word of hexadecimal numbers, one number per column."""
    assert len(chars) == len(cols.split()), chars
    for c, v in zip(chars, cols.split()):
        into[c] = [int(v[i : i + 3], 16) for i in range(0, len(v), 3)] if v[0] == "x" else list(bytes.fromhex(v))


glyphs(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "7e0909097e 7f49494936 3e41414122 7f4141413e 7f49494941 7f09090901 3e41414979 7f0808087f 417f41 2040413f 7f08142241 7f40404040 7f020c027f 7f0408107f 3e4141413e 7f09090906 3e4151215e 7f09192946 2649494932 01017f0101 3f4040403f 0f3040300f 3f4038403f 6314081463 0708700807 6151494543",
)
glyphs(
    "abcdefghijklmnopqrstuvwxyz",
    "2054545478 7f44444438 3844444428 384444447f 3854545458 087e0901 18a4a4a47c 7f04040478 7d 80847d 7f10284400 417f40 7c04780478 7c04040478 3844444438 fc24242418 18242424fc 7c080404 4854545424 043f4424 3c4040407c 1c2040201c 3c4030403c 4428102844 1ca0a0a07c 4464544c44",
)
glyphs(
    "0123456789",
    "3e4141413e 427f40 6251494946 2241494936 1814127f10 2745454539 3e49494932 0171090503 3649494936 264949493e",
)
glyphs(
    " +-,:!&.()>",
    "000000 0808 3e0808 08080808 8060 6c 5f 3649552250 60 1c2241 41221c 41221408".replace("0808 3e0808", "08083e0808"),
)
glyphs("/_?'=[]%#", "6010080403 80808080 0201510906 03 14141414 7f4141 41417f 6313086463 147f147f14")
font["k"] = [0x7F, 0x10, 0x28, 0x44]
# Letters whose gaps would close when the strokes get twice as wide.
heavy = {}
glyphs(
    "GMWmw&%#",
    "1c3e6341497978 7f7f0e1c0e7f7f 3f7f703c707f3f 7c7c047c7c047c78 3c7c40787c407c3c 367f49597f2670 63331804 1b 147f7f147f7f14".replace(
        "63331804 1b", "6373180c6763"
    ),
    heavy,
)


def columns(c, mode):
    """The columns of one letter in this weight."""
    a = font[c]
    if mode != 1:
        return a
    if c in heavy:
        return heavy[c]
    return [u | v for u, v in zip(a + [0], [0] + a)]


def grid(text, mode):
    """The letters as a set of (x, y) points and their width."""
    dots = set()
    x = 0
    for c in text:
        a = columns(c, mode)
        dots |= {(x + u, v) for u, b in enumerate(a) for v in range(8) if b >> v & 1}
        x += len(a) + 1
    return dots, max(0, x - 1)


def pen(s, x, y, text, mode=0, center=False, col=LETTER_COLOR):
    """Draw text with its top left (or top middle) at x, y.  Returns the width."""
    dots, width = grid(text, mode)
    if mode >= 2:  # twice as large; slanted strokes get their corners filled
        big = set()
        for u, v in {(a + i, b + j) for a, b in dots for i in (-1, 0, 1) for j in (-1, 0, 1)}:
            e = (u, v) in dots
            t, l, r, b = ((u + i, v + j) in dots for i, j in ((0, -1), (-1, 0), (1, 0), (0, 1)))
            for i, j, on in (
                (0, 0, t if l == t != b and l != r else e),
                (1, 0, r if t == r != l and t != b else e),
                (0, 1, l if l == b != t and l != r else e),
                (1, 1, r if b == r != l and b != t else e),
            ):
                if on:
                    big.add((2 * u + i, 2 * v + j))
        dots, width = big, 2 * width
        if mode == 3:
            dots, width = {(u + i, v + j) for u, v in big for i in (0, 1) for j in (0, 1)}, width + 1
    if center:
        x -= width // 2
    for u, v in dots:
        s.set_at((x + u, y + v), col)
    return width


@lru_cache(512)
def lettering(text, mode=0, color=LETTER_COLOR):
    """Return the finished picture of a text.  Letters the pixel alphabet does not have are drawn with a font of the computer."""
    if all(c in font for c in text):
        s = pygame.Surface(
            (max(1, grid(text, mode)[1] * (2 if mode >= 2 else 1) + (mode == 3)), 12 if mode < 2 else 22),
            pygame.SRCALPHA,
        )
        pen(s, 0, 2, text, mode, col=color)
        return s
    # An error message may contain letters outside the English alphabet: then a font of the computer is used.
    # On some Windows computers pygame's own font search fails, so look at the files first.
    fonts = os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts")
    face = next(
        (f for f in (os.path.join(fonts, n) for n in ("simhei.ttf", "msyh.ttc", "arial.ttf")) if os.path.isfile(f)),
        None,
    )
    if not face:
        try:
            face = pygame.font.match_font("notosanscjk,simhei,microsoftyahei,arial")
        except Exception:
            face = None
    return pygame.font.Font(face, 11).render(text, False, color)


# ============================================================================
#  PICTURES
# ============================================================================
A = Path(ASSETS)


@lru_cache(None)
def pic(name):
    """A picture of the folder assets/, loaded once.  name = 'folder/file' without .png."""
    return pygame.image.load(A / (name + ".png")).convert_alpha()


def clamp(t):
    """Keep a number between 0 and 1."""
    return max(0, min(t, 1))


def ease(t):
    """Shape a movement so that it starts and stops softly."""
    t = clamp(t)
    return t * t * (3 - 2 * t)


def put(s, im, x, y, alpha=1, center=False, area=None):
    """Put a picture on a surface, by its corner or its centre, also partly transparent or only a piece of it."""
    if alpha <= 0:
        return
    if isinstance(im, str):
        im = pic(im)
    if center:
        x -= im.get_width() // 2
        y -= im.get_height() // 2
    if alpha < 1:
        im.set_alpha(round(alpha * 255))
    s.blit(im, (round(x), round(y)), area)
    if alpha < 1:
        im.set_alpha(255)


@lru_cache(None)
def ink(txt, size=15, color="#1F2340"):
    """Return a text in the bold pixel letters."""
    return lettering(txt, 1, color)


# ============================================================================
#  NIGHT FOREST
# ============================================================================
NAVY = "#0B0E2A"


def solid(size, color):
    """Return a surface filled with one colour."""
    out = pygame.Surface(size, pygame.SRCALPHA)
    out.fill(color)
    return out


@lru_cache(None)
def dot(color):
    """Return a single coloured pixel (made once per colour)."""
    return solid((1, 1), color)


def dither(im, steps):
    """Return a picture at several strengths, from invisible to complete, as dot patterns instead of transparency."""
    # Built once at load. Doubling the mask avoids a per-frame pixel loop.
    frames = []
    for i in range(steps + 1):
        tile = solid(im.get_size(), (255, 255, 255, 0))
        for y, row in enumerate(((0, 8, 2, 10), (12, 4, 14, 6), (3, 11, 1, 9), (15, 7, 13, 5))):
            for x, b in enumerate(row):
                if b * steps < i * 16:
                    tile.set_at((x, y), "white")
        n = 4
        while n < max(im.get_size()):
            tile.blit(tile.copy(), (n, 0))
            tile.blit(tile.copy(), (0, n))
            n *= 2
        f = im.copy()
        f.blit(tile, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        frames.append(f)
    return frames


class Night:
    """The night forest behind the title page and the papers."""

    def __init__(self, seed):
        """Prepare the stars, the plants that move in the wind, and the light of the far fire."""
        r = random.Random(seed)
        self.r = r
        self.bg = pic("scene_forest/forest_native").convert()
        self.stars = [
            (x, y, r.uniform(2, 7), r.random(), r.uniform(1, 2.6))
            for x, y in json.loads((Path(DATA) / "stars.json").read_text())
        ]
        self.dark = solid((640, 360), NAVY)
        self.fade = dither(self.dark, 4)
        self.frame = 0
        self.change = 0
        self.nextSpark = 0.35
        self.sparks = []
        self.flash = [r.uniform(6, 12), r.uniform(6, 12)]
        self.wind = r.uniform(7, 12)
        self.plants = []
        for x, y, w, h in [
            (3, 229, 55, 45),
            (66, 248, 47, 51),
            (116, 15, 54, 33),
            (134, 277, 35, 22),
            (193, 262, 25, 35),
            (238, 188, 53, 17),
            (333, 182, 44, 13),
            (397, 180, 21, 14),
            (485, 193, 41, 40),
            (514, 42, 42, 45),
            (578, 207, 54, 38),
            (564, 305, 68, 47),
            (24, 310, 51, 40),
        ]:
            src = self.bg.subsurface((x, y, w, h))
            frames = []
            for k in (1, 0, -1):
                fr = src.copy()
                for j in range(h):
                    m = round(k * (1 - j / h))
                    fr.blit(src, (m, j), (0, j, w, 1))
                frames.append(fr)
            self.plants.append((x, y, frames, r.random() * 0.18))
        self.grass = self.bg.subsurface((286, 187, 79, 6)).copy()
        self.grass.fill((14, 11, 4), special_flags=pygame.BLEND_RGB_SUB)
        self.light = []
        for radius, amount in [(18, 40), (32, 24), (46, 12)]:
            tile = solid((radius * 2, radius), (0, 0, 0, 0))
            for x in range(radius * 2):
                for y in range(radius):
                    d = math.hypot(x - radius, 2 * y - radius) / radius
                    if d < 1 and (x + y) % 2 < 2 * (1 - d):
                        tile.set_at((x, y), (255, 134, 39, amount))
            self.light.append(tile)

    def draw(self, s, t):
        """Draw the forest at the time t: twinkling stars, gusts of wind, mist, fire and sparks."""
        r = self.r
        s.blit(self.bg, (0, 0))
        for i, (x, y, p, phase, start) in enumerate(self.stars):
            if t > start:
                color = ("#778dc9", "#cfdeff", "#fff3e3")[round(1 + sin(t * tau / p + phase * tau))]
                put(s, dot(color), x, y)
            if i < 2:
                d = t - self.flash[i]
                if d >= 0.5:
                    self.flash[i] = t + r.uniform(6, 12)
                elif d >= 0:
                    put(s, "ui/glint" + str(int(d * 8)), x, y, 1, True)
        if t > self.wind + 2.6:
            self.wind = t + r.uniform(7, 14)
            self.plants = [(x, y, f, r.uniform(0, 0.17) if r.random() < 0.85 else 8) for x, y, f, _ in self.plants]
        for x, y, f, delay in self.plants:
            q = t - self.wind - x / 640 * 1.5 - delay
            if 0 <= q < 0.8:
                s.blit(f[[0, 1, 2, 1][int(q * 5)]], (x, y))
        put(s, "scene_forest/mist", -80 + round(24 * sin(t / 95)), 126, 0.54 + 0.28 * sin(t * tau / 20))
        if t >= self.change:
            self.frame = (self.frame + r.randrange(1, 8)) % 8
            self.change = t + r.uniform(0.07, 0.13)
        b = [0.95, 0.91, 1, 0.94, 0.98, 0.90, 0.96, 1][self.frame]
        put(s, "scene_forest/distant", 326, 188, b, True)
        for tile in self.light:
            put(s, tile, 326, 187, b, True)
        put(s, self.grass, 286, 187, (1 - b) * 7)
        put(s, "scene_forest/fire" + str(self.frame), 318, 171)
        if t >= self.nextSpark:
            self.sparks.append((t, r.uniform(-4, 4), r.uniform(15, 30), r.uniform(1.2, 2.1)))
            self.nextSpark = t + r.uniform(0.6, 1.8)
        self.sparks = [p for p in self.sparks if t - p[0] < p[3]]
        for a, x, h, life in self.sparks:
            q = (t - a) / life
            put(s, dot(("#fff1ac", "#ff9938", "#cc5833")[int(q * 3)]), 326 + x + 2 * sin(q * 7 + x), 180 - h * q)
        if t < 1.6:
            strength = 1 - ease(t / 1.6)
            level = min(3, int(strength * 4))
            put(s, self.fade[level], 0, 0, 0.84)
            put(s, self.dark, 0, 0, strength * 0.88)


# ============================================================================
#  FRIENDS
# ============================================================================
# Seats and events are chosen once, when the walk begins.  Names and actions: assets/data/friends.json.
HISTORY = Path(GAMES_DIR) / "last_lineup.json"  # who sat at the fire last time


@lru_cache(None)
def library():
    """friends.json: who the friends are, their pictures and the order and speed of their actions."""
    return json.loads((Path(DATA) / "friends.json").read_text(encoding="utf8"))


def last_lineup():
    """Ids who sat at the fire last time. Empty when there is no usable record."""
    try:
        ids = json.loads(HISTORY.read_text(encoding="utf8"))["lineup"]
        return [i for i in ids if isinstance(i, str)] if isinstance(ids, list) else []
    except (OSError, ValueError, KeyError, TypeError):
        return []


def remember(members):
    """Keep this lineup for the next draw. A read-only folder must not stop the game."""
    try:
        HISTORY.parent.mkdir(exist_ok=True)
        HISTORY.write_text(json.dumps({"lineup": [m["id"] for m in members.values()]}) + "\n", encoding="utf8")
    except OSError:
        pass


def draw_people(people, count, rng, last=()):
    """Draw count different people. Anyone in last has half the usual weight in every draw."""
    if not last:
        return rng.sample(people, count)
    if count > len(people):
        raise ValueError("The library has %d friends, %d needed" % (len(people), count))
    pool = list(people)
    chosen = []
    for _ in range(count):
        k = rng.choices(range(len(pool)), [0.5 if p["id"] in last else 1 for p in pool])[0]
        chosen.append(pool.pop(k))
    rng.shuffle(chosen)  # the draw order must not decide who gets which seat
    return chosen


class Cast:
    """The friends of one evening: who sits where, and what they do before the match begins."""

    def __init__(self, seats, players, seed, last=(), friends=None):
        """Draw the friends by lot for this number of players and cut their pictures; friends = these ids instead."""
        config = library()
        self.folder = config["folder"]
        self.you = config["you_big"]["walk"]  # size of the player's pictures of sitting down
        self.times = config["events"]
        self.play = config["play"]
        self.frame = config["frame"]
        w, h, _ = self.frame
        rng = random.Random(seed)
        slots = config["seats"][str(players)]
        self.members = {}
        if friends:
            known = {p["id"]: p for p in config["people"]}
            picked = [known[i] for i in friends]
        else:
            picked = draw_people(config["people"], len(slots), rng, last)
        for index, (slot, person) in enumerate(zip(slots, picked)):
            x, y = seats[slot]["base"]
            turn = person["facing"] * (318 - x) < 0
            clips = {}
            for action, count in person["clips"].items():
                strip = pic(config["folder"] + "/" + person["id"] + "_" + action)
                assert strip.get_size() == (w * count, h)
                frames = []
                for n in range(count):
                    pose = strip.subsurface((n * w, 0, w, h))
                    if turn:
                        pose = pygame.transform.flip(pose, True, False)
                    warm = pose.copy()
                    warm.fill((78, 33, 5, 0), special_flags=pygame.BLEND_RGBA_ADD)
                    frames.append((pose, warm))
                clips[action] = frames
            self.members[slot] = dict(
                person,
                clips=clips,
                phase=index * 0.92 + rng.uniform(0.05, 0.62),
                x=x + person["center"] * (-1 if turn else 1),
                y=y,
                distance=math.hypot(x - 231, y - 336),
            )

        def preferred(action):
            return next((k for k, p in self.members.items() if p["priority"] == action), None)

        order = sorted(slots, key=lambda k: self.members[k]["distance"])
        self.wave = preferred("wave") or order[0]
        self.pat = preferred("pat") or next((k for k in order if k != self.wave), self.wave)

    def pose(self, slot, t):
        """Return the action and the picture number of one friend at the time t: wave, pat the stump, blink or just breathe."""
        p = self.members[slot]
        ev = self.times
        play = self.play

        def seq(name, indices, dt, rate=10):
            return name, indices[min(len(indices) - 1, int(dt * rate + 1e-6))]

        q = t - ev["wave"]
        if slot == self.wave and 0 <= q < 1:
            return seq("wave", play["wave"], q)
        if slot == self.pat:
            for contact in ev["pat"]:
                q = t - contact + 0.30000001
                if 0 <= q < 0.4:
                    return seq("pat", play["pat"], q)
        q = t - (ev["wave"] + 0.14 * p["phase"])
        if slot == self.wave:
            q = t - 0.10
        if 0 <= q < 0.5:
            return seq("react", play["react"], q, 8)
        phase = p["phase"]
        if (t + phase) % (3.65 + phase * 0.32) < 0.135:
            return "blink", 1
        return "breathe", int(math.sin((t + phase) * 2.5) > 0)

    def draw(self, s, slot, t, fire):
        """Draw one friend, with the warm light of the fire on them."""
        person = self.members[slot]
        action, k = self.pose(slot, t)
        pose, warm = person["clips"][action][k]
        xy = (person["x"] - self.frame[0] // 2, person["y"] - self.frame[2])
        s.blit(pose, xy)
        put(s, warm, *xy, (0.16, 0.08, 0.34, 0.29, 0.06, 0.15, 0.22, 0.18)[fire] * 0.72)


# ============================================================================
#  WALK AND CAMP
# ============================================================================
# After Next.  All moments are elapsed seconds from the click.
def curve(keys, t):
    """Return the point of a smooth curve through the given (time, values ...) at the time t."""
    if t <= keys[0][0]:
        return keys[0][1:]
    if t >= keys[-1][0]:
        return keys[-1][1:]
    i = bisect_right([a[0] for a in keys], t) - 1
    a, b = keys[i : i + 2]
    p, q = keys[max(0, i - 1)], keys[min(i + 2, len(keys) - 1)]
    d = b[0] - a[0]
    u = (t - a[0]) / d

    def interp(j):
        m = (b[j] - p[j]) * d / (b[0] - p[0])
        n = (q[j] - a[j]) * d / (q[0] - a[0])
        return a[j] + u * (m + u * (3 * (b[j] - a[j]) - 2 * m - n + u * (m + n - 2 * (b[j] - a[j]))))

    return tuple(interp(j) for j in range(1, len(a)))


@lru_cache(None)
def iris_cover(radius):
    """Return the dark picture with a round hole of this radius (made once per radius)."""
    image = pygame.Surface((960, 720), depth=8)
    image.set_palette([(11, 14, 42), (1, 2, 3)])
    mask = pygame.mask.from_surface(pic("motion/follow"), radius)
    mask.to_surface(surface=image, setcolor=(11, 14, 42), unsetcolor=(1, 2, 3))
    image.set_colorkey(1)
    return image


def radius_at(opening, i):
    """Return the radius of the round hole for each step of closing or opening."""
    return round(5 + 238 * ease(i / 54)) if opening else round(5 + 238 * (1 - ease(i / 36)))


def stride(u):
    """Return how many steps the player has walked after u seconds."""
    # One clock across both shots. Keep the running cadence through the cut.
    return 9.6 * (u - 1.4) + 2.4 * max(0, min(u, 11.1) - 8.6)


def gait(phase):
    """Return which of the eight walking pictures belongs to this step."""
    # Distant run uses a compact six-cel cycle. Start on the same support foot.
    if phase < 72:
        return int(phase) % 8
    if phase < stride(10.8):
        return (0, 1, 2, 4, 5, 6)[int(phase - 72) % 6]
    return (int(phase - stride(10.8)) + 6) % 8


def foot_sample(phase):
    """Return when the standing foot came down, when the next one will, and how far in between we are."""
    # Both planted poses and the single-support keys freeze the contact point.
    contacts = (0, 2, 4, 6, 8) if phase < 72 else (0, 2, 3, 5, 6)
    size = contacts[-1]
    base = math.floor(phase / size) * size
    prev, nxt = next((a, b) for a, b in zip(contacts, contacts[1:]) if a <= phase - base < b)

    def stamp(n):
        return 1.4 + n / 9.6 if n <= 69.12 else 8.6 + (n - 69.12) / 12

    beat = (phase - base - prev) / (nxt - prev)
    return stamp(base + prev), stamp(base + nxt), beat


class Journey:
    """The walk through the forest, sitting down, and the camp with its fire."""

    def __init__(self):
        """Load the path, the seats and the walking player, and prepare the round fade between the two scenes."""
        points = json.loads((Path(DATA) / "path_spline.json").read_text())["points"]
        times = [
            2.23,
            2.45,
            2.65,
            2.95,
            3.18,
            3.40,
            3.69,
            4.08,
            4.54,
            4.95,
            5.29,
            5.62,
            6.01,
            6.46,
            6.91,
            7.20,
            7.52,
            7.94,
            8.33,
            8.61,
            8.91,
            9.35,
            9.9,
            10.8,
            11.2,
            11.5,
        ]
        heights = [
            160,
            155,
            147,
            135,
            120,
            110,
            102,
            94,
            86,
            79,
            71,
            66,
            60,
            56,
            52,
            49,
            46,
            43,
            40,
            37,
            34,
            32,
            30,
            27,
            25,
            24,
        ]
        self.road = [(1.4, 329, 519, 160), (1.95, 327, 403, 160)] + [
            (t, x, y, h) for t, (x, y), h in zip(times, points, heights)
        ]
        self.seats = json.loads((Path(DATA) / "seat_anchors.json").read_text())
        self.cover = solid((640, 360), NAVY)
        for opening, count in [(False, 36), (True, 54)]:
            for i in range(count + 1):
                iris_cover(radius_at(opening, i))
        for name in ["motion/" + n for n in ["bonfire", "dust"]] + [
            "scene_campfire/camp_native",
            "scene_campfire/hearth",
            "scene_campfire/coals",
            "scene_campfire/shadow",
        ]:
            pic(name)
        self.walk = pic("motion/walker")
        self.index = json.loads((A / "motion/walker.json").read_text())
        self.cast = None
        self.fire = 0
        self.change = -1
        self.sparks = []
        self.spark = 0
        self.r = random.Random(409)
        self.stars = json.loads((Path(DATA) / "stars.json").read_text())[:20]
        self.footshades = {
            h: pygame.transform.scale(pic("motion/shade"), (max(7, int(h * 0.62)), max(2, int(h * 0.1))))
            for h in range(18, 161)
        }

    def iris(self, s, opening, age, cx, cy):
        """Close or open the round hole around the player when the scene changes from forest to camp."""
        if not opening and age >= 0.782:
            s.blit(self.cover, (0, 0))
            return
        i = max(0, min(54 if opening else 36, round(age * 60)))
        s.blit(iris_cover(radius_at(opening, i)), (round(cx) - 480, round(cy) - 360))

    @staticmethod
    def strip(s, name, k, w, x, y):
        """Draw one picture of a strip, standing on the point (x, y)."""
        im = pic("motion/" + name)
        s.blit(im, (round(x) - w // 2, round(y) - im.get_height()), (w * k, 0, w, im.get_height()))

    def step_sprite(self, s, x, y, h, k, d):
        """Draw the walking player: height h, picture k, direction d (0 = away from us, 1 or -1 = sideways)."""
        sx, sy, w, h = self.index[f"{d},{h}"]
        s.blit(self.walk, (round(x) - w // 2, round(y) - h + 1), (sx + w * k, sy, w, h))

    def forest(self, s, u):
        """Draw the player on the forest path after u seconds; they get smaller towards the fire."""
        phase = stride(u)
        start, end, beat = foot_sample(phase)
        x0, y0, h = curve(self.road, start)
        x1, y1, h1 = curve(self.road, end)
        # Split depth displacement between the traveling pose and landing.
        # Preserve the horizon on the steepest section instead of bobbing up
        # by the entire change of height between contacts.
        landing = min(0.54, max(0, (h - h1) * 0.52 / max(1, y0 - y1)))
        travel = clamp((beat - 0.17) / 0.83) * (1 - landing)
        x, y, _ = map(round, curve(self.road, start + travel * (end - start)))
        h = round(h)
        before = curve(self.road, start - 0.12)
        after = curve(self.road, start + 0.12)
        dx = after[0] - before[0]
        d = (1 if dx > 0 else -1) if abs(dx) > abs(after[1] - before[1]) * 0.76 and h <= 104 and u < 9.93 else 0
        put(s, self.footshades[h], x - h * 0.045, y, 0.85, True)
        self.step_sprite(s, x, y, h, gait(phase), d)
        if h >= 76 and y <= 365:
            q = (phase % 4) / 4
            put(s, "motion/dust", x + (1 if int(phase) % 8 < 4 else -1) * h * 0.09 - 9, y - 5 - q * 8, 1 - q)
        if u >= 10:
            self.iris(s, False, u - 10, x + (326 - x) * 0.24, y - h * 0.49)

    def camp(self, s, t):
        """Draw the camp after t seconds: friends, fire, sparks, and the player who arrives and sits down."""
        put(s, "scene_campfire/camp_native", 0, 0)
        for i, (x, y) in enumerate(self.stars):
            if y < 76:
                put(s, dot("#d3e5ff"), x, y, 0.45 + 0.42 * sin(t * (i % 4 + 1) * 0.62 + i))
        for key in sorted([*self.cast.members, "You"], key=lambda k: self.seats[k]["base"][1]):
            seat = self.seats[key]
            x, y = seat["base"]
            put(s, "scene_campfire/shadow", x - 3, y - 3, 1, True)
            if key in self.cast.members:
                self.cast.draw(s, key, t, self.fire)
        if t >= self.change:
            self.fire = (self.fire + self.r.randrange(1, 8)) % 8
            self.change = t + self.r.uniform(0.07, 0.13)
        lum = (0.94, 0.90, 1, 0.98, 0.89, 0.93, 0.97, 0.95)[self.fire]
        put(s, "scene_campfire/hearth", 319, 204, lum, True)
        self.strip(s, "bonfire", self.fire, 64, 318, 221)
        put(s, "scene_campfire/coals", 318, 214, 1, True)
        if t >= self.spark:
            self.sparks.append((t, self.r.uniform(-22, 22), self.r.uniform(42, 104), self.r.uniform(1.25, 2.85)))
            self.spark = t + self.r.uniform(0.11, 0.32)
        self.sparks = [v for v in self.sparks if 0 <= t - v[0] < v[3]]
        for start, offset, h, length in self.sparks:
            q = (t - start) / length
            x = 318 + offset + 6 * sin(q * 7 + offset) + 5 * q
            y = 190 - h * q
            put(s, dot(("#fff7bb", "#ffcc68", "#ff8d32", "#bd5043")[int(4 * q)]), x, y, 1 - q**4)
            if q < 0.52:
                put(s, dot("#ff8438"), x, y + 1, 0.6)
        x, y = self.seats["You"]["base"]
        folder = self.cast.folder
        if t < 2.2:
            phase = stride(10.8 + t)
            beat = (phase - stride(10.8)) % 2
            path = [
                (0, 206, 363, 116),
                (0.40, 222, 346, 111),
                (0.95, 244, 321, 104),
                (1.4, 266, 303, 103),
                (1.9, 301, 302, 103),
                (2.2, 318, 302, 104),
            ]  # sideways there is nothing taller than 104
            px, py, _ = map(round, curve(path, t - min(beat, (2 - beat) / 4) / (12 if t < 0.3 else 9.6)))
            h = round(curve(path, t - beat / (12 if t < 0.3 else 9.6))[2])
            put(s, self.footshades[h], px, py, 0.9, True)
            for _, key in sorted([(py, "player"), (y, "wood")]):
                if key == "player":
                    d = 1 if 1.1 < t < 2.07 else 0
                    self.step_sprite(s, px, py, h, gait(phase), d)
                else:
                    w, h, foot = self.cast.you
                    put(s, folder + "/YOU_walk_stump", x - w // 2, y - foot)
            if t < 0.9:
                self.iris(s, True, t, px, py - h * 0.55)
        elif t < 3.1:
            k = max(0, min(5, int((t - 2.4) * 6 / 0.7)))
            w, h, foot = self.cast.you
            s.blit(pic(folder + "/YOU_walk_sit"), (x - w // 2, y - foot), (w * k, 0, w, h))
        else:
            self.sitting(s, int(sin((t - 3.1) * 2.48) > 0.2), x, y)

    def sitting(self, s, k, x, y):
        """The player on the stump, seen from behind.  During a match CampView draws this instead."""
        w, h, foot = self.cast.frame
        s.blit(pic(self.cast.folder + "/YOU_breathe"), (x - w // 2, y - foot), (w * k, 0, w, h))
