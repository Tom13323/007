"""
CAMPFIRE - THE OPENING
======================
From the title page to the walk: the forest path, the hand-written rules on a scrap of paper, and Game Setup on the back
of the paper.  Opening.settings hands back the choices made on the paper, and the match starts at once.

    TITLE LETTERS    the logo 007 and the buttons Start, Back and Next
    EXAMPLE CARDS    the small animations on the instruction page, one per action
    GAME SETUP       2 / 3 / 5 players, player choice, round timer, Fast mode, Quit game
    OPENING          which page is shown, clicks and keys, unfolding and turning the paper (class Opening)
"""

import math
import random
from bisect import bisect_right
from functools import lru_cache
from math import sin, tau

import pygame

from ..settings import FAST_TIMER
from .scenery import (
    Cast,
    Journey,
    Night,
    clamp,
    dither,
    dot,
    ease,
    ink,
    last_lineup,
    lettering,
    pen,
    pic,
    put,
    remember,
)


# ============================================================================
#  TITLE LETTERS
# ============================================================================
class Lettering:
    """The logo and the three buttons that glow in the forest."""

    def __init__(self, seed):
        """Prepare the logo and every button at all strengths, and the dust the logo is made of."""
        r = random.Random(seed)
        self.frames = {}
        self.hot = {}
        for name in ("Start", "Back", "Next", "logo"):
            art = pic("ui/" + name)
            self.frames[name] = dither(art, 12 if name == "logo" else 4)
            if name != "logo":
                hot = art.copy()
                for x in range(art.get_width()):
                    for y in range(art.get_height()):
                        c = art.get_at((x, y))
                        if c.a == 255 and c.r > 190:
                            hot.set_at((x, y), "#ffffff" if name == "Back" else "#ffd27a")
                self.hot[name] = hot
                if name == "Start":
                    self.breath = []
                    for k in range(9):
                        frame = art.copy()
                        for y in range(art.get_height()):
                            for x in range(art.get_width()):
                                c = art.get_at((x, y))
                                if c.a < 255:
                                    c.a = round(c.a * (0.6 + 0.05 * k))
                                    frame.set_at((x, y), c)
                        self.breath.append(frame)
        self.motes = []
        logo = pic("ui/logo")
        while len(self.motes) < 60:
            x, y = r.randrange(150), r.randrange(62)
            if logo.get_at((x, y)).a:
                self.motes.append((245 + x, 52 + y, r.randint(-111, 111), r.randint(-70, 65), r.uniform(0.5, 1)))
        self.glows = []
        for j in range(53):
            f = logo.copy()
            for y in range(62):
                x = j * 4 - y // 2
                f.fill((0, 0, 0, 0), (0, y, max(0, x), 1))
                f.fill((0, 0, 0, 0), (x + 3, y, 201, 1))
            f.fill((75, 73, 55), special_flags=pygame.BLEND_RGB_ADD)
            self.glows.append(f)
        self.blink = 5
        self.wipe = 8.6
        self.r = r
        self.anchor = (262, 67)

    def button(self, s, name, x, y, active, level, t):
        """Draw Start, Back or Next; the one under the mouse glows."""
        if level <= 0:
            return
        v = round(clamp(level) * 4)
        img = self.hot[name] if active and v == 4 else self.frames[name][v]
        if v == 4 and name == "Start" and not active:
            img = self.breath[round(4 + 4 * sin(t * tau / 2.4))]
        put(s, img, x, y, 1, True)
        if active:
            if name == "Back":
                put(s, "ui/glint" + str(int(t * 7) % 4), x - 26, y, 1, True)
            else:
                for k in range(2):
                    q = (t + 0.5 * k) % 1
                    for j in range(3):
                        put(
                            s,
                            dot("#ffbc56"),
                            x + (-1) ** k * (25 + sin(q * 5)),
                            y - 14 * q + j,
                            (1 - q) * (1 - j * 0.28),
                        )

    def title(self, s, t, age, leave=None, hover=False):
        """Draw the title page: the dust gathers into the logo, later the logo shimmers; leave = it blows away."""
        by = round(sin(t * tau / 4))
        if age < 2:
            return
        if leave is None:
            f = clamp((age - 2.9) / 0.30)
            halo = clamp((age - 3.18) / 0.3)
            dust = 1 - ease((age - 2) / 1)
            start = clamp((age - 3.4) / 0.60)
        else:
            dust = clamp((leave - 0.08) / 0.4)
            f = 1 - dust
            halo = f
            start = 1 - dust
        if halo:
            put(s, "ui/aura", 245, 52 + by, halo)
        if f:
            put(s, self.frames["logo"][round(12 * f)], 245, 52 + by)
        if dust or f < 1:
            for x, y, dx, dy, br in self.motes:
                ty = dy if leave is None else -abs(dy) - 12
                put(
                    s,
                    dot("#fff7ef"),
                    x + dx * dust + 12 * sin(dust * 3.14),
                    y + ty * dust + by,
                    br * (1 - dust if leave is not None else 1 - f),
                )
        if f == 1:
            for x, y, dx, dy, br in self.motes[:13]:
                put(s, dot("#ffffff"), x, y + by, 0.53 + 0.45 * sin(t * br * 4 + dx))
            if t > self.blink + 0.5:
                self.blink = t + self.r.uniform(3, 8)
                self.anchor = self.r.choice([(262, 67), (274, 108), (309, 58), (328, 103), (382, 58), (361, 93)])
            if t >= self.blink:
                put(
                    s, "ui/glint" + str(min(3, int((t - self.blink) * 8))), self.anchor[0], self.anchor[1] + by, 1, True
                )
            if t >= self.wipe + 0.8:
                self.wipe = t + self.r.uniform(8, 10)
            if t >= self.wipe:
                put(s, self.glows[int((t - self.wipe) * 65)], 245, 52 + by, 0.72)
        self.button(s, "Start", 320, 306 + int(leave is not None and leave < 0.08), hover, start, t)


# ============================================================================
#  EXAMPLE CARDS
# ============================================================================
# Illustrated timelines.  These are scripted examples independent of the game logic.
# name, duration, initial ammo, action indices, caption
ROWS = [
    ("Reload", 2.75, (0, 1), (0, 1), "Reload: +1 bullet, but any attack would kill you"),
    ("Defense", 3.45, (0, 1), (1, 3), "Blocked!  Defense beats Shoot"),
    ("Reflect", 4.17, (0, 1), (2, 3), "Reflected: the attacker dies"),
    ("Shoot", 3.50, (1, 0), (3, 0), "Hit!  Shoot beats Reload"),
    ("Bomb", 3.57, (2, 0, 0), (4, 0, 0), "Bomb hits everyone else at once"),
    ("Machine Gun", 3.25, (10, 1), (5, 1), "MG goes through Defense"),
]


def card(k, age):
    """Return the picture of one example card after this many seconds: two or three players, their choices and the result."""
    name, length, ammo, acts, caption = ROWS[k]
    t = age % length
    s = pic(f"paper/note{k}").copy()

    def mark(im, x, y, a=1):
        put(s, "paper/" + im if isinstance(im, str) else im, x, y, a, True)

    mark(ink(name, 16), 115, 17)
    pos = [(48, 51), (183, 28), (183, 68)] if k == 4 else [(48, 53), (183, 53)]
    death = {2: 2.27, 3: 1.6, 4: 1.6, 5: 1.30}.get(k, 100)
    for i, ((x, y), act, n) in enumerate(zip(pos, acts, ammo)):
        out = t - death - 0.07 * (i - 1) if i else -1
        mark("outline", x, y)
        if out < 0:
            put(s, "paper/avatar" + str(i), x - 11, y - 11, area=(0, 0, 22, round(22 * clamp(t / 0.35))))
        else:
            mark("avatar" + str(i), x, y)
            mark("avatar5", x, y, clamp(out / 0.15))
            for j in range(2):
                nrows = round(20 * clamp((out - 0.075 * j) / 0.075))
                if nrows:
                    put(s, "paper/x" + str(j), x - 10, y - 10, area=(0, 0, 20, nrows))
        if t >= 0.15:
            mark("mini" + str(act), x + (-27 if i else 27), y)
        label = "You" if i == 0 else "Bot " + str(i)
        cy = y + (16 if k == 4 else 19)
        text = ink(label + "  (" + str(n) + ")", 12 if k == 4 else 13)
        end = x - 3 + (text.get_width() + 1) // 2
        mark(text, x - 3, cy)
        if t >= 0.9 and (act in (3, 4, 5) or (k == 0 and not i)):
            mark("strike", end - 7, cy)
            mark(ink("1" if k == 0 else "0", 14), end + 8, cy)

    def shot(start, end, tm, kind):
        p = (t - tm) / 0.55
        if not 0 <= p < 1:
            return
        x, y = pos[start]
        u, v = pos[end]

        def loc(q):
            return x + (u - x) * q, y + (v - y) * q

        for j in range(1, 5):
            if p > 0.054 * j:
                mark("dash", *loc(p - 0.054 * j), 1 - 0.13 * j)
        mark("bullet" + str(kind), *loc(p))

    if k in (1, 2):
        shot(1, 0, 1.05, 3)
        q = (t - 1.6) / 0.55
        if 0 <= q < 1:
            mark("arc" + str(k) + str(int(q * 3)), 81, 53, 1 - q * q)
        if k == 2:
            if 1.6 <= t < 2.27:
                for x in range(88, 158, 8):
                    mark("dash", x, 47, 0.4)
            shot(0, 1, 1.72, 3)
    if k == 3:
        shot(0, 1, 1.05, 3)
    if k == 4:
        q = (t - 0.9) / 0.8
        if 0 <= q < 1:
            mark("ring" + str(int(q * 5)), 48, 51, 1 - q**3)
        shot(0, 1, 1.05, 4)
        shot(0, 2, 1.12, 4)
    if k == 5 and 1.05 <= t < 1.50:
        mark("arc11", 149, 53, 0.75)
        mark("beam" + str(int((t - 1.05) / 0.09)), 116, 53)
    for i, (x, y) in enumerate(pos[1:]):
        q = (t - (1.25 if k == 5 else death) - 0.07 * i) / 0.6
        if 0 <= q < 1:
            mark("hit" + str(int(q * 5)), x, y, 1 - q * q)
    q = clamp((t - length + 1.50) / 0.2)
    if q:
        label = ink(caption, 12)
        if label.get_width() > 216:
            cut = caption.index(" but")
            mark(ink(caption[:cut], 12), 116, 89)
            label = ink(caption[cut + 1 :], 12)
        w = label.get_width()
        for im, y in ((pic("paper/line"), 107), (label, 101 - label.get_height() // 2)):
            put(s, im, 116 - w // 2, y, area=(0, 0, int(w * q), im.get_height()))
    return s


# ============================================================================
#  GAME SETUP
# ============================================================================
DEFAULT = {"difficulty": "normal", "timer": 10, "unavailable": {}}
TEXT = {
    "easy": "More randomness.",
    "normal": "Plays near-optimal and slowly learns your habits.",
    "hard": "Near-optimal and exploits habits.",
    "neural": "Neural network v1 (trained 2026-11-13). It does not learn from new games.",
    "neural2": "Neural network v2 (trained 2026-12-19), also uses the machine gun. It does not learn from new games.",
}
OPTIONS = {}
FAST_BOX = pygame.Rect(0, 0, 76, 28)
FAST_BOX.center = (441, 236)  # the two buttons that are drawn by the program
QUIT_BOX = pygame.Rect(0, 0, 76, 28)
QUIT_BOX.center = (466, 275)
RED, DARK_RED = "#ac3537", "#6f1722"
for group, pairs, sty in [
    ("players", [(2, 148), (3, 295), (5, 442)], 0),
    ("difficulty", list(zip(TEXT, [118, 206, 294, 162, 250])), 1),
    ("timer", [(3, 387), (5, 441), (10, 495)], 2),
]:
    for v, x in pairs:
        w, h = [(132, 77), (76, 28), (46, 28)][sty]
        y = 107 if sty == 0 else 236 if v in ("neural", "neural2") else 198
        OPTIONS[group, v] = (pygame.Rect(x - w // 2, y - h // 2, w, h), sty)
OPTIONS["timer", FAST_TIMER] = (FAST_BOX, 1)


def fast_button(paper, where=None, label="Fast mode", box=FAST_BOX, color="#1f2340"):
    """Draw the button "Fast mode" (or another one): the frame of the button Neural v1 with other words, only its ink.  where = the same
    corner on a page seen from the side: (x, y, share of the width, share of the height, rows up per pixel to the right).
    """
    source = pic("paper/reverse").subsurface(pygame.Rect(122, 221, 80, 32))
    w, h = source.get_size()
    im = pygame.mask.from_threshold(source, pygame.Color("#1f2340"), (1, 1, 1, 255)).to_surface(
        setcolor=color, unsetcolor=(0, 0, 0, 0)
    )
    im.fill((0, 0, 0, 0), (8, 8, w - 16, h - 16))
    words = lettering(label, 1, color)
    im.blit(words, ((w - words.get_width()) // 2, (h - 12) // 2))
    if where is None:
        paper.blit(im, (box.x - 2, box.y - 1))
        return
    x0, y0, sx, sy, up = where
    for i in range(round(w * sx)):
        for j in range(round(h * sy)):
            c = im.get_at((min(w - 1, int((i + 0.5) / sx)), min(h - 1, int((j + 0.5) / sy))))
            if c.a:
                paper.set_at((x0 + i, y0 + j - round(i * up)), c)


@lru_cache(None)
def strokes(i):
    """Return the crayon loop around a chosen button in 15 steps, so that it seems to be drawn by hand."""
    source = pic("paper/loop" + str(i))
    w, h = source.get_size()
    tiles = [pygame.Surface((w, h), pygame.SRCALPHA) for _ in range(15)]
    mask = pygame.mask.from_surface(source)
    for box in mask.get_bounding_rects():
        for y in range(box.top, box.bottom):
            for x in range(box.left, box.right):
                if mask.get_at((x, y)):
                    u = math.atan2((x - w / 2) / w, (h / 2 - y) / h) % math.tau
                    tiles[int(15 * u / math.tau)].set_at((x, y), source.get_at((x, y)))
    for j in range(1, 15):
        tiles[j].blit(tiles[j - 1], (0, 0))
    return tiles


def wrap_note(txt, width):
    """Cut a text into lines that fit into this width."""
    line = ""
    for word in txt.split(" "):
        trial = (line + " " + word).strip()
        if line and lettering(trial, 1).get_width() > width:
            yield line
            line = word
        else:
            line = trial
        while lettering(line, 1).get_width() > width:
            n = len(line)
            while n > 1 and lettering(line[:n], 1).get_width() > width:
                n -= 1
            yield line[:n]
            line = line[n:]
    if line:
        yield line


def unruled(paper, area):
    """A piece of the paper without its blue lines, to put small text on."""
    im = paper.subsurface(area).copy()
    w, h = im.get_size()
    blue = lambda c: c.b > c.r + 4 and c.r + c.g + c.b > 480
    for x in range(w):
        clean = [y for y in range(h) if not blue(im.get_at((x, y)))]
        for y in range(h):
            if clean and y not in clean:
                im.set_at((x, y), im.get_at((x, min(clean, key=lambda k: abs(k - y)))))
    return im


class Setup:
    """Game Setup on the back of the paper: draws the page and remembers the choices."""

    def __init__(self, setup):
        """Prepare the page with the last choices; what cannot be used (a network without numpy) is grey."""
        d = {**DEFAULT, **(setup or {})}
        self.disabled = {k: v for k, v in (d.get("unavailable") or {}).items() if v}
        self.values = {"players": 5, "difficulty": d["difficulty"], "timer": d["timer"]}
        for key, value in self.values.items():
            if (key, value) not in OPTIONS or value in self.disabled:
                self.values[key] = DEFAULT.get(key, 5)
        self.moves = {}
        self.base = pic("paper/reverse").copy()
        fast_button(self.base)
        fast_button(self.base, None, "Quit game", QUIT_BOX, RED)
        self.hover = {}
        for key, (box, i) in OPTIONS.items():
            strokes(i)
            im = self.base.subsurface(box).copy()
            mask = pygame.mask.from_threshold(im, pygame.Color("#1f2340"), (1, 1, 1, 255))
            art = mask.to_surface(setcolor="#797580" if key[1] in self.disabled else "#080c27", unsetcolor=(0, 0, 0, 0))
            clip = art.get_rect().inflate(-8, -8)
            if key[1] in self.disabled:
                self.base.blit(art, box.move(4, 4), clip)
            else:
                self.hover[key] = art.subsurface(clip)
        self.notes = {}
        for k, msg in TEXT.items():
            note = pygame.Surface((415, 53), pygame.SRCALPHA)
            y = 0
            for line in wrap_note(msg, 310 if len(msg) > 55 else 215):
                note.blit(lettering(line, 1), (0, y))
                y += 11
            for reason in dict.fromkeys(self.disabled.values()):
                for line in wrap_note(reason, 315):
                    note.blit(lettering(line, 1, "#ac3537"), (0, y))
                    y += 10
            if k == "normal" and not self.disabled:
                note.fill((0, 0, 0, 0))
                pen(note, 9, 7, "Plays near-optimal and slowly", 1)
                pen(note, 9, 21, "learns your habits.", 1)
            box = note.get_bounding_rect().inflate(6, 4).clip(note.get_rect())
            self.notes[k] = pygame.Surface(note.get_size(), pygame.SRCALPHA)
            self.notes[k].blit(unruled(self.base, box.move(98, 254)), box)
            self.notes[k].blit(note, (0, 0))

    def result(self):
        """Return the choices: players, opponents, difficulty and timer."""
        return dict(self.values, opponents=self.values["players"] - 1)

    def hit(self, pos):
        """Return the button under this position, or None."""
        if QUIT_BOX.collidepoint(pos):
            return "quit"
        return next((k for k in self.hover if OPTIONS[k][0].collidepoint(pos)), None)

    def choose(self, k, t):
        """Choose a button at the time t; the crayon loop moves there."""
        group, v = k
        if k not in self.hover or self.values[group] == v:
            return
        self.moves[group] = (self.values[group], t)
        self.values[group] = v

    def draw(self, s, t, hover=None):
        """Draw the page: the loops around the choices, the button under the mouse, and the note about the chosen bot."""
        token = (hover, tuple(self.values.items()))
        settled = all(t - start >= 0.25 for _, start in self.moves.values())
        if settled and getattr(self, "cached", None) == token:
            return
        self.cached = token if settled else None
        s.fill((0, 0, 0, 0))
        s.blit(self.base, (0, 0))
        if hover == "quit":
            fast_button(s, None, "Quit game", QUIT_BOX, DARK_RED)
        if hover in self.hover:
            s.blit(self.hover[hover], OPTIONS[hover][0].move(4, 4))
        for g, v in self.values.items():
            old, start = self.moves.get(g, (v, -1))
            age = t - start
            box, i = OPTIONS[g, v]
            if age < 0.15:
                put(s, strokes(i)[-1], *OPTIONS[g, old][0].center, 1 - age / 0.15, True)
            put(s, strokes(i)[min(14, int(age * 60))], *box.center, 1, True)
        s.blit(self.notes[self.values["difficulty"]], (98, 254))


# ============================================================================
#  OPENING
# ============================================================================
START = pygame.Rect(283, 289, 74, 34)
BACK = pygame.Rect(263, 318, 64, 34)
NEXT = pygame.Rect(553, 148, 70, 36)
SECRET = pygame.Rect(128, 269, 338, 28)
BOXES = [pygame.Rect(72 + i // 3 * 229, 76 + i % 3 * 54, 220, 51) for i in range(6)]


class Opening:
    """The opening from the title page to sitting down.  step() moves the time on, action() takes a click or key, render() draws."""

    def __init__(self, start="title", setup=None):
        """Prepare every page.  start = 'title', or 'paper_back' after a match (Game Setup)."""
        pygame.font.init()
        self.live = True  # the friends have not been seen yet: the next lineup is drawn with the last one in mind
        last = last_lineup()
        seed = random.randrange(2**30)
        self.world = Night(seed)
        self.trip = Journey()
        self.settings = Setup(setup)
        self.casts = {n: Cast(self.trip.seats, n, seed, last) for n in (2, 3, 5)}
        self.trip.cast = self.casts[5]
        self.target = None
        self.reverse = pygame.Surface((640, 360), pygame.SRCALPHA)
        self.u = None  # seconds since the walk began
        self.ui = Lettering(seed + 1)
        self.screen = pygame.Surface((640, 360))
        self.t = 4 if start == "paper_back" else 0
        self.state = "PAPER_BACK" if start == "paper_back" else "TITLE"
        self.age = 0
        self.mouse = (-1, -1)
        self.hover = None
        self.card = None
        self.card_age = 0
        self.exit = 0
        self.secret = False
        self.reveal = 0
        self.fade = 1
        ink("Machine gun vs. Shoot: TIE!", 14, "#98521f")
        self.page = pic("paper/front")
        self.folds = [pic("paper/fold" + str(i)) for i in range(4)] + [
            pic("paper/" + k) for k in ("clean4", "open5", "open6", "front")
        ]
        self.turn = [self.page, pic("paper/near"), pic("paper/edge"), pic("paper/far"), self.reverse]
        self.stow = self.folds[:5] + [pic("paper/stow5"), self.reverse, self.reverse]
        # the buttons Fast mode and Quit game also on the page that is being turned or folded
        self.turn[3] = self.turn[3].copy()
        self.stow[5] = self.stow[5].copy()
        fast_button(self.turn[3], (369, 232, 0.70, 0.86, 0.1))
        fast_button(self.stow[5])
        self.leave = False  # True: "Quit game" was pressed
        fast_button(self.turn[3], (387, 263, 0.70, 0.86, 0.1), "Quit game", QUIT_BOX, RED)
        fast_button(self.stow[5], None, "Quit game", QUIT_BOX, RED)
        self.shadows = [
            pygame.mask.from_surface(f).to_surface(setcolor=(9, 12, 34, 112), unsetcolor=(0, 0, 0, 0))
            for f in self.folds
        ]
        for i in range(6):
            for v in (0.4, 1.18, 1.39, 1.79, 1.99, 2.39, 2.63, ROWS[i][1] - 0.2):
                card(i, v)
        for i in range(8):
            pic("scene_forest/fire" + str(i))

    def change(self, state):
        """Go to another page and start its clock."""
        self.state = state
        self.age = 0
        if state == "TITLE":
            self.age = 4
            self.reveal = 0
            self.secret = False
            self.fade = 1
        if state == "PAPER_FRONT":
            self.age = 0

    def route(self):
        """Set the part of the walk that belongs to the time u, and remember who sits at the fire."""
        self.state = ("PAPER_STOWING", "WALK", "IRIS_OUT", "IRIS_IN", "ARRIVAL", "SEATED_HOLD")[
            bisect_right([1.4, 10, 10.8, 11.7, 15.5], self.u)
        ]
        self.age = self.u
        if self.live and self.u >= 10.8:  # the friends are on screen from here on
            self.live = False
            remember(self.trip.cast.members)

    def hit(self):
        """Return what is under the mouse on this page, or None."""
        p = self.mouse
        if self.state == "TITLE" and self.age >= 4 and START.collidepoint(p):
            return "Start"
        if self.state == "PAPER_FRONT":
            for box, tag in [(BACK, "Back"), (NEXT, "Next"), (SECRET, "secret")]:
                if box.collidepoint(p):
                    return tag
            for i, box in enumerate(BOXES):
                if box.collidepoint(p):
                    return i
        if self.state == "PAPER_BACK":
            if BACK.collidepoint(p):
                return "Back"
            if NEXT.collidepoint(p):
                return "Next"
            return self.settings.hit(p)

    def flip(self, target):
        """Turn the paper over."""
        self.target = target
        self.delay = 0.12 if self.card is not None else 0
        self.change("FLIP")

    def action(self, key=None):
        """React to a click (key = None) or a key: next page, back, a choice, or skip the walk."""
        h = self.hit()
        ok = key in (pygame.K_RETURN, pygame.K_SPACE)
        if self.state == "TITLE":
            if self.age < 4 and (key is None or ok):
                self.t += 4 - self.age
                self.age = 4
            elif ok or key is None and h == "Start":
                self.change("PAPER_OPENING")
        elif self.state == "PAPER_FRONT":
            if key in (pygame.K_ESCAPE, pygame.K_BACKSPACE) or key is None and h == "Back":
                self.change("PAPER_CLOSING")
            elif ok or key == pygame.K_RIGHT or key is None and h == "Next":
                self.flip("PAPER_BACK")
            elif key is None and h == "secret":
                self.secret = not self.secret
        elif self.state == "PAPER_BACK":
            if key in (pygame.K_ESCAPE, pygame.K_BACKSPACE) or key is None and h == "Back":
                self.flip("PAPER_FRONT")
            elif ok or key == pygame.K_RIGHT or key is None and h == "Next":
                self.trip.cast = self.casts[self.settings.values["players"]]
                self.u = 0
                self.route()
            elif key is None and h == "quit":
                self.leave = True
            elif key is None and isinstance(h, tuple):
                self.settings.choose(h, self.t)
        elif self.u is not None and 2.4 <= self.u < 15.5 and key in (None, pygame.K_SPACE):
            self.u = 15.5
            self.route()

    def step(self, dt, mouse):
        """Move the time on by dt seconds and follow the mouse."""
        self.t += dt
        self.age += dt
        self.mouse = mouse
        if self.u is not None:
            self.u += dt
            self.route()
        transitions = {"PAPER_OPENING": (1.6, "PAPER_FRONT"), "PAPER_CLOSING": (1.5, "TITLE")}
        if self.state == "FLIP":
            transitions["FLIP"] = (self.delay + 0.45, self.target)
        if self.state in transitions:
            length, target = transitions[self.state]
            if self.age + 1e-8 >= length:
                extra = max(0, self.age - length)
                self.change(target)
                self.age += extra
        self.hover = self.hit()
        if isinstance(self.hover, int):
            if self.card != self.hover or self.exit > 0:
                self.card_age = 0
            else:
                self.card_age += dt
            self.card = self.hover
            self.exit = 0
        elif self.card is not None:
            self.exit += dt
            if self.exit >= 0.12:
                self.card = None
        if self.secret:
            self.reveal = clamp(self.reveal + dt / 0.6)
            self.fade = clamp(self.fade + dt / 0.15)
        else:
            self.fade = clamp(self.fade - dt / 0.4)
            if self.fade == 0:
                self.reveal = 0
            if self.reveal == 0:
                self.fade = 1

    def paper(self, s):
        """Draw the paper: unfolding, front, turning, back, or being put away."""
        a, t, st = self.age, self.t, self.state
        y = round(sin(t * tau / 2.65))
        f = 7
        buttons = 1
        if st in ("PAPER_BACK", "FLIP", "PAPER_STOWING"):
            self.settings.draw(self.reverse, t, self.hover)
        if st == "FLIP" and a >= self.delay:
            idx = min(4, int((a - self.delay) / 0.09))
            if self.target == "PAPER_FRONT":
                idx = 4 - idx
            put(s, self.turn[idx], 0, 0)
            return
        if st == "FLIP":
            buttons = 0
        elif st == "PAPER_OPENING":
            if a < 0.3:
                return
            y = round(200 * (1 - clamp((a - 0.30) / 0.45)) ** 3)
            f = 0 if a < 0.75 else min(7, 1 + int((a - 0.75) / (0.7 / 6)))
            if f == 7:
                y = -round(2 * sin((a - 1.45) * math.pi / 0.15))
            buttons = 0
        elif st in ("PAPER_FRONT", "PAPER_BACK"):
            buttons = clamp(a / 0.4)
        elif st == "PAPER_STOWING" and a >= 0.7:
            f = 0
            y = round(210 * clamp((a - 0.7) / 0.50) ** 2)
            buttons = 0
        else:
            f = 7 if a < 0.1 else max(0, 6 - int((a - 0.1) / 0.1))
            y = round(210 * ease((a - 0.6) / 0.35)) if st == "PAPER_CLOSING" else 0
            buttons = 1 - clamp(a / 0.15)
        put(s, self.shadows[f], 2, y + 2)
        back = st in ("PAPER_BACK", "PAPER_STOWING")
        put(s, (self.stow if back else self.folds)[f], 0, y)
        if f == 7 and not back:
            if self.reveal:
                label = ink("Machine gun vs. Shoot: TIE!", 14, "#98521f")
                put(
                    s,
                    label,
                    222,
                    274 + y,
                    self.fade,
                    area=(0, 0, round(self.reveal * label.get_width()), label.get_height()),
                )
            if self.card is not None:
                k = self.card
                if not self.exit:
                    put(s, "paper/hover" + str(k), BOXES[k].x, BOXES[k].y + y, 0.8)
                alpha = clamp(self.card_age / 0.1) * (1 - self.exit / 0.12)
                put(
                    s,
                    card(k, self.card_age),
                    297 if k < 3 else 67,
                    min(179, BOXES[k].y - 5) + y - 2 + 2 * ease(self.card_age / 0.18) - self.exit * 60,
                    alpha,
                )
        for name, x, yy, p in [("Back", 295, 335, 2.6), ("Next", 588, 166, 3.1)]:
            self.ui.button(s, name, x, yy + round(sin(t * tau / p)), self.hover == name, buttons, t)

    def render(self):
        """Draw the whole picture of this moment and return it (640x360)."""
        s = self.screen
        t = self.t
        a = self.age
        st = self.state
        if self.u is None or self.u < 10.8:
            self.world.draw(s, t)
        if self.u is not None and self.u >= 10.8:
            self.trip.camp(s, self.u - 10.8)
        elif self.u is not None and self.u >= 1.4:
            self.trip.forest(s, self.u)
        elif st == "TITLE":
            self.ui.title(s, t, a, hover=self.hover == "Start")
        else:
            dim = 1 - ease((a - 0.8) / 0.6) if st == "PAPER_STOWING" else 1
            if st == "PAPER_OPENING":
                if a < 0.48:
                    self.ui.title(s, t, 4, a)
                dim = ease((a - 0.1) / 0.5)
            if st == "PAPER_CLOSING":
                dim = 1 - ease((a - 0.6) / 0.5)
            put(s, self.world.dark, 0, 0, 0.43 * dim)
            self.paper(s)
            if st == "PAPER_CLOSING" and a >= 0.9:
                self.ui.title(s, t, 2 + (a - 0.9) / 0.3)
        return s
