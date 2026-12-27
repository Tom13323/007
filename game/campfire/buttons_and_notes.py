"""
CAMPFIRE - BUTTONS AND NOTES
============================
Everything that is written or pressed during a match is a piece of the instruction paper (a part of CampView):

    pen and paper                 letters, torn pieces of paper and their shadows
    notes, clock and buttons      what just happened, the friends' odds (SHOW P), the round timer, the six actions
    speech bubbles                what somebody says or has chosen
    the sample game               the lit circle, the white arrow, and the paper that starts it
    the cards of REPLAY           every friend's probabilities in the round that is shown
"""

import math
import random
import time
from collections import defaultdict

import pygame

from ..screens.table import ACT_KEY, ACT_ORDER, DIFF_LABEL, MENU_CAMP, PROB_CAMP, button_state, ease_out
from .scenery import lettering, pic, put

# ============================================================================
#  PENS, ICONS AND FIXED WORDS
# ============================================================================
INK, INK_SOFT = "#1f2340", "#3f4360"
PEN = {"red": "#c02f3a", "green": "#1f8a50", "blue": "#2f63ba", "purple": "#7446b8"}
ACT_ART = {"reload": 0, "defense": 1, "reflect": 2, "shoot": 3, "bomb": 4, "mg": 5}  # numbers of the crayon icons
ACT_WORD = {
    "reload": "Reload",
    "shoot": "Shoot",
    "defense": "Defense",
    "bomb": "Bomb",
    "reflect": "Reflect",
    "mg": "Machine Gun",
}
SAMPLE_WORDS = "Sample game? Click here"  # the paper beside the player
START_WORDS = "Click here or press [Space] to start"


def out_text(names):
    """Say who is out: 'Mia is out', 'You are out', 'Max and Mia are out'."""
    if not names:
        return "Nobody is out"
    who = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return who + (" is out" if len(names) == 1 and names[0] != "You" else " are out")


# ============================================================================
#  BUTTONS AND NOTES
# ============================================================================
class Papers:
    """The part of CampView that writes and draws on paper."""

    # ---- pen and paper
    def pen(self, txt, mode=0, col=INK):
        """Pen letters: mode 0 or 1 bold, 2 large and bold.  (Thin strokes are too hard to read.)"""
        return lettering(txt, 3 if mode == 2 else 1, col)

    def glow(self, txt, x, y, col="#fff1d0", mode=0, center=False):
        """Pen letters with a dark edge, for text directly on the scene."""
        key = ("glow", txt, col, mode)
        if key not in self.cache:
            im, edge = self.pen(txt, mode, col), self.pen(txt, mode, "#141230")
            out = pygame.Surface((im.get_width() + 2, im.get_height() + 2), pygame.SRCALPHA)
            for dx in (0, 1, 2):
                for dy in (0, 1, 2):
                    out.blit(edge, (dx, dy))
            out.blit(im, (1, 1))
            self._keep(key, out)
        im = self.cache[key]
        self.s.blit(im, (round(x) - (im.get_width() // 2 if center else 1), round(y) - 1))
        return im.get_width() - 2

    def _keep(self, key, im):
        """Remember a finished surface; start over when there are many."""
        if len(self.cache) > 600:
            self.cache.clear()
        self.cache[key] = im
        return im

    def paper(self, w, h, seed, ear=True):
        """A torn piece of the instruction paper (made once per size)."""
        key = ("paper", w, h, seed, ear)
        if key in self.cache:
            return self.cache[key]
        r = random.Random(seed)
        im = pygame.Surface((w, h), pygame.SRCALPHA)
        fw, fh = self.face.get_size()
        im.fill(self.face.get_at((fw // 2, fh // 2)))
        im.blit(self.face, (0, 0), (r.randrange(max(1, fw - w)), r.randrange(max(1, fh - h)), w, h))
        if w > fw:  # wider than the drawing: go on with its inner part, over the drawn edge
            im.blit(self.face, (fw - 6, 0), (20, 8, w - fw + 6, h))
        top = low = 0
        for x in range(w):
            top, low = (max(0, min(2, v + r.choice((0, 0, 0, 0, 1, -1)))) for v in (top, low))
            for y in (*range(top), *range(h - low, h)):
                im.set_at((x, y), (0, 0, 0, 0))
        for i in range(6 if ear else 0):
            for j in range(6 - i):
                im.set_at((w - 1 - i, j), (0, 0, 0, 0))
        for p in pygame.mask.from_surface(im).outline():
            im.set_at(p, INK)
        return self._keep(key, im)

    def lay(self, im, x, y):
        """Put a piece of paper on the scene, with its shadow."""
        key = ("shadow", id(im))
        if key not in self.cache or self.cache[key][1] is not im:
            self._keep(
                key, (pygame.mask.from_surface(im).to_surface(setcolor=(6, 8, 26, 130), unsetcolor=(0, 0, 0, 0)), im)
            )
        self.s.blit(self.cache[key][0], (x + 2, y + 2))
        self.s.blit(im, (x, y))

    def art(self, name, x, y, alpha=1.0):
        """Draw one of the opening's paper drawings centred on a point."""
        put(self.s, name if not isinstance(name, str) else "paper/" + name, x, y, alpha, True)

    def label(self, txt, w, h, seed, mode=1, col=INK, sub=None):
        """A small piece of paper with one or two centred lines."""
        key = ("label", txt, w, h, seed, mode, col, sub)
        if key in self.cache:
            return self.cache[key]
        im = self.paper(w, h, seed, False).copy()
        t = self.pen(txt, mode, col)
        im.blit(t, ((w - t.get_width()) // 2, (h - 12) // 2 - (6 if sub else 0)))
        if sub:
            t = self.pen(sub, 0, INK_SOFT)
            im.blit(t, ((w - t.get_width()) // 2, (h - 12) // 2 + 6))
        return self._keep(key, im)

    # ---- notes, clock and buttons
    def note(self, ctx, now=None):
        """Top left: what happened last round, or on its back (SHOW P) the friends' probabilities.

        now = (round, actions, None, None): the round that is being shown, before its result is known.
        """
        if ctx.show_p and ctx.bot_names:
            rows = tuple(
                (
                    self.names[pid],
                    tuple((a, round(p * 100)) for a, p in ctx.insight[pid][:3]) if pid in ctx.insight else None,
                )
                for pid in ctx.bot_names
            )
            key = ("odds", rows, bool(ctx.insight))
        else:
            key = ("note", now or self.last)
        if key not in self.cache:
            self._keep(key, self._odds(rows, ctx.insight) if key[0] == "odds" else self._story(now or self.last))
        slide = round(212 * (1 - ease_out((time.time() - self.born) / 0.35)))
        self.lay(self.cache[key], 6 - slide, 6)

    def _titled(self, h, title, right=""):
        """An empty note with an underlined title."""
        im = self.paper(206, h, 7).copy()
        t = self.pen(title, 1)
        im.blit(t, (8, 3))
        pygame.draw.line(im, "#e8606a", (8, 15), (8 + t.get_width(), 15))
        t = self.pen(right, 0, INK_SOFT) if right else None
        if t:
            im.blit(t, (197 - t.get_width(), 3))
        return im

    def _story(self, last):
        """Write a round on the note: every move, then the result and what caused it (once it is known)."""
        if last is None:
            im = self._titled(53, "What just happened")
            for i, line in enumerate(("Everyone starts with 0 bullets", "and one Reflect.")):
                im.blit(self.pen(line, 0, INK), (8, 20 + 13 * i))
            return im
        rnd, acts, events, deaths = last
        name = self.names
        items = []
        if deaths is not None:
            who = out_text([name[d] for d in deaths])
            if self.pen(who).get_width() > 190:
                who = f"{len(deaths)} players are out"
            items = [(who, PEN["red" if deaths else "green"])]
        for kind, a, t in events or ():
            obj = {i: "you" if i == 0 else n for i, n in name.items()}
            items.append(
                {
                    "hit": (f"{name[a]} hit {obj[t]}", INK),
                    "blocked": (f"{name[t]} blocked {obj[a]}", PEN["green"]),
                    "reflected": (f"{name[t]} reflected {obj[a]}", PEN["purple"]),
                    "cancel": (f"{name[a]} and {obj[t]} cancel out", PEN["blue"]),
                    "mg": (f"{name[a]} gunned down {obj[t]}", PEN["red"]),
                    "mg_clash": (f"{name[a]} and {obj[t]} clash", PEN["red"]),
                }[kind]
            )
        rows = (len(acts) + 1) // 2
        placed, x, line = [], 8, 0
        for txt, col in items:  # flow the sentences, at most three lines
            w = self.pen(txt, 0, col).get_width()
            if x > 8 and x + w > 198:
                x, line = 8, line + 1
            if line > 2:
                break
            placed.append((txt, col, x, line))
            x += w + 10
        im = self._titled(
            26 + 13 * rows + 12 * (placed[-1][3] + 1 if placed else 0), "What just happened", f"Round {rnd}"
        )
        for i, (pid, act, target) in enumerate(acts):
            x, y = 8 + 96 * (i % 2), 18 + 13 * (i // 2)
            t = self.pen(name[pid], 0)
            im.blit(t, (x, y))
            x += t.get_width() + 5
            icon = pic(f"paper/mini{ACT_ART[act]}")
            im.blit(icon, (x, y + 6 - icon.get_height() // 2))
            if target is not None:
                im.blit(self.pen("> " + name[target], 0), (x + icon.get_width() + 4, y))
        for txt, col, x, line in placed:
            im.blit(self.pen(txt, 0, col), (x, 21 + 13 * rows + 12 * line))
        return im

    def _odds(self, rows, insight):
        """Write the friends' three likeliest moves of the last round on the back of the note."""
        im = self._titled(24 + 14 * len(rows), "Their odds", "last round")
        for i, (name, mix) in enumerate(rows):
            y = 19 + 14 * i
            im.blit(self.pen(name, 1), (8, y))
            if mix is None:
                im.blit(self.pen("out" if insight else "after round 1", 0, INK_SOFT), (50, y))
            for j, (a, q) in enumerate(mix or ()):
                icon = pic(f"paper/mini{ACT_ART[a]}")
                im.blit(icon, (50 + 47 * j, y + 6 - icon.get_height() // 2))
                im.blit(self.pen(f"{q}%", 0), (66 + 47 * j, y))
        return im

    def corner(self, ctx):
        """Top right: the chosen game, SHOW P and MENU."""
        off = round(140 * (1 - ease_out((time.time() - self.born) / 0.35)))
        txt = (
            "Replay"
            if ctx.replaying
            else "Sample game" if self.sample else f"{len(self.names)} players   {DIFF_LABEL[ctx.cfg['difficulty']]}"
        )
        w = max(118, self.pen(txt).get_width() + 14)
        self.lay(self.label(txt, w, 18, 21, 0), 634 - w + off, 6)
        mouse = pygame.mouse.get_pos()
        if ctx.in_match and ctx.bot_names:
            up = PROB_CAMP.collidepoint(mouse)
            self.lay(
                self.label("Hide P" if ctx.show_p else "Show P", 56, 18, 5, 1, PEN["purple"] if up else INK),
                516 + off,
                28 - up,
            )
            ctx.pbtn_shown = True
        if ctx.in_match:
            up = MENU_CAMP.collidepoint(mouse)
            self.lay(self.label("Menu", 56, 18, 4, 1, PEN["red"] if up else INK), 578 + off, 28 - up)
            ctx.btn_shown = True

    def clock(self, rnd, left=None, frac=0.0):
        """Top middle: the round number and, while choosing, the seconds left."""
        if left is None:
            self.lay(self.label(f"Round {rnd}", 76, 20, 11), 280, 4)
            return
        hurry = left < 3
        key = ("clock", rnd, math.ceil(left), hurry)
        if key not in self.cache:
            im = self.paper(76, 38, 11).copy()
            for txt, y, mode, col in (
                (f"Round {rnd}", 3, 0, INK_SOFT),
                (str(max(0, math.ceil(left))), 14, 2, PEN["red"] if hurry else INK),
            ):
                t = self.pen(txt, mode, col)
                im.blit(t, (38 - t.get_width() // 2, y))
            self._keep(key, im)
        self.lay(self.cache[key], 280 + (random.randint(-1, 1) if hurry else 0), 4)
        key = ("chalk", hurry)
        if key not in self.cache:
            r, im = random.Random(3), pygame.Surface((70, 3), pygame.SRCALPHA)
            for x in range(70):
                for y in range(3):
                    if r.random() < (0.95 if y == 1 else 0.6):
                        im.set_at((x, y), "#ff6a6a" if hurry else "#5fd592")
            self._keep(key, im)
        self.s.blit(self.cache[key], (283, 45), (0, 0, round(70 * frac), 3))

    def circle(self, x, y, w, h, col, phase=0):
        """A crayon ring."""
        key = ("circle", w, h, col, phase)
        if key not in self.cache:
            r, im = random.Random(phase * 9 + w), pygame.Surface((w + 4, h + 4), pygame.SRCALPHA)
            for i in range(4 * (w + h)):
                a, d = i / (4 * (w + h)) * math.tau, r.uniform(-1.2, 0.8)
                if r.random() < 0.8:
                    im.set_at(
                        (round(w / 2 + 2 + (w / 2 + d) * math.cos(a)), round(h / 2 + 2 + (h / 2 + d) * math.sin(a))),
                        col,
                    )
            self._keep(key, im)
        put(self.s, self.cache[key], x, y, 1, True)

    @staticmethod
    def button_rects():
        """The six action papers in window pixels: three on each side of the player."""
        return {
            a: pygame.Rect(2 * (6 + 86 * i if i < 3 else 380 + 86 * (i - 3)), 598, 164, 112)
            for i, a in enumerate(ACT_ORDER)
        }

    def buttons(self, me, players, hover, selected):
        """Draw the action papers; unusable ones are dark and say why."""
        rise = round(70 * (1 - ease_out((time.time() - self.born) / 0.35)))
        for a, r in self.button_rects().items():
            ok, cost, why = button_state(a, me, players)
            key = ("button", a, ok, cost, why)
            if key not in self.cache:
                im = self.paper(82, 56, 40 + ACT_ART[a]).copy()
                put(im, f"paper/icon{ACT_ART[a]}", 41, 18, 1, True)
                word = self.pen(ACT_WORD[a], 1)
                note = self.pen(
                    "once" if a == "reflect" and ok else (cost if ok else why), 0, INK_SOFT if ok else "#8a1420"
                )
                if not ok:  # dark paper first, so the words keep their full strength
                    im.fill((168, 168, 186, 255), special_flags=pygame.BLEND_RGBA_MULT)
                im.blit(word, (41 - word.get_width() // 2, 31))
                im.blit(note, (41 - note.get_width() // 2, 42))
                im.blit(self.pen(ACT_KEY[a], 1, INK_SOFT), (5, 4))
                self._keep(key, im)
            lift = 4 if selected == a or (hover == a and ok and not selected) else 0
            self.lay(self.cache[key], r.x // 2, r.y // 2 - lift + rise)
            if lift:
                self.circle(
                    r.centerx // 2,
                    r.y // 2 - lift + 18,
                    58,
                    30,
                    "#e0483f" if a == "mg" else "#2fae6b",
                    int(time.time() * 5) % 2,
                )

    # ---- speech bubbles
    def _balloon(self, w, seed, c, h=25):
        """An empty piece of paper with a pointed tail at x = c, for something that belongs to one player."""
        im = pygame.Surface((w, h + 5), pygame.SRCALPHA)
        im.blit(self.paper(w, h, seed, False), (0, 0))
        pygame.draw.polygon(im, self.face.get_at((100, 50)), [(c - 3, h - 3), (c + 3, h - 3), (c, h + 2)])
        pygame.draw.lines(im, INK, False, [(c - 4, h - 2), (c, h + 3), (c + 4, h - 2)])
        return im

    def _spot(self, pid, w, over=False):
        """Where a friend's paper of width w goes: (left, top, x of its tail).  over = a sentence before or after the match, when no other papers are there."""
        slot = self.slot[pid]
        x, y = self.trip.seats[slot]["base"]
        if slot == "S3":  # beside the head, the clock is above it
            return min(x + 27, 634 - w), y - 104, 9
        if slot in ("S2", "S4") and not over:  # above the head, clear of the note on the left
            left = max(222, x - w // 2) if slot == "S2" else min(634 - w, x - w // 2)
            return left, y - 137, max(9, min(w - 9, x - left))
        if over and slot in ("S1", "S5"):  # long sentences: above the head
            left = max(6, x + 20 - w) if slot == "S1" else min(634 - w, x - 20)
            return left, y - 137, max(9, min(w - 9, x - left))
        right = slot in ("S4", "S5")  # beside the head, on the outer side
        left = min(634 - w, x + 24) if right else max(6, x - 24 - w)
        return left, y - (112 if over and slot in ("S2", "S4") else 104), 9 if right else w - 9

    def say(self, pid, txt, age, over=False):
        """A speech bubble: words on the instruction paper in the small bold letters.  age = seconds since it appeared."""
        key = ("say", pid, txt, over)
        if key not in self.cache:
            rows = [self.pen(line, 1) for line in txt.split("\n")]
            w = max(t.get_width() for t in rows) + 16
            im = self._balloon(w, 90 + len(txt), 9 if pid == 0 else self._spot(pid, w, over)[2], 12 + 13 * len(rows))
            for i, t in enumerate(rows):
                im.blit(t, (8, 7 + 13 * i))
            self._keep(key, im)
        im = self.cache[key]
        if pid:
            x, y, _ = self._spot(pid, im.get_width(), over)
            y -= im.get_height() - 30  # more lines grow upwards
        else:  # the player's words start beside their head
            x, y = self.trip.seats["You"]["bubble"]
            x, y = x - 29, y - 12
        self.lay(im, x, y + round(7 * (1 - ease_out(age / 0.2))))

    def bubble(self, pid, a, drop):
        """The paper above a player that shows the move and its target."""
        act, target = a["action"], a.get("target")
        key = ("bubble", act, target, pid)
        if key not in self.cache:
            icon = pic(f"paper/small{ACT_ART[act]}")
            t = self.pen("> " + self.names[target], 1) if target is not None else None
            w = 27 + (t.get_width() + 5 if t else 0)
            im = self._balloon(w, 30 + ACT_ART[act], self._spot(pid, w)[2] if pid else w // 2)
            im.blit(icon, (13 - icon.get_width() // 2, 12 - icon.get_height() // 2))
            if t:
                im.blit(t, (25, 7))
            self._keep(key, im)
        im = self.cache[key]
        if pid:
            x, y, _ = self._spot(pid, im.get_width())
            self.lay(im, x, y + drop)
        else:  # the player's paper grows away from their head
            x, y = self.trip.seats["You"]["bubble"]
            self.lay(im, x + im.get_width() // 2 - 13 - im.get_width() // 2, y - 12 + drop)

    # ---- the sample game
    def offer_sample(self, t):
        """The paper on the right of the player.  It is there before a match and after it."""
        r = self.sample_rect()
        over = r.collidepoint(pygame.mouse.get_pos())
        key = ("sample", over)
        if key not in self.cache:
            im = self._balloon(r.w // 2, 91, 9)
            im.blit(self.pen(SAMPLE_WORDS, 1, PEN["blue"] if over else INK), (8, 7))
            self._keep(key, im)
        self.lay(self.cache[key], r.x // 2, r.y // 2 - 2 * over + round(7 * (1 - ease_out(t / 0.2))))

    def spotlight(self, x, y, radius):
        """The sample game: everything turns grey except a circle around what to click (canvas pixels)."""
        frame = self.s.copy()
        if hasattr(pygame.transform, "grayscale"):  # pygame 2.1.4 or newer
            self.s.blit(pygame.transform.grayscale(frame), (0, 0))
        self.s.fill((120, 120, 120), special_flags=pygame.BLEND_RGB_MULT)
        self.s.fill((22, 22, 22), special_flags=pygame.BLEND_RGB_ADD)
        key = ("spot", radius)
        if key not in self.cache:
            hole = pygame.Surface((2 * radius + 1,) * 2, pygame.SRCALPHA)
            pygame.draw.circle(hole, (255, 255, 255, 255), (radius, radius), radius)
            ring = pygame.Surface(hole.get_size(), pygame.SRCALPHA)
            pygame.draw.circle(ring, (255, 255, 255, 255), (radius, radius), radius, 1)
            self._keep(key, (hole, ring))
        hole, ring = self.cache[key]
        lit = pygame.Surface(hole.get_size(), pygame.SRCALPHA)
        lit.blit(frame, (0, 0), (x - radius, y - radius, *hole.get_size()))
        lit.blit(hole, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        self.s.blit(lit, (x - radius, y - radius))
        self.s.blit(ring, (x - radius, y - radius))

    def pointer(self, x, y, down, lines, t, aside=0):
        """A white arrow whose tip is at (x, y), and what to do in white words behind it (aside: so much to the right)."""
        d = -1 if down else 1
        y += d * round(2 + 2 * math.sin(t * 5))
        for grow, col in ((1, "#141230"), (0, "#ffffff")):
            for i in range(-grow, 17 + grow):  # row by row from the tip: a head of 8 rows, then the shaft
                w = min(i, 7) if i < 8 else 1
                if w + grow >= 0:
                    self.s.fill(col, (x - w - grow, y + d * i, 2 * (w + grow) + 1, 1))
        for i, line in enumerate(lines):
            half = self.pen(line, 1).get_width() // 2 + 3
            row = y - 32 - 13 * (len(lines) - 1 - i) if down else y + 21 + 13 * i
            self.glow(line, max(4 + half, min(636 - half, x + aside)), row, "#ffffff", 1, True)

    # ---- the cards of REPLAY
    def replay_cards(self, ctx, players, acts):
        """REPLAY: one paper per friend with the probabilities of this round.

        Two rows with the total of every action, then the targets of Shoot and of the Machine Gun.  A green
        line marks the move the friend made.
        """
        seats = [p for p in players if not p["human"]]
        xs = {1: (142,), 2: (142, 360), 4: (4, 142, 360, 498)}[len(seats)]
        for x, p in zip(xs, seats):
            pid = p["id"]
            mix = ctx.replay_mix.get(pid) if p["alive"] else None
            did = acts.get(pid, {})
            key = ("card", pid, p["alive"], tuple(map(tuple, mix or ())), did.get("action"), did.get("target"))
            if key not in self.cache:
                self._keep(key, self._card(pid, p["alive"], mix, did))
            self.lay(self.cache[key], x, 285)

    def _card(self, pid, alive, mix, did):
        """Write one friend's probabilities."""
        im = self.paper(138, 73, 90 + pid).copy()
        im.blit(self.pen(self.names[pid], 1), (7, 3))
        if not mix:
            im.blit(self.pen("nothing saved" if alive else "out", 0, INK_SOFT), (7, 20))
            return im

        def pct(q):
            """Whole percent; '-' = never."""
            return "-" if q is None or q <= 0 else f"{q * 100:.0f}"

        def mark(x0, x1, y):
            """Underline the move that was made."""
            pygame.draw.line(im, "#2fae6b", (x0, y), (x1, y), 2)

        total = defaultdict(float)
        for a, _, q in mix:
            total[a] += q
        im.blit(self.pen("% per move", 0, INK_SOFT), (46, 3))
        for i, a in enumerate(("reload", "defense", "bomb", "reflect", "shoot", "mg")):
            x, y = 7 + 43 * (i % 3), 15 + 13 * (i // 3)
            icon = pic(f"paper/mini{ACT_ART[a]}")
            im.blit(icon, (x, y + 6 - icon.get_height() // 2))
            t = self.pen(pct(total.get(a)), 0)
            im.blit(t, (x + 17, y))
            if did.get("action") == a:
                mark(x, x + 17 + t.get_width(), y + 11)
        for i, a in enumerate(("shoot", "mg")):
            parts = sorted((e for e in mix if e[0] == a and e[1] is not None), key=lambda e: e[1])
            if not parts:
                continue
            x, y = 7, 42 + 13 * i
            icon = pic(f"paper/mini{ACT_ART[a]}")
            im.blit(icon, (x, y + 6 - icon.get_height() // 2))
            x += 15
            for _, target, q in parts:
                t = self.pen(self.names[target][:2] + pct(q), 0)
                im.blit(t, (x, y))
                if did.get("action") == a and did.get("target") == target:
                    mark(x, x + t.get_width(), y + 11)
                x += t.get_width() + 3
        return im
