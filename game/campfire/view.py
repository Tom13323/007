"""
CAMPFIRE TABLE - THE MATCH DRAWN AROUND THE FIRE
================================================
The friends who sat down in the opening are the opponents.  Only drawing: rules, bots and timer are the same as in the
classic look.  Everything is drawn at 640x360 and doubled, like the opening.  Rectangles and positions that the input
code uses are given in window pixels.  ctx.view is None in the classic look.

CampView is put together from four files:
    view.py                 the scene and the whole screens: choosing, the reveal, the result
    acting.py               what everybody does
    buttons_and_notes.py    everything on paper
    shots_and_sounds.py     the shots
"""

import json
import math
import os
import random
import time
from collections import defaultdict

import pygame

from ..rules import MG_COST, alive_players
from ..screens.table import ACT_KEY, TARGET_KEYS, ease_out
from ..settings import DATA
from .acting import Acting
from .buttons_and_notes import INK, INK_SOFT, PEN, Papers, SAMPLE_WORDS, START_WORDS, out_text
from .scenery import NAVY, library, pic, put, solid
from .shots_and_sounds import Shots

# ============================================================================
#  PLACES, WORDS AND TIMES
# ============================================================================
CAMP_TAG = {"S1": (143, 217), "S2": (222, 186), "S3": (394, 158), "S4": (416, 186), "S5": (495, 217), "You": (318, 338)}
SAMPLE_FADE = 0.3  # seconds from the campfire to the sample game and back
GREET_TIME, GREET_LONG = 2.3, 1.4  # seconds before the question comes, and how long each word stays
RESTART_WORDS = ("Yes!", "Sure", "Why not?", "Let's go")  # one of them answers "Shall we restart?"
READY_ANSWER = 0.5  # seconds from "YES!" to the start of the match, and from the answer after a match to the next one
LATE_GAMES = 8  # after every 8 matches one of the friends asks whether to go home
LATE_BUTTONS = 1.0  # seconds from that question to its buttons, so that nobody clicks it away
LATE_ASK, LATE_REPLY, LATE_SURE = (
    "It's getting late, dude.\nMaybe it's time to go?",
    "Let's play a few more rounds!",
    "Sure!",
)
LATE_TIMES = 1.7, 3.0  # Continue: when the friend answers, and when the next match begins


# ============================================================================
#  CAMPFIRE TABLE
# ============================================================================
class CampView(Acting, Papers, Shots):
    """The campfire scene of one opening, with everything a match has to show on top of it."""

    def __init__(self, g):
        """Take over the seated scene of the opening g."""
        self.trip, self.cast = g.trip, g.trip.cast
        self.s = pygame.Surface((640, 360))
        slots = sorted(self.cast.members, key=lambda k: self.trip.seats[k]["base"][0])  # left to right = seat 1, 2, ...
        self.slot = {0: "You", **{i: k for i, k in enumerate(slots, 1)}}
        self.pid = {k: i for i, k in self.slot.items()}
        self.names = {
            i: "You" if i == 0 else self.cast.members[k].get("name") or f"Friend {i}" for i, k in self.slot.items()
        }
        self.t0 = time.time() - (g.u - 10.8)  # the scene's own clock runs on
        self.born = time.time()  # the papers slide in once
        self.out, self.shake, self.winner = set(), {}, None
        self.last = None  # (round, actions, events, deaths) of the last shown round
        self.cache = {}
        self.base_draw = self.cast.draw
        self.cast.draw, self.trip.sitting = self._friend, self._player
        self.face = pic("paper/note0").subsurface((7, 6, 218, 104)).copy()
        self.lib, self.rules = self._library()  # the animations after a round and their timetable
        self.clips = {}
        self.show_plan, self.show_t, self.show_from = None, 0.0, (None, 0.0)
        self.frame = self.cast.frame  # width, height and rows to the ground of a friend's picture
        self.lead = self.lib["clap"]["reveal"]  # seconds of clapping before the choices
        self.phase, self.until = "ready", 0.0  # what the friends may do to pass the time, and how long
        self.dice, self.pastime = random.Random(), {}  # own dice: never those of the bots
        self.grudge = defaultdict(int)  # {(player, attacker): attacks since the last long look}
        self.luck = (
            random.Random().random()
        )  # what the reactions of a match are drawn from (see plan); REPLAY uses the number of its match again
        self.clapped, self.asker, self.reply = 0, None, None
        self.shot_sounds = []
        self.fresh = set()  # who went out in the round that is being shown: not happy yet
        self.sample, self.clear_at = (
            False,
            0.0,
        )  # True: this is the sample game; until when the picture comes out of the dark

    @staticmethod
    def _library():
        """Return friends.json (order and speed of every action) and friends_show.json (who does what after a round)."""
        with open(os.path.join(DATA, "friends_show.json"), encoding="utf-8") as f:
            return library(), json.load(f)

    # ---- the pieces of the screen
    def chest(self, pid):
        """Where shots start and land."""
        x, y = self.trip.seats[self.slot[pid]]["base"]
        return x, y - (62 if pid == 0 else 46)

    def layout(self, players):
        """Positions in window pixels, for build_schedule."""
        return {p["id"]: tuple(2 * v for v in self.chest(p["id"])) for p in players}

    def on_player(self, pid, pos):
        """True when the window position is on that player."""
        x, y = self.trip.seats[self.slot[pid]]["base"]
        up = 24 if pid else 0
        return pygame.Rect(2 * x - 76, 2 * y - 170 - up, 152, 204 + up).collidepoint(pos)

    def scene(self, players, alive=None, bullets=None, shake=None, tnow=0.0, rings=(), ring_col=None):
        """The fire, everybody around it, crayon rings (possible targets) and the line under every seat."""
        shown = {p["id"]: p["alive"] if alive is None else alive.get(p["id"], p["alive"]) for p in players}
        self.out = {pid for pid, ok in shown.items() if not ok}
        self.shake = {pid: round(3 * math.sin(tnow * 70 + pid)) for pid in shake or ()}
        self.trip.camp(self.s, time.time() - self.t0)
        for pid in rings:
            x, y = self.trip.seats[self.slot[pid]]["base"]
            self.circle(x, y - 10, 88, 24, ring_col, int(time.time() * 5) % 2)
        for p in players:
            pid = p["id"]
            x, y = CAMP_TAG[self.slot[pid]]
            if not shown[pid]:
                w = self.pen(
                    self.names[pid], 1
                ).get_width()  # words instead of a cross: nothing covers the falling and the cheering
                x -= (w + 6 + self.pen("out", 1).get_width()) // 2
                self.glow(self.names[pid], x, y, "#c6cae0", 1)
                self.glow("out", x + w + 6, y, "#ff9a8c", 1)
                continue
            n = str(p["bullets"] if bullets is None else bullets.get(pid, p["bullets"]))
            w = self.pen(self.names[pid], 1).get_width()
            wn = self.pen(n, 1).get_width()
            x -= (w + wn + 36) // 2
            self.glow(self.names[pid], x, y, "#fff1d0", 1)
            self.art("mini3", x + w + 11, y + 6)
            self.glow(n, x + w + 19, y, "#ff8a7a" if int(n) >= MG_COST else "#ffd36a", 1)
            self.art("mini2", x + w + wn + 30, y + 6, 1.0 if p["has_reflect"] else 0.3)  # Reflect still available?
            if not p["has_reflect"]:
                pygame.draw.line(self.s, "#ff7a6b", (x + w + wn + 24, y + 11), (x + w + wn + 36, y + 1))

    # ---- whole screens
    def choose(self, ctx, me, players, rnd, left, limit, hover, pending, opps):
        """The player is choosing an action or a target."""
        self.again = lambda: self.choose(ctx, me, players, rnd, left, limit, hover, pending, opps)
        self.winner = self.show_plan = None
        self.phase, self.until, self.fresh = "choose", time.time() + left, set()
        self.scene(
            players,
            rings=[p["id"] for p in opps] if pending else (),
            ring_col="#ff6a5e" if pending == "mg" else "#ffd54a",
        )
        if pending:
            for i, p in enumerate(opps):
                x, y = self.trip.seats[self.slot[p["id"]]]["base"]
                self.lay(self.label(TARGET_KEYS[i], 17, 18, 60 + i), x - 60, y - 74)
            keys = " ".join(TARGET_KEYS[: len(opps)])
        if self.sample:  # the white arrow says what to do
            pass
        elif pending:
            self.glow(
                "Who gets the Machine Gun?" if pending == "mg" else "Shoot who?",
                318,
                52,
                "#ff9a8c" if pending == "mg" else "#ffd36a",
                0,
                True,
            )
            self.glow(f"{keys} or click.  {ACT_KEY[pending]}: back", 318, 64, "#e2e6ff", 0, True)
        else:
            self.glow("Pick one. It is final.", 318, 52, "#e2e6ff", 0, True)
        self.note(ctx)
        self.corner(ctx)
        self.clock(rnd, left, max(0.0, min(1.0, left / limit)))
        self.buttons(me, players, hover, pending)

    def reveal(self, ctx, players, acts, alive, bullets, shake, sched, t, deaths, banner):
        """One moment of the round's animation.  banner = seconds since the result appeared, or None."""
        self.winner = None
        if t != self.show_from[0]:  # REPLAY waits at the last t: the figures move on meanwhile
            self.show_from = (t, time.time())
        self.show_t = t + time.time() - self.show_from[1]
        self.sounds()
        self.scene(players, alive, bullets, shake, t)
        self.effects(sched, t)
        pop = ease_out(t / 0.5)
        for pid, a in acts.items():
            if (
                alive.get(pid) or banner is not None or self.show_plan
            ) and pop > 0.15:  # also what the friends who are out chose
                self.bubble(pid, a, round(7 * (1 - pop)))
        if ctx.replay_mix is not None:
            self.replay_cards(ctx, players, acts)
        if banner is not None or ctx.show_p and ctx.bot_names:
            self.note(ctx)
        elif t >= 0:  # this round's choices, never the result of the round before
            self.note(
                ctx, (ctx.round_no, tuple((pid, a["action"], a.get("target")) for pid, a in acts.items()), None, None)
            )
        self.corner(ctx)
        self.clock(ctx.round_no)
        if banner is not None:
            msg = out_text([self.names[d] for d in deaths])
            mode = 2 if self.pen(msg, 2).get_width() < 205 else 1
            self.glow(msg, 318, 29, "#ff9a8c" if deaths else "#8fe6b0", mode, True)
        self.glow(
            "Space: next   Esc: stop" if ctx.replaying else "Space: continue" if banner is not None else "Space: skip",
            562 if ctx.replaying else 575,
            28 if ctx.replaying else 50,
            "#e2e6ff",
            0,
            True,
        )

    def confirm(self, yes, no):
        """Ask whether to leave the match.  The match waits behind the question, but the fire goes on."""
        self.show_from = (self.show_from[0], time.time())  # nobody's action moves on meanwhile
        self.again()
        put(self.s, solid((640, 360), NAVY), 0, 0, 0.5)
        self.lay(self.paper(214, 92, 71), 213, 128)
        for txt, y, mode, col in (
            ("End the sample game?" if self.sample else "End this match?", 139, 1, INK),
            ("You go back to the campfire." if self.sample else "You go back to Game Setup.", 156, 0, INK_SOFT),
        ):
            im = self.pen(txt, mode, col)
            self.s.blit(im, (320 - im.get_width() // 2, y))
        mouse = pygame.mouse.get_pos()
        for r, txt, col in ((yes, "Leave (Y)", PEN["red"]), (no, "Stay (N)", PEN["green"])):
            up = 2 if r.collidepoint(mouse) else 0
            self.lay(self.label(txt, r.w // 2, r.h // 2, 80 + len(txt), 1, col), r.x // 2, r.y // 2 - up)

    def asks_at(self, players):
        """Seconds from the end of the match to the question: first the applause for the winner."""
        return self.rules["applause_seconds"] if len(alive_players(players)) == 1 else 1.0

    def over(self, ctx, players, rounds, rec, buttons, t, late=False):
        """The match is over: who won, and what next.  late = one of the friends wants to go home."""
        self.show_plan = None
        live = alive_players(players)
        who = live[0]["id"] if len(live) == 1 else None
        if self.winner is None and who is not None or self.phase != "over":
            self.won_at = time.time()
        if self.phase != "over":
            self.phase, self.pastime, self.clapped, self.reply = "over", {}, 0, None
            self.asker = self.dice.choice([p["id"] for p in players if p["id"]])
        self.winner = who
        self.sounds()
        self.scene(players)
        msg = "Nobody is left" if who is None else ("You win!" if who == 0 else f"{self.names[who]} wins")
        self.glow(msg, 318, 8 - round(30 * (1 - ease_out(t / 0.6))), "#ffd36a" if who == 0 else "#fff1d0", 2, True)
        st = ctx.stats
        lines = (
            f"The match lasted {rounds} round{'' if rounds == 1 else 's'}.",
            (
                f"You {st['wins']}    Friends {st['losses']}    Draws {st['draws']}"
                if rec
                else "The sample game is not saved." if self.sample else "This game could not be saved."
            ),
        )
        key = ("result", lines)
        if key not in self.cache:
            im = self.paper(216, 34, 61).copy()
            for i, line in enumerate(lines):
                txt = self.pen(line, 0, INK_SOFT if i and rec else (PEN["red"] if i else INK))
                im.blit(txt, (108 - txt.get_width() // 2, 4 + 13 * i))
            self._keep(key, im)
        self.lay(self.cache[key], 210, 30)
        asked = t - self.asks_at(players)
        if self.reply:
            asked = max(asked, t - self.reply[1] + 0.2)
        since = t - self.reply[1] if self.reply else 0.0
        if late and since >= LATE_TIMES[0]:
            self.say(self.asker, LATE_SURE, since - LATE_TIMES[0], True)
        elif asked >= 0:
            self.say(self.asker, LATE_ASK if late else "Shall we restart?", asked, True)
        if self.reply:
            self.say(0, self.reply[0], since)
        elif not self.sample and not late:
            self.offer_sample(t)
        mouse = pygame.mouse.get_pos()
        for label, sub, col, r in buttons:
            up = 3 if r.collidepoint(mouse) else 0
            self.lay(self.label(label, r.w // 2, r.h // 2, 80 + len(label), 1, col, sub), r.x // 2, r.y // 2 - up)

    def answer(self, t, late=False):
        """The player wants another match: what they say, and when (seconds of the result screen)."""
        self.reply = (LATE_REPLY if late else self.dice.choice(RESTART_WORDS), t)

    # ---- before the match
    def greet(self, lines, t):
        """The player has just sat down.  lines = [(friend, word, from second, already waving?), ...]."""
        for line in lines:
            pid, word, at = line[:3]
            if t >= at and not line[3]:
                line[3] = True
                self.pastime[pid] = (
                    "wave",
                    time.time(),
                    time.time() + self._long(pid, "wave"),
                )  # waves while saying it
        self.trip.camp(self.s, time.time() - self.t0)
        for pid, word, at, _ in lines:
            if at <= t < at + GREET_LONG:
                self.say(pid, word, t - at, True)

    def ready(self, asker, t, answered):
        """Before the match: a friend asks, and the player answers.  answered = seconds since the answer, or None."""
        self.trip.camp(self.s, time.time() - self.t0)
        self.say(asker, "Are you ready?", t, True)
        if answered is None:
            over = self.start_rect().collidepoint(pygame.mouse.get_pos())
            im = self.label(START_WORDS, 238, 26, 97, 1, PEN["blue"] if over else INK)
            self.lay(
                im,
                320 - im.get_width() // 2,
                30 + round(math.sin(t * 2.4)) - 2 * over - round(9 * (1 - ease_out(t / 0.2))),
            )
            self.offer_sample(t)
        else:
            self.say(0, "YES!", answered)

    @staticmethod
    def start_rect():
        """The paper that starts the match, in window pixels."""
        return pygame.Rect(402, 54, 476, 64)

    def sample_rect(self):
        """The paper beside the player that starts the sample game, in window pixels."""
        return pygame.Rect(700, 480, 2 * (self.pen(SAMPLE_WORDS, 1).get_width() + 16), 60)

    # ---- the window
    def show(self, screen):
        """Double the picture onto the window."""
        dark = (self.clear_at - time.time()) / SAMPLE_FADE
        if dark > 0:
            put(self.s, solid((640, 360), NAVY), 0, 0, min(1.0, dark))
        pygame.transform.scale(self.s, screen.get_size(), screen)
        pygame.display.flip()
