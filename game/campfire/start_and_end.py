"""
CAMPFIRE - START AND END
========================
    OPENING     plays the opening, lets the friends say hello, and asks "Are you ready?"
    FAREWELL    after Quit: everybody stands up, the camera rises to the stars, and the program closes
"""

import json
import math
import os
import random
import time

import pygame

from ..bots.neural_v1 import get_nn, nn_status
from ..bots.neural_v2 import get_nn2, nn2_status
from ..screens.match import key_of
from ..screens.menu import sample_game
from ..screens.table import QuitGame, ease_out
from ..settings import DATA
from .buttons_and_notes import INK
from .opening import Opening
from .scenery import NAVY, dot, pic, put, solid
from .shots_and_sounds import CRICKET_VOLUME, FIRE_VOLUME, background
from .view import CampView, GREET_TIME, READY_ANSWER

# ============================================================================
#  OPENING
# ============================================================================
# The forest path, the paper, Game Setup and the walk to the fire (opening.py); then the match starts with the
# choices made on the paper.
SAT_DOWN = 13.9  # the opening's clock when the player sits
WALK_FASTER, ARRIVE_FASTER = 1.6, 1.3  # how much faster than drawn the forest path and the last steps to the stump are
GREET_WORDS = ("Hello!", "Hi!", "Come on!")  # what one or two friends say when the player has sat down
READY_WAIT = 0.25  # a click or Space this soon after the question was meant for the walk, not for the question


def play_opening(ctx, cfg, start="title"):
    """Play the campfire opening and return cfg with the choices made on the back of the paper.

    start is 'title' when the game starts, or 'paper_back' after a match (the paper comes out again on
    Game Setup).
    """
    ctx.view = None
    get_nn()
    get_nn2()
    setup = {
        "difficulty": cfg["difficulty"],
        "timer": cfg["timer"],
        "unavailable": {"neural": nn_status(), "neural2": nn2_status()},
    }
    g = Opening(start, setup)
    scale = max(1, ctx.screen.get_width() // 640)
    cursor = None
    background(0, "crickets.ogg", CRICKET_VOLUME)
    background(1, "fire.ogg", 0)  # back from the camp to the paper
    ctx.clock.tick()
    while True:
        dt = min(ctx.clock.tick(60) / 1000, 0.05)
        mouse = tuple(v // scale for v in pygame.mouse.get_pos())
        if g.u is not None and 1.4 <= g.u < 13.0:  # the walk to the fire
            dt *= WALK_FASTER if g.u < 10.8 else ARRIVE_FASTER
        g.step(dt, mouse)
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                raise QuitGame
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE and g.state == "TITLE":
                    raise QuitGame  # Esc on the title page leaves the game
                g.action(e.key)
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                g.mouse = tuple(v // scale for v in e.pos)
                g.action()
        if g.leave:  # "Quit game" on Game Setup
            raise QuitGame
        hand = g.hit() is not None
        if hand != cursor:
            cursor = hand
            try:
                pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_HAND if hand else pygame.SYSTEM_CURSOR_ARROW)
            except pygame.error:
                pass
        if g.u is not None and g.u >= 10.8:  # the camp comes into sight
            background(1, "fire.ogg", FIRE_VOLUME)
        if g.u is not None and g.u >= SAT_DOWN:
            break
        pygame.transform.scale(g.render(), ctx.screen.get_size(), ctx.screen)
        pygame.display.flip()
    try:
        pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_ARROW)
    except pygame.error:
        pass
    res = g.settings.result()
    ctx.view = CampView(g)
    ask_ready(ctx)
    new = dict(cfg)
    new.update(opponents=res["opponents"], difficulty=res["difficulty"], timer=res["timer"])
    return new


def ask_ready(ctx):
    """Everybody sits: one of the friends asks "Are you ready?" and the match starts after the player's "YES!".

    The match starts with a click on the paper at the top or with Space.  The paper beside the player starts the
    sample game; afterwards both papers are here again.
    """
    view = ctx.view
    dice = random.Random()
    # first one or two friends say hello, from different sides of the fire; a press goes on to the question
    left = [pid for pid in view.slot if pid and view.trip.seats[view.slot[pid]]["base"][0] <= 319]
    right = [pid for pid in view.slot if pid and pid not in left]
    sides = [side for side in (left, right) if side]
    dice.shuffle(sides)
    words = dice.sample(GREET_WORDS, len(GREET_WORDS))
    lines = [[dice.choice(side), words[i], 0.1 + 0.7 * i, False] for i, side in enumerate(sides)][
        : dice.choice((1, 2, 2))
    ]
    view.phase, t0, t = "greet", time.time(), 0.0
    while t < GREET_TIME:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                raise QuitGame
            if (
                e.type == pygame.MOUSEBUTTONDOWN
                and e.button == 1
                or e.type == pygame.KEYDOWN
                and key_of(e) in (pygame.K_SPACE, pygame.K_RETURN)
            ):
                t0 = -1e9
        t = time.time() - t0
        if t < GREET_TIME:
            view.greet(lines, t)
            view.show(ctx.screen)
        ctx.clock.tick(60)
    view.phase = "ready"
    asker = dice.choice([pid for pid in view.slot if pid])
    t0, answer = time.time(), None
    while answer is None or time.time() - t0 - answer < READY_ANSWER:
        t = time.time() - t0
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                raise QuitGame
            click = e.type == pygame.MOUSEBUTTONDOWN and e.button == 1
            if click and answer is None and t >= READY_WAIT and view.sample_rect().collidepoint(e.pos):
                sample_game(ctx)  # as often as the player likes; then the question comes again
                view.phase, asker = "ready", dice.choice([pid for pid in view.slot if pid])
                t0 = time.time()
                t = 0.0
                break
            pressed = (
                click
                and view.start_rect().collidepoint(e.pos)
                or e.type == pygame.KEYDOWN
                and key_of(e) in (pygame.K_SPACE, pygame.K_RETURN)
            )
            if pressed and answer is None and t >= READY_WAIT:
                answer = t
        view.ready(asker, t, None if answer is None else t - answer)
        view.show(ctx.screen)
        ctx.clock.tick(60)
    view.born = time.time()  # now the papers of the match slide in


# ============================================================================
#  FAREWELL
# ============================================================================
CALL_WORDS, CALL_TIME = (
    "Time to go home!",
    1.4,
)  # after Quit a parent calls from far away on the left, then everybody stands up
CAMERA_UP, CAMERA_HIGH = (2.2, 5.4), 430  # when the camera rises, and how many rows
SHOOTING_STAR, LEAVE_FADE, LEAVE_END = 5.9, 7.2, 8.1  # then it gets dark and the program closes


def farewell(view, t):
    """Draw the end of the game, t seconds after Quit: all stand up, then the camera rises to the stars and everybody sinks out of sight."""
    if view.phase != "leave":
        view.before, view.show_plan = view.s.copy(), None  # the last picture with its papers melts away
        view.phase = "leave"
        view.ground = pygame.Surface((640, 360))
        view.sky = pic("scene_campfire/sky_up")
        with open(os.path.join(DATA, "sky_up_stars.json"), encoding="utf-8") as f:
            view.high_stars = json.load(f)["stars"]
    view.leave_t = max(0.0, t)
    since = t + CALL_TIME
    (t0, t1), fade = CAMERA_UP, max(0.0, min(1.0, (t - LEAVE_FADE) / (LEAVE_END - LEAVE_FADE)))
    q = max(0.0, min(1.0, (t - t0) / (t1 - t0)))
    up = round(CAMERA_HIGH * q * q * q * (q * (6 * q - 15) + 10))  # starts and stops softly
    if up < 360:
        view.trip.camp(view.ground, time.time() - view.t0)
        view.s.blit(view.ground, (0, up))
    view.s.blit(view.sky, (0, up - 440))
    for i, (x, y, size) in enumerate(view.high_stars):
        y += up - 440
        if 0 <= y < 360:
            light = 0.5 + 0.5 * math.sin(t * (1.3 + i % 5 * 0.55) + i * 1.7)
            put(view.s, dot("#ffffff" if size == 2 else "#0a1450"), x, y, light * (0.9 if size == 2 else 0.6))
            if size == 2:
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    put(view.s, dot("#d6e4ff"), x + dx, y + dy, light * 0.8)
    q = (t - SHOOTING_STAR) / 0.55  # one shooting star
    if 0 <= q < 1:
        for i in range(26):
            x, y = 392 + 116 * q - 2 * i, 58 + 46 * q - round(0.8 * i)
            put(
                view.s,
                dot("#ffffff" if i < 3 else "#a9c4ff"),
                round(x),
                y,
                (1 - i / 26) * min(1, 4 * (1 - q)) * min(1, 6 * q),
            )
    if since < 0.35:
        put(view.s, view.before, 0, 0, 1 - since / 0.35)
    if since >= 0.1 and t < 1.9:  # it comes from the dark on the left, where nobody is seen
        if "call" not in view.cache:
            words = view.pen(CALL_WORDS, 1)
            w = words.get_width() + 16
            im = pygame.Surface((w + 7, 25), pygame.SRCALPHA)
            im.blit(view.paper(w, 25, 93, False), (7, 0))
            pygame.draw.polygon(im, view.face.get_at((100, 50)), [(9, 9), (9, 15), (1, 12)])
            pygame.draw.lines(im, INK, False, [(8, 8), (0, 12), (8, 16)])
            im.blit(words, (15, 7))
            view._keep("call", im)
        im = view.cache["call"]
        view.lay(
            im, 2 - round((im.get_width() + 4) * ((1 - ease_out((since - 0.1) / 0.3)) + max(0.0, (t - 1.6) / 0.3))), 78
        )
    if fade:
        put(view.s, solid((640, 360), NAVY), 0, 0, fade)


def play_farewell(ctx):
    """After Quit: everybody stands up and the camera looks up to the stars, then the program closes.  A key or a click ends it at once."""
    t0, quiet = time.time() + CALL_TIME, 0  # t < 0: only the call from home
    while (t := time.time() - t0) < LEAVE_END:
        for e in pygame.event.get():
            if (
                e.type == pygame.QUIT
                or t > 0.4 - CALL_TIME
                and (e.type == pygame.KEYDOWN or e.type == pygame.MOUSEBUTTONDOWN and e.button == 1)
            ):
                return
        if quiet == 0 and t >= CAMERA_UP[0] + 0.6:
            quiet = 1
            background(1, "fire.ogg", 0)  # the fire stays behind
        elif quiet == 1 and t >= LEAVE_END - 1.5:
            quiet = 2
            background(0, "crickets.ogg", 0)
        farewell(ctx.view, t)
        ctx.view.show(ctx.screen)
        ctx.clock.tick(60)
