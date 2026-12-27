"""
UI - TUTORIAL, SAMPLE GAME AND MENU
===================================
    SAMPLE GAME         a scripted 1 vs 4 teaching game that is never recorded (both looks)
    TUTORIAL AND MENU   title page, instructions and Game Setup of the classic look (--classic); at the
                        campfire they are drawn on paper, see campfire/opening.py
"""

import math
import os
import time

import pygame

from ..bots.neural_v1 import get_nn, nn_status
from ..bots.neural_v2 import get_nn2, nn2_status
from ..campfire.scenery import Cast, NAVY, library, put, solid
from ..campfire.view import CampView, SAMPLE_FADE
from ..rules import make_player, resolve_round
from ..settings import FAST_TIMER, ROOT
from .match import build_schedule, draw_sched, game_over, key_of, mode_stats, play_reveal, pump_events, stats_line
from .table import (
    ACT_COLOR,
    ACT_KEY,
    ACT_NAME,
    AVATAR_COLORS,
    AV_R,
    C_BG,
    C_BLUE,
    C_GOLD,
    C_GREEN,
    C_MUTED,
    C_PANEL,
    C_PANEL2,
    C_RED,
    C_TEXT,
    H,
    ReturnToMenu,
    TARGET_KEYS,
    W,
    button_rects,
    draw_buttons,
    draw_header,
    draw_icon,
    draw_log,
    draw_table,
    layout,
    rrect,
    text,
    wrap,
)

# ============================================================================
#  SAMPLE GAME
# ============================================================================
# Five fixed rounds.  The screen turns grey except for the button the player has to press.
# Sample game: a fixed 1 vs 4 game.  One entry per round: every player's (action, target), what to tell the
# player, an extra line for the result (or None).  Seat 0 is the player, who can only make the shown move.
SAMPLE_ROUNDS = [
    (
        {0: ("reload", None), 1: ("reload", None), 2: ("reload", None), 3: ("reload", None), 4: ("reload", None)},
        "Click here or press [1] to gain one bullet",
        None,
    ),
    (
        {0: ("defense", None), 1: ("shoot", 0), 2: ("reload", None), 3: ("shoot", 1), 4: ("defense", None)},
        "Click here or press [3] to defend",
        None,
    ),
    (
        {0: ("reload", None), 2: ("reload", None), 3: ("reflect", None), 4: ("shoot", 3)},
        "Click here or press [1] to gain one bullet",
        None,
    ),
    (
        {0: ("shoot", 2), 2: ("bomb", None), 3: ("reload", None)},
        "Click here or press [2] to shoot",
        "You and Bot 2: bullets cancelled",
    ),
    ({0: ("reflect", None), 2: ("shoot", 0)}, "Click here or press [5] to reflect", None),
]
SAMPLE_TARGET_HINT = "Click here to confirm your target"


def spotlight(ctx, center, radius):
    """Turn the drawn frame grey except for a circle that keeps its normal brightness."""
    s = ctx.screen
    frame = s.copy()
    if hasattr(pygame.transform, "grayscale"):  # pygame 2.1.4 or newer
        s.blit(pygame.transform.grayscale(frame), (0, 0))
    s.fill((120, 120, 120), special_flags=pygame.BLEND_RGB_MULT)
    s.fill((22, 22, 22), special_flags=pygame.BLEND_RGB_ADD)
    lit = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
    lit.blit(frame, (0, 0), pygame.Rect(center[0] - radius, center[1] - radius, radius * 2, radius * 2))
    mask = pygame.Surface(lit.get_size(), pygame.SRCALPHA)
    pygame.draw.circle(mask, (255, 255, 255, 255), (radius, radius), radius)
    lit.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
    s.blit(lit, (center[0] - radius, center[1] - radius))
    pygame.draw.circle(s, (255, 255, 255), center, radius, 2)


def hint_arrow(ctx, tip, down, hint, t):
    """Draw a white arrow that ends at `tip` (pointing down or up) with white text beside it."""
    s = ctx.screen
    d = -1 if down else 1  # the arrow's tail is above (-1) or below (+1) its tip
    x, y = tip[0], tip[1] + d * int(4 + 4 * math.sin(t * 5))
    pygame.draw.line(s, (255, 255, 255), (x, y + d * 14), (x, y + d * 50), 7)
    pygame.draw.polygon(s, (255, 255, 255), [(x, y), (x - 14, y + d * 20), (x + 14, y + d * 20)])
    right = not down or not 400 < x < 830  # text on the side that does not cover "You"
    rows = wrap(ctx, "med", hint, (W - x if right else x) - 50)
    for i, ln in enumerate(rows):
        text(
            ctx,
            "med",
            ln,
            (
                x + (28 if right else -28),
                tip[1] + (32 if not down else -7) + (i - (0 if not down else len(rows) - 1)) * 34,
            ),
            (255, 255, 255),
            "midleft" if right else "midright",
            shadow=True,
        )


def sample_turn(ctx, players, round_no, action, target, hint):
    """Wait until the player makes the one move the sample game asks for.  The timer stands at 10."""
    me = players[0]
    view = ctx.view
    pos = layout(players, 0, view)
    btn = view.button_rects()[action] if view else button_rects()[action]
    picking = False  # True = the action is chosen, now the target
    t0 = time.time()
    while True:
        ctx.clock.tick(60)
        now = time.time()
        for e in pump_events(ctx):
            click = e.pos if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 else None
            key = key_of(e) if e.type == pygame.KEYDOWN else None
            if picking:
                x, y = pos[target]
                if (
                    click
                    and (
                        view.on_player(target, click)
                        if view
                        else (click[0] - x) ** 2 + (click[1] - y) ** 2 <= (AV_R + 16) ** 2
                    )
                ) or key == getattr(pygame, "K_" + TARGET_KEYS[0].lower()):
                    return
            elif (click and btn.collidepoint(click)) or key == getattr(pygame, "K_" + ACT_KEY[action]):
                if target is None:
                    return
                picking, t0 = True, now
        if view:  # the campfire: the clock stands still until the right move is made
            limit = ctx.cfg["timer"]
            view.choose(
                ctx,
                me,
                players,
                round_no,
                limit,
                limit,
                None,
                action if picking else None,
                [players[target]] if picking else [],
            )
            if picking:
                x, y = view.trip.seats[view.slot[target]]["base"]
                view.spotlight(x, y - 58, 58)
                view.pointer(x, y + 18, False, [SAMPLE_TARGET_HINT], now - t0, 38)
            else:
                view.spotlight(btn.centerx // 2, btn.centery // 2, 50)
                cut = hint.index("]") + 1
                view.pointer(btn.centerx // 2, btn.centery // 2 - 53, True, [hint[:cut], hint[cut:].strip()], now - t0)
            view.show(ctx.screen)
            continue
        draw_header(ctx, round_no, ctx.cfg["label"])
        pygame.draw.rect(ctx.screen, C_GREEN, (0, 0, W, 10))
        text(ctx, "title", str(ctx.cfg["timer"]), (W // 2, 50), C_TEXT, "midtop", shadow=True)
        draw_table(
            ctx,
            players,
            pos,
            rings={target: C_BLUE} if picking else None,
            tnow=now,
            number_badges={target: TARGET_KEYS[0]} if picking else None,
        )
        draw_log(ctx)
        draw_buttons(ctx, me, players, selected=action if picking else None)
        if picking:
            x, y = int(pos[target][0]), int(pos[target][1]) + 14
            spotlight(ctx, (x, y), 104)
            hint_arrow(ctx, (x, y + 112), False, SAMPLE_TARGET_HINT, now - t0)
        else:
            spotlight(ctx, btn.center, 114)
            hint_arrow(ctx, (btn.centerx, btn.centery - 120), True, hint, now - t0)
        pygame.display.flip()


def sample_view(view):
    """The campfire of the sample game: the friends who are here, and others on the free seats until there are four."""
    seats = [s for s in library()["seats"]["5"]]
    here = {("S2" if slot == "S3" else slot): m["id"] for slot, m in view.cast.members.items()}
    free = [p["id"] for p in library()["people"] if p["id"] not in here.values()]
    view.dice.shuffle(free)
    trip = view.trip
    trip.cast = Cast(trip.seats, 5, view.dice.randrange(2**30), friends=[here.get(s) or free.pop() for s in seats])
    new = CampView(type("Seated", (), {"trip": trip, "u": 10.8 + time.time() - view.t0}))
    new.sample, new.clear_at = True, time.time() + SAMPLE_FADE
    return new


def fade_out(ctx):
    """The campfire gets dark for a moment."""
    view, last, t0 = ctx.view, ctx.view.s.copy(), time.time()
    while (q := (time.time() - t0) / SAMPLE_FADE) < 1:
        ctx.clock.tick(60)
        view.s.blit(last, (0, 0))
        put(view.s, solid((640, 360), NAVY), 0, 0, q)
        view.show(ctx.screen)


def sample_game(ctx):
    """Play the scripted teaching game.  Nothing is recorded and no bot learns from it.

    The real rules engine and the real round animation are used; only the moves are fixed.  < MENU leaves it.
    """
    old_cfg, old_log, old_view, old_round = ctx.cfg, ctx.log, ctx.view, getattr(ctx, "round_no", 0)
    old_stats, old_names, old_insight = ctx.stats, ctx.bot_names, ctx.insight
    ctx.cfg = {
        "label": "SAMPLE GAME  |  1 vs 4 Bots  |  Space = skip",
        "timer": 10,
        "opponents": 4,
        "difficulty": "easy",
    }
    if old_view:
        fade_out(ctx)
        ctx.view = sample_view(old_view)
    ctx.log = [
        ("Everyone starts with 0 bullets and one Reflect charge.", C_MUTED),
        ("Reload is risky: anyone who attacks you kills you.", C_MUTED),
    ]
    ctx.insight, ctx.bot_names = {}, {}
    players = [
        make_player(i, ctx.view.names[i] if ctx.view else "You" if i == 0 else f"Bot {i}", i == 0) for i in range(5)
    ]
    ctx.in_match = True
    try:
        for round_no, (moves, hint, note) in enumerate(SAMPLE_ROUNDS, 1):
            ctx.round_no = round_no
            sample_turn(ctx, players, round_no, moves[0][0], moves[0][1], hint)
            outcome = resolve_round(players, {i: {"action": a, "target": t} for i, (a, t) in moves.items()})
            ctx.reveal_note = note
            play_reveal(ctx, players, outcome)
            players = outcome["players"]
        ctx.in_match = False
        game_over(ctx, players, len(SAMPLE_ROUNDS), sample=True)
    except ReturnToMenu:
        pass
    finally:
        ctx.in_match, ctx.reveal_note, ctx.cfg, ctx.log, ctx.round_no = (
            False,
            None,
            old_cfg,
            old_log if old_view else [],
            old_round,
        )
        ctx.stats, ctx.bot_names, ctx.insight = old_stats, old_names, old_insight
        if old_view:  # back to the friends who were here before
            fade_out(ctx)
            old_view.trip.cast, old_view.trip.sitting = old_view.cast, old_view._player
            old_view.clear_at = time.time() + SAMPLE_FADE
            ctx.view = old_view


# ============================================================================
#  TUTORIAL AND MENU
# ============================================================================
# Title page background: a pine forest at night with white tree contours.  Optional: if the file is missing, the
# title page uses the plain background.
TUTORIAL = [  # (title, lines): page 1 = title page, page 2 = Instruction
    ("007", ["Multi-round simultaneous decision games, see who's the last to survive."]),
    ("Instruction", None),
]
# page 2: (action, description) in two columns, left column top to bottom, then the right column
INSTRUCTION_COLS = [
    [
        ("reload", "+1 bullet, defenseless"),
        ("defense", "free, defend bullets"),
        ("reflect", "only once, reflect bullets & kill attacker"),
    ],
    [
        ("shoot", "-1 bullet, attack another player"),
        ("bomb", "-(living players - 1) bullets, shoot everyone else"),
        ("mg", "-10 bullets, neglect defense and reflect"),
    ],
]
# Hover demo on the Instruction page: a tiny looping round played by the real rules engine and the real
# round animation.  (bullets per player, {player: (action, target)}, caption)
DEMO_SCENES = {
    "reload": ([0, 1], {0: ("reload", None), 1: ("defense", None)}, "Reload: +1 bullet, but any attack would kill you"),
    "shoot": ([1, 0], {0: ("shoot", 1), 1: ("reload", None)}, "Hit!  Shoot beats Reload"),
    "defense": ([0, 1], {0: ("defense", None), 1: ("shoot", 0)}, "Blocked!  Defense beats Shoot"),
    "bomb": (
        [2, 0, 0],
        {0: ("bomb", None), 1: ("reload", None), 2: ("reload", None)},
        "Bomb hits everyone else at once",
    ),
    "reflect": ([0, 1], {0: ("reflect", None), 1: ("shoot", 0)}, "Reflected: the attacker dies"),
    "mg": ([10, 1], {0: ("mg", 1), 1: ("defense", None)}, "MG goes through Defense"),
}
_DEMO_CACHE = {}


def _demo_round(a):
    """Compute the demo round of one action with the real rules, once.

    It returns (players before the round, outcome).
    """
    if a not in _DEMO_CACHE:
        bullets, acts, _ = DEMO_SCENES[a]
        players = [make_player(i, "You" if i == 0 else f"Bot {i}", i == 0) for i in range(len(bullets))]
        for p, b in zip(players, bullets):
            p["bullets"] = b
        out = resolve_round(players, {pid: {"action": k, "target": t} for pid, (k, t) in acts.items()})
        _DEMO_CACHE[a] = (players, out)
    return _DEMO_CACHE[a]


def draw_action_demo(ctx, a, panel, t):
    """Draw the looping demo of one action in a popup panel.

    `t` is the time in seconds since the mouse arrived on the card; the demo loops.
    """
    players, out = _demo_round(a)
    n = len(players)
    cy = panel.y + 118
    if n == 2:
        pos = {0: (panel.x + 110, cy), 1: (panel.right - 110, cy)}
    else:
        pos = {0: (panel.x + 110, cy - 8), 1: (panel.right - 110, cy - 56), 2: (panel.right - 110, cy + 36)}
    sched, death, end = build_schedule(pos, out["actions"], out)
    t = t % (end + 1.3)  # loop: the round, then a short pause
    rrect(ctx.screen, panel, (14, 17, 38), 16)
    rrect(ctx.screen, panel, ACT_COLOR[a], 16, 2)
    text(ctx, "med", ACT_NAME[a].title(), (panel.centerx, panel.y + 12), ACT_COLOR[a], "midtop")
    after = {p["id"]: p for p in out["players"]}
    for p in players:
        x, y = pos[p["id"]]
        alive = death.get(p["id"], 99) > t
        col = AVATAR_COLORS[p["id"] % 5] if alive else (70, 72, 84)
        r = 24 if n == 3 else 28
        pygame.draw.circle(ctx.screen, col, (int(x), int(y)), r)
        pygame.draw.circle(ctx.screen, (230, 232, 240) if alive else (110, 112, 124), (int(x), int(y)), r, 2)
        b = after[p["id"]]["bullets"] if t >= 0.9 else p["bullets"]
        text(ctx, "tiny", f"{p['name']}  ({b})", (x, y + r + 4), C_TEXT if alive else C_MUTED, "midtop")
        if t >= 0.15:  # action bubble beside the player
            k = out["actions"][p["id"]]["action"]
            bx = x + (r + 34) * (1 if p["id"] == 0 else -1)
            draw_icon(ctx.screen, k, int(bx), int(y), 13, ACT_COLOR[k])
    draw_sched(ctx, sched, t)
    if t >= end - 0.2:
        text(ctx, "body", DEMO_SCENES[a][2], (panel.centerx, panel.bottom - 36), C_GOLD, "midtop")


FOREST_FILE = os.path.join(ROOT, "docs", "classic", "forest_bg.png")
_FOREST = None


def forest_bg():
    """Return the title page background image, loading it on first use.

    It returns None when the image file is missing or cannot be read.
    """
    global _FOREST
    if _FOREST is None:
        try:
            img = pygame.image.load(FOREST_FILE).convert()
            _FOREST = img if img.get_size() == (W, H) else pygame.transform.smoothscale(img, (W, H))
        except (pygame.error, FileNotFoundError, OSError):
            _FOREST = False
    return _FOREST or None


def tutorial(ctx):
    """Show the two introduction pages."""
    page = 0
    btn_next = pygame.Rect(W // 2 + 20, H - 100, 260, 64)
    btn_back = pygame.Rect(W // 2 - 280, H - 100, 260, 64)
    btn_skip = pygame.Rect(W - 170, 20, 150, 44)  # title page only
    btn_sample = pygame.Rect(btn_next.x, btn_next.y - 54, btn_next.w, 46)  # Instruction page only, above Next
    demo_a, demo_t0 = None, 0.0  # hover demo on the Instruction page
    while True:
        ctx.clock.tick(60)
        for e in pump_events(ctx):
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                if page == 0 and btn_skip.collidepoint(e.pos):
                    return
                if TUTORIAL[page][0] == "Instruction" and btn_sample.collidepoint(e.pos):
                    sample_game(ctx)
                    return  # on to the game setup screen
                if TUTORIAL[page][0] == "Instruction" and ctx.secret_rect and ctx.secret_rect.collidepoint(e.pos):
                    ctx.secret_found = not ctx.secret_found  # click again to hide it
                if btn_next.collidepoint(e.pos):
                    if page == len(TUTORIAL) - 1:
                        return
                    page += 1
                if btn_back.collidepoint(e.pos) and page > 0:
                    page -= 1
            if e.type == pygame.KEYDOWN and key_of(e) in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_RIGHT):
                if page == len(TUTORIAL) - 1:
                    return
                page += 1
        title, lines = TUTORIAL[page]
        bg = forest_bg() if page == 0 else None
        if bg is not None:
            ctx.screen.blit(bg, (0, 0))  # forest behind the title page
        else:
            ctx.screen.fill(C_BG)
        text(ctx, "title" if page == 0 else "big", title, (W // 2, 18 if page else 80), C_GOLD, "midtop", shadow=True)
        if page:  # subtitle of the Instruction page
            text(ctx, "body", "Put your mouse on each action to see the animation", (W // 2, 76), C_MUTED, "midtop")
        ctx.secret_rect = None
        if lines:  # page 1: tagline + one sentence
            text(ctx, "big", "How's your luck? Wanna Gamble?", (W // 2, 220), C_RED, "midtop", shadow=True)
            y = 310
            for ln in lines:
                for wl in wrap(ctx, "body", ln, 980):
                    text(ctx, "body", wl, (W // 2, y), C_TEXT, "midtop", shadow=True)
                    y += 32
        else:  # page 2: the 6 actions, key in front of every name
            cards = {}
            for c, col in enumerate(INSTRUCTION_COLS):
                for i, (a, desc) in enumerate(col):
                    r = pygame.Rect(50 + c * 600, 125 + i * 118, 580, 104)
                    cards[a] = r
                    rrect(ctx.screen, r, C_PANEL, 14)
                    rrect(ctx.screen, r, (60, 66, 110), 14, 2)
                    draw_icon(ctx.screen, a, r.x + 46, r.centery, 24, ACT_COLOR[a])
                    key = pygame.Rect(r.x + 92, r.y + 16, 34, 34)
                    rrect(ctx.screen, key, (28, 33, 68), 8)
                    rrect(ctx.screen, key, ACT_COLOR[a], 8, 2)
                    text(ctx, "body", ACT_KEY[a], key.center, ACT_COLOR[a], "center")
                    text(ctx, "med", ACT_NAME[a].title(), (key.right + 12, key.centery), ACT_COLOR[a], "midleft")
                    for j, wl in enumerate(wrap(ctx, "body", desc, r.right - (r.x + 92) - 16)):
                        text(ctx, "body", wl, (r.x + 92, r.y + 58 + j * 26), C_TEXT)
            text(ctx, "body", "Note: bullet cancellation!      MG-MG: TIE!", (W // 2, 488), C_GOLD, "midtop")
            ctx.secret_rect = pygame.Rect(W // 2 - 300, 524, 600, 36)  # hidden note: a click shows / hides it
            text(ctx, "body", "Press here ->", (W // 2 - 150, 528), C_MUTED, "topright")  # points at the hidden note
            if ctx.secret_found:
                text(ctx, "body", "Machine gun vs. Shoot: TIE!", (W // 2, 528), C_GOLD, "midtop")
            mx, my = pygame.mouse.get_pos()  # hover demo: the card under the mouse
            hov = next((a for a, r in cards.items() if r.collidepoint(mx, my)), None)
            if hov != demo_a:
                demo_a, demo_t0 = hov, time.time()
            if demo_a:
                r = cards[demo_a]
                panel = pygame.Rect(0, 0, 520, 250)
                panel.top = min(max(r.y - 20, 100), btn_sample.y - 10 - 250)
                panel.left = 50 + 600 + 30 if r.x < W // 2 else 50 + 30  # over the other column
                draw_action_demo(ctx, demo_a, panel, time.time() - demo_t0)
        if page == 0:
            text(ctx, "tiny", f"{page + 1} / {len(TUTORIAL)}", (W // 2, H - 24), C_MUTED, "midtop")
        for r, label, c, show in (
            (btn_next, "Instruction" if page == 0 else "Next", C_GOLD, True),
            (btn_back, "BACK", C_BLUE, page > 0),
            (btn_skip, "SKIP", C_MUTED, page == 0),
            (btn_sample, "Sample game", C_GREEN, page > 0),
        ):
            if not show:
                continue
            rrect(ctx.screen, r, (28, 33, 68), 16)
            rrect(ctx.screen, r, c, 16, 3)
            text(ctx, "med", label, r.center, c, "center")
        pygame.display.flip()


def menu(ctx, cfg):
    """Show the game setup screen and return the chosen settings."""
    cfg["opponents"] = 4  # Game Setup always opens on 1 vs 4 Bots
    cards = [
        (1, "1 vs 1 Bot", "1H1B - a duel against the solved-game bot"),
        (2, "1 vs 2 Bots", "1H2B - three-way survival"),
        (4, "1 vs 4 Bots", "1H4B - five-player free-for-all"),
    ]
    card_rects = [pygame.Rect(70 + i * 380, 130, 360, 150) for i in range(3)]
    diffs = ["easy", "normal", "hard", "neural", "neural2"]
    diff_rects = [pygame.Rect(70 + i * 126, 360, 116, 54) for i in range(5)]
    timers = [3, 5, 10, FAST_TIMER]
    timer_rects = [pygame.Rect(720 + i * 130, 360, 110, 54) for i in range(4)]
    start_rect = pygame.Rect(W // 2 - 140, 600, 280, 76)
    help_rect = pygame.Rect(70, 610, 200, 56)
    diff_desc = {
        "easy": "More randomness.",
        "normal": "Plays near-optimal and slowly learns your habits.",
        "hard": "Near-optimal and exploits habits.",
        "neural": "Neural network v1 (trained 2026-11-13). It does not learn from new games.",
        "neural2": "Neural network v2 (trained 2026-12-19), also uses the machine gun. "
        "It does not learn from new games.",
    }
    get_nn()
    get_nn2()
    errs = {"neural": nn_status(), "neural2": nn2_status()}  # None = that NEURAL button can be used
    if errs.get(cfg["difficulty"]):
        cfg["difficulty"] = "normal"
    while True:
        ctx.clock.tick(60)
        for e in pump_events(ctx):
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                for r, (n, _, _) in zip(card_rects, cards):
                    if r.collidepoint(e.pos):
                        cfg["opponents"] = n
                for r, d in zip(diff_rects, diffs):
                    if r.collidepoint(e.pos) and not errs.get(d):
                        cfg["difficulty"] = d
                for r, tm in zip(timer_rects, timers):
                    if r.collidepoint(e.pos):
                        cfg["timer"] = tm
                if help_rect.collidepoint(e.pos):
                    tutorial(ctx)
                if start_rect.collidepoint(e.pos):
                    return cfg
            if e.type == pygame.KEYDOWN and e.key == pygame.K_RETURN:
                return cfg
        ctx.screen.fill(C_BG)
        text(ctx, "big", "GAME SETUP", (W // 2, 40), C_GOLD, "midtop", shadow=True)
        for r, (n, name, desc) in zip(card_rects, cards):
            sel = cfg["opponents"] == n
            rrect(ctx.screen, r, C_PANEL2 if sel else C_PANEL, 18)
            rrect(ctx.screen, r, C_GOLD if sel else (60, 66, 110), 18, 4 if sel else 2)
            for i in range(n + 1):
                cx = r.centerx + (i - n / 2) * 46
                pygame.draw.circle(ctx.screen, AVATAR_COLORS[i % 5] if i else (70, 175, 255), (int(cx), r.y + 44), 17)
            text(ctx, "med", name, (r.centerx, r.y + 78), C_TEXT, "midtop")
            if n == 1 and cfg["difficulty"] in ("neural", "neural2"):
                desc = "1H1B - a duel against the neural network"
            for j, ln in enumerate(wrap(ctx, "tiny", desc, r.w - 30)):
                text(ctx, "tiny", ln, (r.centerx, r.y + 112 + j * 18), C_MUTED, "midtop")
        text(ctx, "body", "Bot difficulty", (70, 322), C_MUTED)
        for r, d in zip(diff_rects, diffs):
            sel = cfg["difficulty"] == d
            rrect(ctx.screen, r, C_PANEL2 if sel else C_PANEL, 14)
            rrect(ctx.screen, r, C_GREEN if sel else (60, 66, 110), 14, 3 if sel else 2)
            if d in ("neural", "neural2"):  # name on two lines: NEURAL / v1 or v2
                col = C_MUTED if errs[d] else C_TEXT
                text(ctx, "small", "NEURAL", (r.centerx, r.centery - 11), col, "center")
                text(ctx, "small", "v1" if d == "neural" else "v2", (r.centerx, r.centery + 11), col, "center")
            else:
                text(ctx, "body", d.upper(), r.center, C_TEXT, "center")
        text(ctx, "small", diff_desc[cfg["difficulty"]], (70, 428), C_MUTED)
        err = errs["neural"] or errs["neural2"]
        if err:
            text(ctx, "small", err, (70, 450), C_RED)
        text(ctx, "body", "Round timer", (720, 322), C_MUTED)
        for r, tm in zip(timer_rects, timers):
            sel = cfg["timer"] == tm
            rrect(ctx.screen, r, C_PANEL2 if sel else C_PANEL, 14)
            rrect(ctx.screen, r, C_GREEN if sel else (60, 66, 110), 14, 3 if sel else 2)
            text(ctx, "body", "Fast" if tm == FAST_TIMER else f"{tm} s", r.center, C_TEXT, "center")
        text(ctx, "bodyb", "press SPACE to skip the animation of the round", (70, 508), C_TEXT, "midleft")
        text(ctx, "body", stats_line(mode_stats(ctx, cfg)), (W // 2, 552), C_GOLD, "midtop")
        rrect(ctx.screen, help_rect, C_PANEL, 14)
        rrect(ctx.screen, help_rect, C_BLUE, 14, 2)
        text(ctx, "body", "HOW TO PLAY", help_rect.center, C_BLUE, "center")
        rrect(ctx.screen, start_rect, (40, 60, 40), 18)
        rrect(ctx.screen, start_rect, C_GREEN, 18, 4)
        text(ctx, "big", "START", start_rect.center, C_GREEN, "center")
        pygame.display.flip()
