"""
UI - THE MATCH
==============
Everything between START and the result, for both looks: with ctx.view the campfire draws, without it the simple table.

    HUMAN TURN         keys and clicks, choosing an action and a target, the round timer, "End this match?"
    REVEAL ANIMATION   everybody's choice, the shots, and who is out
    MATCH LOOP         a whole match, REPLAY, and the screen after the match
"""

import math
import random
import time
from collections import defaultdict

import pygame

from ..bots.neural_v1 import NetBot
from ..bots.neural_v2 import NetBot2
from ..bots.old_bot import ThinkingBot
from ..campfire.buttons_and_notes import PEN
from ..campfire.view import LATE_BUTTONS, LATE_TIMES, READY_ANSWER
from ..rules import MG_COST, alive_players, make_player, resolve_round
from ..settings import FAST_TIMER
from .table import (
    ACT_COLOR,
    ACT_KEY,
    ACT_NAME,
    ACT_ORDER,
    AV_R,
    C_BLUE,
    C_GOLD,
    C_GREEN,
    C_MUTED,
    C_ORANGE,
    C_PANEL,
    C_PURPLE,
    C_RED,
    C_TEXT,
    H,
    MENU_BTN,
    MENU_CAMP,
    PROB_BTN,
    PROB_CAMP,
    QuitGame,
    ReplayStop,
    ReturnToMenu,
    TARGET_KEYS,
    W,
    avatar_color,
    button_rects,
    button_state,
    describe_events,
    draw_buttons,
    draw_header,
    draw_log,
    draw_table,
    ease_out,
    elim_text,
    glow,
    layout,
    lerp,
    lerp_col,
    rrect,
    text,
    wrap,
)


# ============================================================================
#  HUMAN TURN
# ============================================================================
# The player chooses while the timer runs.  No choice in time: Reload (Machine Gun with 10+ bullets).
def confirm_menu(ctx):
    """Ask whether the player really wants to leave the match.

    It returns True to leave the match.  Time spent in this dialog is not charged to the round timer.
    """
    t0 = time.time()
    snapshot = ctx.screen.copy()
    box = pygame.Rect(0, 0, 520, 220)
    box.center = (W // 2, H // 2)
    yes = pygame.Rect(box.x + 40, box.bottom - 80, 200, 52)
    no = pygame.Rect(box.right - 240, box.bottom - 80, 200, 52)
    if ctx.view:
        yes, no = pygame.Rect(446, 352, 176, 60), pygame.Rect(658, 352, 176, 60)
    answer = None
    while answer is None:
        ctx.clock.tick(60)
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                raise QuitGame()
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                if yes.collidepoint(e.pos):
                    answer = True
                elif no.collidepoint(e.pos):
                    answer = False
            if e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_RETURN, pygame.K_y):
                    answer = True
                elif e.key in (pygame.K_ESCAPE, pygame.K_n):
                    answer = False
        if ctx.view:
            ctx.view.confirm(yes, no)
            ctx.view.show(ctx.screen)
            continue
        ctx.screen.blit(snapshot, (0, 0))
        dim = pygame.Surface((W, H), pygame.SRCALPHA)
        dim.fill((0, 0, 0, 170))
        ctx.screen.blit(dim, (0, 0))
        rrect(ctx.screen, box, C_PANEL, 18)
        text(ctx, "med", "End this match?", (box.centerx, box.y + 28), C_GOLD, "midtop")
        text(
            ctx,
            "body",
            "The game is terminated and you return to the game selection screen.",
            (box.centerx, box.y + 80),
            C_MUTED,
            "midtop",
        )
        mx = pygame.mouse.get_pos()
        rrect(ctx.screen, yes, (150, 50, 60) if yes.collidepoint(mx) else (110, 40, 50), 12)
        rrect(ctx.screen, no, (60, 90, 70) if no.collidepoint(mx) else (40, 70, 55), 12)
        text(ctx, "body", "Yes, leave (Y)", yes.center, C_TEXT, "center")
        text(ctx, "body", "No, keep playing (N)", no.center, C_TEXT, "center")
        pygame.display.flip()
    ctx.paused += time.time() - t0
    return answer


def pump_events(ctx):
    """Read this frame's window events and handle the ones that apply on every screen.

    It handles closing the window, the MENU and SHOW P buttons and Esc during a replay, and returns
    the remaining events.
    """
    evs = pygame.event.get()
    shown, ctx.btn_shown = ctx.btn_shown, False
    pshown, ctx.pbtn_shown = ctx.pbtn_shown, False
    out = []
    for e in evs:
        if e.type == pygame.QUIT:
            raise QuitGame()
        if (
            e.type == pygame.MOUSEBUTTONDOWN
            and e.button == 1
            and ctx.in_match
            and pshown
            and (PROB_CAMP if ctx.view else PROB_BTN).collidepoint(e.pos)
        ):
            ctx.show_p = not ctx.show_p
            continue  # swallow the click (must not skip the reveal)
        if (
            e.type == pygame.MOUSEBUTTONDOWN
            and e.button == 1
            and ctx.in_match
            and shown
            and (MENU_CAMP if ctx.view else MENU_BTN).collidepoint(e.pos)
        ):
            if confirm_menu(ctx):
                raise ReturnToMenu()
            continue  # swallow the click that opened the dialog
        if ctx.replaying and e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
            raise ReplayStop()
        out.append(e)
    return out


_SCAN_TO_KEY = None
_PAD_TO_KEY = {getattr(pygame, f"K_KP{i}"): getattr(pygame, f"K_{i}") for i in range(1, 10)}


def key_of(e):
    """Return the key of a key press, even when an input method hides it.

    An active input method (for example Chinese) can swallow a key and report 'unknown key'.  Then the
    physical key position is used for letters, digits, Esc, Space, Enter and the right arrow.
    The digits of the number pad count as the digits above the letters.
    """
    if e.key:
        return _PAD_TO_KEY.get(e.key, e.key)
    global _SCAN_TO_KEY
    if _SCAN_TO_KEY is None:
        _SCAN_TO_KEY = {
            pygame.KSCAN_ESCAPE: pygame.K_ESCAPE,
            pygame.KSCAN_SPACE: pygame.K_SPACE,
            pygame.KSCAN_RETURN: pygame.K_RETURN,
            pygame.KSCAN_RIGHT: pygame.K_RIGHT,
        }  # Space / Enter too (an IME can swallow them)
        for ch in "abcdefghijklmnopqrstuvwxyz123456789":
            _SCAN_TO_KEY[getattr(pygame, "KSCAN_" + ch.upper())] = getattr(pygame, "K_" + ch)
        for i in range(1, 10):
            _SCAN_TO_KEY[getattr(pygame, f"KSCAN_KP{i}")] = getattr(pygame, f"K_{i}")
    return _SCAN_TO_KEY.get(getattr(e, "scancode", None), 0)


def human_turn(ctx, me, players, round_no):
    """Let the player choose an action, and a target if needed, for one round.

    The player first picks an action with a button or key, then a target for Shoot or Machine Gun.
    When the timer runs out, the choice is Reload, or a Machine Gun at a random opponent with 10 or
    more bullets.
    """
    cfg = ctx.cfg
    limit = cfg["timer"]
    pos = layout(players, me["id"], ctx.view)
    opps = [p for p in players if p["alive"] and p["id"] != me["id"]]
    btns = ctx.view.button_rects() if ctx.view else button_rects()
    pending = None
    t0 = time.time()
    ctx.paused = 0.0
    hover = None
    rng = random.Random()
    mode_label = ctx.cfg["label"]

    def finish(action, target=None):
        """Package an action and its target."""
        return {"action": action, "target": target}

    while True:
        ctx.clock.tick(60)
        now = time.time()
        el = now - t0 - ctx.paused
        left = limit - el
        for e in pump_events(ctx):
            if e.type == pygame.MOUSEMOTION:
                hover = next((a for a, r in btns.items() if r.collidepoint(e.pos)), None)
            elif e.type == pygame.MOUSEBUTTONDOWN:
                if e.button == 3:
                    pending = None
                elif e.button == 1:
                    if pending:
                        for p in opps:
                            px, py = pos[p["id"]]
                            if (
                                ctx.view.on_player(p["id"], e.pos)
                                if ctx.view
                                else (e.pos[0] - px) ** 2 + (e.pos[1] - py) ** 2 <= (AV_R + 16) ** 2
                            ):
                                return finish(pending, p["id"])
                        pending = None
                    else:
                        for a, r in btns.items():
                            if r.collidepoint(e.pos) and button_state(a, me, players)[0]:
                                if a in ("shoot", "mg"):
                                    pending = a
                                else:
                                    return finish(a)
            elif e.type == pygame.KEYDOWN:
                k = key_of(e)
                if k == pygame.K_ESCAPE:
                    pending = None
                elif pending and k == getattr(
                    pygame, "K_" + ACT_KEY[pending]
                ):  # the same key again: choose anew, the time runs on
                    pending = None
                elif pending:  # no other action by mistake while a target is asked for
                    for p, c in zip(opps, TARGET_KEYS):
                        if k == getattr(pygame, "K_" + c.lower()):
                            return finish(pending, p["id"])
                else:
                    for a in ACT_ORDER:
                        if k == getattr(pygame, "K_" + ACT_KEY[a]) and button_state(a, me, players)[0]:
                            if a in ("shoot", "mg"):
                                pending = a
                            else:
                                return finish(a)
        if left <= 0:
            if me["bullets"] >= MG_COST:
                return finish("mg", rng.choice(opps)["id"])
            return finish("reload")

        # ---- draw
        if ctx.view:
            ctx.view.choose(ctx, me, players, round_no, left, limit, hover, pending, opps)
            ctx.view.show(ctx.screen)
            continue
        draw_header(ctx, round_no, mode_label)
        frac = max(0.0, left / limit)
        barcol = lerp_col(C_RED, C_GREEN, min(1.0, frac * 1.6)) if frac < 0.625 else C_GREEN
        pygame.draw.rect(ctx.screen, (30, 34, 66), (0, 0, W, 10))
        pygame.draw.rect(ctx.screen, barcol, (0, 0, int(W * frac), 10))
        shake = 3 if left < 3 else 0
        text(
            ctx,
            "title",
            f"{max(0, math.ceil(left))}",
            (W // 2 + (random.randint(-shake, shake)), 50),
            C_RED if left < 3 else C_TEXT,
            "midtop",
            shadow=True,
        )
        rings = {p["id"]: ACT_COLOR[pending] if pending == "mg" else C_BLUE for p in opps} if pending else None
        badges = {p["id"]: c for p, c in zip(opps, TARGET_KEYS)} if pending else None
        draw_table(ctx, players, pos, rings=rings, tnow=now, number_badges=badges)
        draw_log(ctx)
        if pending:
            col = C_RED if pending == "mg" else C_BLUE
            text(
                ctx,
                "body",
                f"Pick a target for {ACT_NAME[pending]}: click a blinking player (or press {' '.join(TARGET_KEYS[:len(opps)])}).  {ACT_KEY[pending]} cancels.",
                (745, 515),
                col,
                "midright",
            )
        else:
            text(
                ctx,
                "body",
                "Choose your action  -  your choice is final once you click.",
                (745, 515),
                C_MUTED,
                "midright",
            )
        draw_buttons(ctx, me, players, hover=hover, selected=pending)
        pygame.display.flip()


# ============================================================================
#  REVEAL ANIMATION
# ============================================================================
# build_schedule() plans the bullets, shields and hits; play_reveal() shows them.
def build_schedule(pos, acts, outcome, quick=False):
    """Plan the animation of a round as a list of timed pieces.

    The pieces are bullets, shields, bursts and beams.  It returns (pieces, {id: time of death},
    end time).  Everybody shoots at the same moment.  quick = the campfire, where it has to fit into SHOW_TIME.
    """
    T0, TR = (0.6, 0.4) if quick else (1.05, 0.55)
    sched, death = [], {}

    def col_of(pid):
        """Return the colour of a player's chosen action."""
        return ACT_COLOR[acts[pid]["action"]]

    for pid, a in acts.items():
        if a["action"] == "bomb":
            sched.append({"k": "ring", "t0": T0 - 0.15, "dur": 0.8, "p": pos[pid], "col": ACT_COLOR["bomb"]})
    for kind, a, t in outcome["events"]:
        t0 = T0
        if kind == "hit":
            sched.append({"k": "bullet", "t0": t0, "dur": TR, "p0": pos[a], "p1": pos[t], "col": col_of(a)})
            sched.append({"k": "burst", "t0": t0 + TR, "dur": 0.6, "p": pos[t], "col": C_RED})
            death[t] = min(death.get(t, 99), t0 + TR)
        elif kind == "blocked":
            sched.append({"k": "bullet", "t0": t0, "dur": TR, "p0": pos[a], "p1": pos[t], "col": col_of(a)})
            sched.append({"k": "shield", "t0": t0 + TR, "dur": 0.55, "p": pos[t], "col": ACT_COLOR["defense"]})
        elif kind == "reflected":
            sched.append({"k": "bullet", "t0": t0, "dur": TR, "p0": pos[a], "p1": pos[t], "col": col_of(a)})
            sched.append({"k": "shield", "t0": t0 + TR, "dur": 0.55, "p": pos[t], "col": ACT_COLOR["reflect"]})
            sched.append(
                {
                    "k": "bullet",
                    "t0": t0 + TR + 0.12,
                    "dur": TR,
                    "p0": pos[t],
                    "p1": pos[a],
                    "col": ACT_COLOR["reflect"],
                }
            )
            sched.append({"k": "burst", "t0": t0 + 2 * TR + 0.12, "dur": 0.6, "p": pos[a], "col": C_PURPLE})
            death[a] = min(death.get(a, 99), t0 + 2 * TR + 0.12)
        elif kind == "cancel":
            mid = ((pos[a][0] + pos[t][0]) / 2, (pos[a][1] + pos[t][1]) / 2)
            sched.append({"k": "bullet", "t0": t0, "dur": TR, "p0": pos[a], "p1": mid, "col": col_of(a)})
            sched.append({"k": "bullet", "t0": t0, "dur": TR, "p0": pos[t], "p1": mid, "col": col_of(t)})
            sched.append({"k": "burst", "t0": t0 + TR, "dur": 0.7, "p": mid, "col": C_BLUE})
        elif kind == "mg":
            sched.append({"k": "beam", "t0": t0, "dur": 0.45, "p0": pos[a], "p1": pos[t], "col": ACT_COLOR["mg"]})
            sched.append({"k": "burst", "t0": t0 + 0.2, "dur": 0.7, "p": pos[t], "col": C_RED})
            death[t] = min(death.get(t, 99), t0 + 0.25)
        elif kind == "mg_clash":
            sched.append({"k": "beam", "t0": t0, "dur": 0.45, "p0": pos[a], "p1": pos[t], "col": ACT_COLOR["mg"]})
            sched.append({"k": "beam", "t0": t0, "dur": 0.45, "p0": pos[t], "p1": pos[a], "col": ACT_COLOR["mg"]})
            mid = ((pos[a][0] + pos[t][0]) / 2, (pos[a][1] + pos[t][1]) / 2)
            sched.append({"k": "burst", "t0": t0 + 0.2, "dur": 0.8, "p": mid, "col": C_ORANGE})
            death[a] = death[t] = t0 + 0.25
    end = max([s["t0"] + s["dur"] for s in sched] + [T0 + 0.4])
    return sched, death, end


def draw_sched(ctx, sched, t):
    """Draw the animation pieces that are visible at time t."""
    s = ctx.screen
    for it in sched:
        lt = t - it["t0"]
        if lt < 0 or lt > it["dur"]:
            continue
        f = lt / it["dur"]
        k = it["k"]
        if k == "bullet":
            x = lerp(it["p0"][0], it["p1"][0], f)
            y = lerp(it["p0"][1], it["p1"][1], f)
            for i in range(1, 6):  # trail
                tf = max(0.0, f - i * 0.04)
                tx, ty = lerp(it["p0"][0], it["p1"][0], tf), lerp(it["p0"][1], it["p1"][1], tf)
                pygame.draw.circle(s, it["col"], (int(tx), int(ty)), max(2, 9 - i))
            glow(s, (x, y), 24, it["col"], 160)
            pygame.draw.circle(s, (255, 255, 255), (int(x), int(y)), 7)
        elif k == "beam":
            a = 1 - abs(2 * f - 1) * 0.6
            w = int(18 * a) + 4
            pygame.draw.line(s, it["col"], it["p0"], it["p1"], w)
            pygame.draw.line(s, (255, 255, 255), it["p0"], it["p1"], max(2, w // 3))
            glow(s, it["p1"], 50, it["col"], 160)
        elif k == "burst":
            for i in range(14):
                ang = i / 14 * math.tau + 0.3
                d = 12 + 60 * ease_out(f)
                px, py = it["p"][0] + math.cos(ang) * d, it["p"][1] + math.sin(ang) * d
                pygame.draw.circle(s, it["col"], (int(px), int(py)), max(1, int(7 * (1 - f))))
            pygame.draw.circle(s, (255, 255, 255), (int(it["p"][0]), int(it["p"][1])), int(40 * (1 - f)) + 2, 3)
            glow(s, it["p"], 70, it["col"], int(150 * (1 - f)))
        elif k == "shield":
            rad = AV_R + 14 + 10 * f
            pygame.draw.circle(s, it["col"], (int(it["p"][0]), int(it["p"][1])), int(rad), 5)
            glow(s, it["p"], int(rad) + 20, it["col"], int(160 * (1 - f)))
        elif k == "ring":
            rad = 20 + 160 * ease_out(f)
            pygame.draw.circle(s, it["col"], (int(it["p"][0]), int(it["p"][1])), int(rad), max(2, int(8 * (1 - f))))


REPLAY_MSG_X = 1080  # REPLAY: centre of the result text and the "next round" line, right of "You"
REPLAY_Y, REPLAY_H = 542, 172  # REPLAY: the probability cards at the bottom of the screen


def draw_replay_mix(ctx, players, acts):
    """Draw one card per bot with this round's probabilities (REPLAY only).

    Every action shows its total; under Shoot and Machine Gun is the part that goes to each target (the
    parts add up to the total).  "-" = the bot could not or would not consider that action.  The move the
    bot made is highlighted.
    """
    s = ctx.screen
    names = {p["id"]: p["name"] for p in players}
    seats = [p for p in players if not p["human"]]
    gap = 10
    w = min(420, (W - 32 - gap * (len(seats) - 1)) // len(seats))
    x0 = (W - len(seats) * w - gap * (len(seats) - 1)) // 2
    for k, p in enumerate(seats):
        pid = p["id"]
        card = pygame.Rect(x0 + k * (w + gap), REPLAY_Y, w, REPLAY_H)
        rrect(s, card, C_PANEL, 14)
        x, y = card.x + 12, card.y + 8
        text(ctx, "small", p["name"], (x, y), avatar_color(p) if p["alive"] else C_MUTED)
        mix = ctx.replay_mix.get(pid)
        if not p["alive"] or not mix:
            text(ctx, "tiny", "eliminated" if not p["alive"] else "no probabilities saved", (x, y + 30), C_MUTED)
            continue
        did = acts.get(pid, {})
        total = defaultdict(float)
        for a, _, q in mix:
            total[a] += q

        def item(label, q, ax, ay, col, chosen, space="  "):
            """Draw 'label  12.3%' (q None = '-'), boxed when it is the bot's move; return its width."""
            tw = ctx.fonts["tiny"].size(label + space)[0]
            val = "-" if q is None else f"{q * 100:.1f}%"
            full = tw + ctx.fonts["tiny"].size(val)[0]
            if chosen:
                box = pygame.Rect(ax - 5, ay - 1, full + 10, 22)
                rrect(s, box, (52, 60, 112), 6)
                rrect(s, box, col, 6, 1)
            text(ctx, "tiny", label, (ax, ay), col if q is not None else (85, 88, 110))
            text(ctx, "tiny", val, (ax + tw, ay), C_TEXT if q is not None else (85, 88, 110))
            return full

        text(ctx, "tiny", "highlighted = its move", (card.right - 12, y + 3), C_MUTED, "topright")
        for i, a in enumerate(("reload", "defense", "bomb", "reflect")):
            item(
                ACT_NAME[a],
                total.get(a),
                x + (i % 2) * (w - 16) // 2,
                y + 25 + (i // 2) * 22,
                ACT_COLOR[a],
                did.get("action") == a,
            )
        for i, a in enumerate(("shoot", "mg")):
            ay = y + 69 + i * 44
            item(ACT_NAME[a], total.get(a), x, ay, ACT_COLOR[a], False)
            parts = [(names[t], t, q) for _, t, q in sorted((e for e in mix if e[0] == a), key=lambda e: e[1])]
            space, step = "  ", 12
            need = sum(ctx.fonts["tiny"].size(f"{nm}  {q * 100:.1f}%")[0] + 12 for nm, _, q in parts)
            if need > w - 24:  # four targets: "Bot 3" is written "B3" so that all fit
                parts = [(nm.replace("Bot ", "B"), t, q) for nm, t, q in parts]
                space, step = " ", 8
            ax = x + 6
            for nm, t, q in parts:
                ax += (
                    item(
                        nm,
                        q,
                        ax,
                        ay + 22,
                        avatar_color({"id": t}),
                        did.get("action") == a and did.get("target") == t,
                        space,
                    )
                    + step
                )


SHOW_TIME = 2.0  # campfire screens: seconds for the choices, the shots and what they did
CLAP_FASTER, SHOW_FASTER = (
    2,
    2,
)  # Fast mode: the claps, and a round in which nobody is out (then there are no reactions and no LOOK_TIME)
LOOK_TIME = 2.5  # ... and then to look at the result before the next round, whether somebody is out or not


def fast_mode(ctx):
    """True in a match with the timer of Fast mode; REPLAY always has the normal speed."""
    return ctx.cfg.get("timer") == FAST_TIMER and not ctx.replaying


def look_time(ctx, outcome):
    """Seconds between the result of a round and the next round (REPLAY waits for a key instead)."""
    if fast_mode(ctx) and not outcome["deaths"]:
        return 0.0
    return LOOK_TIME if ctx.view and not ctx.replaying else 0.9


def play_reveal(ctx, players_before, outcome):
    """Animate the result of one round.

    It shows everybody's action, the shots and their results, then the result banner.  Space or Enter
    jumps to the end.  On the campfire screens the choices then stay for look_time() seconds.  Fast mode: claps twice as fast; when nobody is out the
    whole round is twice as fast and the next one starts at once, otherwise it is shown as usual.
    """
    pos = layout(players_before, 0, ctx.view)
    acts = outcome["actions"]
    names = {p["id"]: p["name"] for p in players_before}
    sched, death, end = build_schedule(pos, acts, outcome, bool(ctx.view))
    after = {p["id"]: p for p in outcome["players"]}
    lines = describe_events(players_before, outcome)
    t_real0 = time.time()
    banner_t = SHOW_TIME if ctx.view else end + 0.15
    total = banner_t + look_time(ctx, outcome)
    fast = fast_mode(ctx)
    hasty = fast and not outcome["deaths"]  # only the choices, no reactions, no result to look at
    if ctx.view:
        calm = (
            ctx.cfg.get("timer") == FAST_TIMER and not outcome["deaths"]
        )  # nobody reacts, in the REPLAY of such a round neither
        ctx.view.plan(
            ctx.round_no, players_before, outcome, sched, death, banner_t + (0.0 if calm else LOOK_TIME), calm
        )
    lead = ctx.view.lead if ctx.view else 0.0  # the two claps come before the choices: t starts below 0
    claps, shots = CLAP_FASTER if fast else 1, SHOW_FASTER if hasty else 1

    def moment(sec):
        """The time in the animation after this many real seconds."""
        return sec * claps - lead if sec * claps < lead else (sec - lead / claps) * shots

    def seconds(t):
        """The other way round: when the animation reaches t."""
        return (t + lead) / claps if t < 0 else t / shots + lead / claps

    logged = False
    skip = False
    while True:
        ctx.clock.tick(60)
        t = moment(time.time() - t_real0)
        for e in pump_events(ctx):
            if e.type == pygame.KEYDOWN and key_of(e) in (pygame.K_SPACE, pygame.K_RETURN):
                skip = True
            if e.type == pygame.MOUSEBUTTONDOWN and t > banner_t:
                skip = True
        if skip and t < total:
            # campfire: the first press goes to the result of the round, the next one goes on (as the hint says)
            goal = banner_t if ctx.view and not ctx.replaying and t < banner_t else total
            t_real0 -= seconds(goal) - seconds(t)
            t = goal
            skip = False
        if t >= banner_t and not logged:
            ctx.log = ctx.log + [(f"-- Round {ctx.round_no} --", C_GOLD)] + lines
            logged = True
            if ctx.view:
                ctx.view.last = (
                    ctx.round_no,
                    tuple((pid, a["action"], a.get("target")) for pid, a in acts.items()),
                    tuple(tuple(ev) for ev in outcome["events"]),
                    tuple(outcome["deaths"]),
                )
        alive_vis = {
            pid: (death.get(pid, 99) > t and players_before[i]["alive"])
            for i, pid in enumerate(p["id"] for p in players_before)
        }
        bubbles = {}
        for pid, a in acts.items():
            sc = ease_out(t / 0.5)
            tn = names[a["target"]] if a.get("target") is not None else ""
            bubbles[pid] = (a["action"], tn, sc)
        bullets_vis = {
            pid: (after[pid]["bullets"] if t >= 0.9 else next(p for p in players_before if p["id"] == pid)["bullets"])
            for pid in after
        }
        shake = {pid: 6 for pid, dt in death.items() if 0 <= dt - t < 0.3}
        if ctx.view:
            ctx.view.again = lambda args=(
                ctx,
                players_before,
                acts,
                alive_vis,
                bullets_vis,
                shake,
                sched,
                t,
                outcome["deaths"],
                t - banner_t if t >= banner_t and not hasty else None,
            ): ctx.view.reveal(*args)
            ctx.view.again()
            ctx.view.show(ctx.screen)
            if t >= total:
                return
            continue
        draw_header(ctx, ctx.round_no, ctx.cfg["label"])
        draw_table(
            ctx, players_before, pos, alive_vis=alive_vis, bubbles=bubbles, tnow=t, shake=shake, bullets_vis=bullets_vis
        )
        draw_sched(ctx, sched, t)
        draw_log(ctx)
        if ctx.replay_mix is not None:
            draw_replay_mix(ctx, players_before, acts)
        if t >= banner_t:
            died = [names[p] for p in outcome["deaths"]]
            msg = elim_text(died) if died else "Nobody died"
            col = C_RED if died else C_GREEN
            a = int(255 * min(1.0, (t - banner_t) / 0.25))
            if ctx.replay_mix is None:
                text(ctx, "big", msg, (W // 2, 580), col, "center", shadow=True, alpha=a)
                if ctx.reveal_note:
                    text(ctx, "med", ctx.reveal_note, (W // 2, 628), C_BLUE, "center", shadow=True, alpha=a)
            else:  # REPLAY: beside "You", above the probabilities
                rows = wrap(ctx, "med", msg, 330)
                for i, ln in enumerate(rows):
                    text(
                        ctx,
                        "med",
                        ln,
                        (REPLAY_MSG_X, 436 - 34 * (len(rows) - 1 - i)),
                        col,
                        "center",
                        shadow=True,
                        alpha=a,
                    )
        if t >= total:
            return
        pygame.display.flip()


# ============================================================================
#  MATCH LOOP
# ============================================================================
# Every round: the bots choose, the player chooses, resolve_round() decides, play_reveal() shows it.
def run_match(ctx):
    """Play one whole match and return its result and history.

    It creates the bots with their saved memory (in Neural mode: network bots, no memory).  Every round
    the bots choose, the player chooses, the round is resolved and animated, and the bots observe the
    result.  It returns (players, rounds, action history).
    """
    cfg = ctx.cfg
    n = cfg["opponents"] + 1
    players = []
    for i in range(n):
        players.append(make_player(i, ctx.view.names[i] if ctx.view else "You" if i == 0 else f"Bot {i}", i == 0))
    if ctx.view:
        ctx.view.last = None
        ctx.view.luck = random.Random().random()  # another match, other reactions
    bots = {}
    for p in players[1:]:
        if cfg["difficulty"] == "neural":  # every seat played by the trained network
            bots[p["id"]] = NetBot(p["id"], random.Random())
            continue
        if cfg["difficulty"] == "neural2":  # every seat played by the v2 network
            bots[p["id"]] = NetBot2(p["id"], random.Random())
            continue
        bots[p["id"]] = ThinkingBot(
            p["id"],
            cfg["difficulty"],
            random.Random(),
            samples=None if n <= 3 else max(60, ThinkingBot.LEVELS[cfg["difficulty"]]["samples"] * 3 // 4),
            state=ctx.store.load(p["id"]),
        )  # this bot's permanent memory (my_games/old_bot/botN_memory.json)
    ctx.log = [
        ("Everyone starts with 0 bullets and one Reflect charge.", C_MUTED),
        ("Reload is risky: anyone who attacks you kills you.", C_MUTED),
    ]
    ctx.insight = {}
    ctx.bot_names = {pid: players[pid]["name"] for pid in bots}  # drives the SHOW P / HIDE P panel
    round_no = 1
    history = []  # every round's actions, for the game record / replay
    mixes = []  # every bot's probabilities each round, for REPLAY
    ctx.in_match = True
    while len(alive_players(players)) > 1:
        ctx.round_no = round_no
        public = [dict(p) for p in players]
        actions = {pid: b.choose(public, round_no) for pid, b in bots.items() if players[pid]["alive"]}
        ctx.next_insight = {pid: list(b.last_probs) for pid, b in bots.items() if pid in actions}
        mixes.append(
            {str(pid): [[a, t, round(p, 4)] for a, t, p in b.last_mix] for pid, b in bots.items() if pid in actions}
        )
        if players[0]["alive"]:
            actions[0] = human_turn(ctx, players[0], players, round_no)
        outcome = resolve_round(players, actions)
        history.append(outcome["actions"])
        play_reveal(ctx, players, outcome)
        ctx.insight = ctx.next_insight
        for b in bots.values():
            b.observe(public, outcome["actions"])
        players = outcome["players"]
        round_no += 1
    ctx.in_match = False
    ctx.bot_names = {}
    ctx.last_mixes = mixes
    return players, round_no - 1, history


def _wait_next(ctx):
    """Wait for one key press or click at the end of a replayed round."""
    if ctx.view:
        pass  # the scene is drawn again in every frame below
    elif ctx.replay_mix is None:
        text(ctx, "body", "Click or press Space for the next round", (W // 2, 640), C_GOLD, "midtop")
    else:  # the probabilities use the bottom of the screen
        text(ctx, "small", "Click or press Space for the next round", (REPLAY_MSG_X, 462), C_GOLD, "midtop")
    while True:
        ctx.clock.tick(60)
        if ctx.view:
            ctx.view.again()
            ctx.view.show(ctx.screen)
        else:
            pygame.display.flip()
        for e in pump_events(ctx):
            if e.type == pygame.MOUSEBUTTONDOWN or (
                e.type == pygame.KEYDOWN and key_of(e) in (pygame.K_SPACE, pygame.K_RETURN)
            ):
                return


def replay_game(ctx, rec):
    """Replay a recorded game round by round.

    A press during the animation goes straight to the next round; after the animation the round waits
    for one press.  Esc stops the replay.
    """
    n = rec["n"]
    players = [
        make_player(i, ctx.view.names[i] if ctx.view else "You" if i == 0 else f"Bot {i}", i == 0) for i in range(n)
    ]
    if ctx.view:
        ctx.view.last = None
    old_cfg, old_in = ctx.cfg, ctx.in_match
    ctx.cfg = dict(old_cfg)
    ctx.cfg["label"] = f"REPLAY of game #{rec['id']}  |  Space = next round  |  Esc = stop"
    ctx.in_match, ctx.replaying = False, True
    ctx.log = [(f"Replay of game #{rec['id']} ({rec['time']}).", C_GOLD)]
    ctx.insight, ctx.bot_names = {}, {}
    mixes = rec.get("mixes") or []
    try:
        for r, rd in enumerate(rec["rounds"], 1):
            ctx.round_no = r
            ctx.replay_mix = {int(k): v for k, v in mixes[r - 1].items()} if r <= len(mixes) else None
            outcome = resolve_round(players, {int(k): v for k, v in rd.items()})
            _, _, end = build_schedule(layout(players, 0, ctx.view), outcome["actions"], outcome)
            full = (
                SHOW_TIME + ctx.view.lead if ctx.view else end + 0.15
            ) + 0.9  # how long play_reveal runs if nobody presses anything
            t0 = time.time()
            play_reveal(ctx, players, outcome)
            if time.time() - t0 >= full - 0.05:  # watched to the end (no press yet): wait for one
                _wait_next(ctx)
            players = outcome["players"]
    except ReplayStop:
        pass
    finally:
        ctx.cfg, ctx.in_match, ctx.replaying = old_cfg, old_in, False
        ctx.replay_mix = None


def stats_line(stats):
    """Summarise the recorded games in one line for the setup screen."""
    if not stats["games"]:
        return "No games recorded yet - your first one is about to be saved."
    return (
        f"Games played: {stats['games']}   |   you won {stats['wins']}   "
        f"bots won {stats['losses']}   draws {stats['draws']}"
    )


def mode_stats(ctx, cfg):
    """Return the record summary of the chosen bot type: the network's games or the old bots' games."""
    d = cfg.get("difficulty")
    return ctx.stats_nn if d == "neural" else (ctx.stats_nn2 if d == "neural2" else ctx.stats_old)


SAMPLE_WIN_SECONDS = 3.0


def game_over(ctx, players, rounds, rec=None, sample=False, late=False):
    """Show the result screen and return the player's next choice.

    It returns 'replay', 'again', 'menu' or 'quit'.  After the sample game there are no buttons: the result
    is shown for SAMPLE_WIN_SECONDS (or until a press) and it returns 'menu'.  late = after LATE_GAMES
    matches: one of the friends wants to go home, and there are only Continue ('again'), Menu and Quit.  They
    come LATE_BUTTONS seconds after the question; clicks and keys before that do nothing.
    """
    live = alive_players(players)
    if len(live) == 1:
        w = live[0]
        msg = f"{w['name']} WON!" if w["name"] != "You" else "YOU WIN!"
        col = C_GREEN if (w["human"]) else C_RED
        if not w["human"]:
            msg = f"{w['name']} wins - you lose"
    else:
        msg, col = "DRAW - nobody survives", C_GOLD
    live_n = len(players)
    pos = {p["id"]: (W // 2 + (i - (live_n - 1) / 2) * 200, 150) for i, p in enumerate(players)}
    btn_replay = pygame.Rect(W // 2 - 410, 560, 190, 70)
    btn_again = pygame.Rect(W // 2 - 200, 560, 190, 70)
    btn_menu = pygame.Rect(W // 2 + 10, 560, 190, 70)
    btn_quit = pygame.Rect(W // 2 + 220, 560, 190, 70)
    if ctx.view:
        btn_replay, btn_again, btn_menu, btn_quit = (pygame.Rect(x, 620, 200, 72) for x in (60, 284, 796, 1020))
    t0 = time.time()
    answered = None  # when the player said yes to "Shall we restart?"
    while True:
        ctx.clock.tick(60)
        t = time.time() - t0
        if answered is not None and t - answered >= (LATE_TIMES[1] if late else READY_ANSWER):
            return "again"
        if sample and t >= SAMPLE_WIN_SECONDS:
            return "menu"
        ready = not late or t >= ctx.view.asks_at(players) + LATE_BUTTONS  # the player shall read the question first
        for e in pump_events(ctx):
            if not ready:
                continue
            if sample:
                if t > 0.6 and e.type in (pygame.MOUSEBUTTONDOWN, pygame.KEYDOWN):
                    return "menu"
                continue
            if (
                ctx.view
                and answered is None
                and not late
                and e.type == pygame.MOUSEBUTTONDOWN
                and e.button == 1
                and ctx.view.sample_rect().collidepoint(e.pos)
            ):
                from .menu import sample_game  # here, because the sample game itself ends with this screen

                sample_game(ctx)
                continue
            again = (
                e.type == pygame.MOUSEBUTTONDOWN
                and e.button == 1
                and btn_again.collidepoint(e.pos)
                or e.type == pygame.KEYDOWN
                and key_of(e) == pygame.K_RETURN
            )
            if ctx.view and (again or answered is not None):
                if answered is None:  # say yes first, then start
                    answered = t
                    ctx.view.answer(t, late)
                continue
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                if rec and not late and btn_replay.collidepoint(e.pos):
                    return "replay"
                if btn_again.collidepoint(e.pos):
                    return "again"
                if btn_menu.collidepoint(e.pos):
                    return "menu"
                if btn_quit.collidepoint(e.pos):
                    return "quit"
            if e.type == pygame.KEYDOWN and e.key == pygame.K_RETURN:
                return "again"
            if e.type == pygame.KEYDOWN and key_of(e) == pygame.K_r and rec and not late:
                return "replay"
        if ctx.view:
            ctx.view.over(
                ctx,
                players,
                rounds,
                rec,
                (
                    []
                    if sample or not ready
                    else (
                        [
                            ("Continue", "Enter", PEN["green"], btn_again),
                            ("Menu", None, PEN["blue"], btn_menu),
                            ("Quit", None, PEN["red"], btn_quit),
                        ]
                        if late
                        else [
                            b
                            for b in (
                                ("Replay", "R", PEN["purple"], btn_replay),
                                ("Again", "Enter", PEN["green"], btn_again),
                                ("Menu", None, PEN["blue"], btn_menu),
                                ("Quit", None, PEN["red"], btn_quit),
                            )
                            if rec or b[0] != "Replay"
                        ]
                    )
                ),
                t,
                late,
            )
            ctx.view.show(ctx.screen)
            continue
        draw_header(ctx, 0, ctx.cfg["label"])
        text(ctx, "med", "MATCH OVER", (24, 22), C_GOLD)
        draw_table(ctx, players, pos, tnow=t)
        sc = ease_out(t / 0.6)
        glow(ctx.screen, (W // 2, 380), int(240 * sc) + 10, col, 70)
        text(ctx, "title", msg, (W // 2, 380), col, "center", shadow=True, alpha=int(255 * sc))
        text(ctx, "body", f"Match lasted {rounds} round{'s' if rounds != 1 else ''}.", (W // 2, 450), C_MUTED, "center")
        if not sample:
            text(
                ctx,
                "small",
                (
                    f"Saved as game #{rec['id']} - the bots have learned from it."
                    if rec
                    else "This game could not be saved."
                ),
                (W // 2, 482),
                C_MUTED,
                "center",
            )
            text(ctx, "small", stats_line(ctx.stats), (W // 2, 510), C_GOLD, "center")
        for r, label, c, show in (
            (btn_replay, "REPLAY (R)", C_PURPLE, bool(rec)),
            (btn_again, "AGAIN", C_GREEN, True),
            (btn_menu, "MENU", C_BLUE, True),
            (btn_quit, "QUIT", C_RED, True),
        ):
            if not show or sample:
                continue
            rrect(ctx.screen, r, (28, 33, 68), 16)
            rrect(ctx.screen, r, c, 16, 3)
            text(ctx, "med", label, r.center, c, "center")
        pygame.display.flip()
