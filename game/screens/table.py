"""
UI - THE TABLE
==============
What all screens share, and the simple table of the classic look (--classic).

    UI BASICS                  window size, colours, names and keys of the actions, the shared state (class Ctx)
    DRAWING HELPERS            letters, frames, glow, action icons
    TABLE (players on screen)  where everybody sits, the header, the log, the probabilities (SHOW P)
    BUTTONS                    the six action buttons: when they can be used, and what they look like
"""

import math
import os

import pygame

from ..bots.old_bot import BotStore
from ..rules import MG_COST, bomb_cost

# ============================================================================
#  UI BASICS
# ============================================================================
W, H = 1280, 720
C_BG = (11, 13, 30)
C_PANEL = (22, 26, 54)
C_PANEL2 = (32, 38, 78)
C_TEXT = (240, 240, 250)
C_MUTED = (150, 158, 190)
C_GOLD = (255, 205, 70)
C_GREEN = (70, 225, 140)
C_RED = (245, 75, 90)
C_BLUE = (95, 175, 255)
C_PURPLE = (190, 125, 255)
C_ORANGE = (255, 150, 60)
ACT_COLOR = {
    "reload": (120, 205, 255),
    "shoot": (255, 205, 70),
    "defense": (90, 225, 150),
    "bomb": (255, 150, 60),
    "reflect": (190, 125, 255),
    "mg": (255, 85, 95),
}
ACT_NAME = {
    "reload": "RELOAD",
    "shoot": "SHOOT",
    "defense": "DEFENSE",
    "bomb": "BOMB",
    "reflect": "REFLECT",
    "mg": "MACHINE GUN",
}
ACT_ORDER = ["reload", "shoot", "defense", "bomb", "reflect", "mg"]
ACT_KEY = {a: str(i + 1) for i, a in enumerate(ACT_ORDER)}  # keys 1 to 6, in the order of the buttons
AVATAR_COLORS = [(70, 175, 255), (255, 145, 70), (185, 115, 255), (70, 205, 195), (255, 105, 165)]


class QuitGame(Exception):
    """Signal that the window was closed."""

    pass


class ReturnToMenu(Exception):
    """Signal that the player left the running match."""


class ReplayStop(Exception):
    """Signal that the player stopped a replay."""


MENU_BTN = pygame.Rect(W - 134, 56, 110, 32)
MENU_CAMP = pygame.Rect(1156, 56, 112, 36)  # MENU and SHOW P on the campfire screens
PROB_CAMP = pygame.Rect(1032, 56, 112, 36)
PROB_BTN = pygame.Rect(16 + 380 - 112, 436, 100, 30)
DIFF_LABEL = {"easy": "Easy", "normal": "Normal", "hard": "Hard", "neural": "Neural v1", "neural2": "Neural v2"}


class Ctx:
    """Hold everything that the screens share."""

    def __init__(self, screen, fonts, clock):
        """Create the shared state for a new window."""
        self.screen, self.fonts, self.clock = screen, fonts, clock
        self.cfg = {}
        self.log = []
        self.insight = {}  # {bot id: [(action, probability), ...]} of the last round
        self.bot_names = {}  # {bot id: name} of the bots in the running match (empty in hot-seat / replay)
        self.show_p = False  # SHOW P / HIDE P button state
        self.pbtn_shown = False  # the SHOW P button was drawn this frame
        self.players = []
        self.t_game = 0.0
        self.in_match = False  # True while a match is running (shows the MENU button)
        self.btn_shown = False  # the MENU button was drawn this frame
        self.paused = 0.0  # seconds spent in the confirm dialog (not charged to the round timer)
        self.store = None  # BotStore: permanent bot memory + game records
        self.nn_store = None  # NeuralStore: the games against Neural v1
        self.nn2_store = None  # NeuralStore: the games against Neural v2
        self.stats = BotStore.summary([])  # games played so far in the chosen mode (setup / game-over screens)
        self.stats_old = self.stats  # ... against the Easy / Normal / Hard bots
        self.stats_nn = self.stats  # ... against the neural network v1
        self.stats_nn2 = self.stats  # ... against the neural network v2
        self.last_mixes = None  # every bot's probabilities of every round of the last match (saved in the record)
        self.reveal_note = None  # extra line under the round result (sample game)
        self.replay_mix = None  # {bot id: [[action, target, p], ...]} of the round REPLAY is showing
        self.replaying = False  # True while a recorded game is replayed (Esc stops it)
        self.secret_rect = None  # clickable spot of the hidden line on the golden-rules page
        self.secret_found = False  # the hidden line is shown (each click on it shows / hides it again)
        self.view = None  # CampView: the campfire; None = the simple screens (--classic)


# ============================================================================
#  DRAWING HELPERS
# ============================================================================
def lerp(a, b, t):
    """Return the point a fraction t of the way from a to b."""
    return a + (b - a) * t


def lerp_col(c1, c2, t):
    """Mix two colours by the fraction t."""
    return tuple(int(lerp(c1[i], c2[i], t)) for i in range(3))


def ease_out(t):
    """Shape an animation so it starts fast and stops softly."""
    t = max(0.0, min(1.0, t))
    return 1 - (1 - t) ** 3


def _find_font(bold):
    """Find a font file on this computer."""
    wdir = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    names = (
        ["segoeuib.ttf", "arialbd.ttf", "calibrib.ttf", "simhei.ttf"]
        if bold
        else ["segoeui.ttf", "arial.ttf", "calibri.ttf", "simhei.ttf"]
    )
    for n in names + ["DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]:
        for d in (wdir, "/usr/share/fonts/truetype/dejavu", "/Library/Fonts", "/System/Library/Fonts/Supplemental"):
            p = os.path.join(d, n)
            if os.path.exists(p):
                return p
    return None


def load_fonts():
    """Load the fonts the game uses in every size."""
    reg, bold = _find_font(False), _find_font(True)

    def f(sz, b=False):
        """Load one font size, falling back to pygame's default font."""
        path = (bold if b else reg) or reg or bold
        try:
            return pygame.font.Font(path, sz) if path else pygame.font.Font(None, int(sz * 1.2))
        except Exception:
            return pygame.font.Font(None, int(sz * 1.2))

    return {
        "title": f(62, True),
        "big": f(40, True),
        "med": f(27, True),
        "body": f(22),
        "bodyb": f(22, True),
        "small": f(18),
        "tiny": f(15),
        "num": f(30, True),
    }


def text(ctx, font, s, pos, color=C_TEXT, anchor="topleft", shadow=False, alpha=255):
    """Draw a text at a position given by one point of its box."""
    surf = ctx.fonts[font].render(str(s), True, color)
    if alpha < 255:
        surf.set_alpha(alpha)
    r = surf.get_rect()
    setattr(r, anchor, pos)
    if shadow:
        sh = ctx.fonts[font].render(str(s), True, (0, 0, 0))
        sh.set_alpha(min(alpha, 140))
        ctx.screen.blit(sh, (r.x + 2, r.y + 2))
    ctx.screen.blit(surf, r)
    return r


def wrap(ctx, font, s, width):
    """Split a text into lines that fit a given width."""
    words, lines, cur = s.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if ctx.fonts[font].size(t)[0] <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def rrect(surf, rect, color, radius=14, width=0):
    """Draw a rounded rectangle, filled or as an outline."""
    pygame.draw.rect(surf, color, rect, width=width, border_radius=radius)


def glow(surf, pos, radius, color, alpha=90):
    """Draw a soft round glow."""
    s = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
    for i in range(6, 0, -1):
        pygame.draw.circle(s, (*color, int(alpha * i / 6 / 2)), (radius, radius), int(radius * i / 6))
    surf.blit(s, (pos[0] - radius, pos[1] - radius))


def draw_icon(surf, kind, cx, cy, r, color):
    """Draw the icon of an action."""
    lw = max(2, int(r * 0.16))
    if kind == "reload":
        rect = pygame.Rect(cx - r * 0.75, cy - r * 0.75, r * 1.5, r * 1.5)
        pygame.draw.arc(surf, color, rect, 0.7, 5.5, lw + 1)
        a = 0.7
        px, py = cx + 0.75 * r * math.cos(a), cy - 0.75 * r * math.sin(a)
        pygame.draw.polygon(
            surf, color, [(px + r * 0.45, py - r * 0.05), (px - r * 0.1, py - r * 0.4), (px + r * 0.05, py + r * 0.35)]
        )
        pygame.draw.rect(surf, color, (cx - r * 0.12, cy - r * 0.3, r * 0.24, r * 0.6), border_radius=2)
    elif kind in ("shoot", "mg"):
        n = 3 if kind == "mg" else 1
        for i in range(n):
            oy = cy + (i - (n - 1) / 2) * r * 0.62
            body = pygame.Rect(cx - r * 0.8, oy - r * 0.2, r * 1.0, r * 0.4)
            pygame.draw.rect(surf, color, body, border_radius=3)
            pygame.draw.polygon(
                surf, color, [(cx + r * 0.2, oy - r * 0.2), (cx + r * 0.85, oy), (cx + r * 0.2, oy + r * 0.2)]
            )
            pygame.draw.line(surf, (20, 20, 40), (cx - r * 0.45, oy - r * 0.2), (cx - r * 0.45, oy + r * 0.2), 2)
    elif kind == "defense":
        pts = [
            (cx - r * 0.75, cy - r * 0.75),
            (cx + r * 0.75, cy - r * 0.75),
            (cx + r * 0.75, cy + r * 0.1),
            (cx, cy + r * 0.9),
            (cx - r * 0.75, cy + r * 0.1),
        ]
        pygame.draw.polygon(surf, color, pts)
        pygame.draw.polygon(surf, (20, 20, 40), pts, 2)
        pygame.draw.line(surf, (20, 20, 40), (cx, cy - r * 0.6), (cx, cy + r * 0.6), 2)
    elif kind == "bomb":
        pygame.draw.circle(surf, color, (int(cx - r * 0.05), int(cy + r * 0.2)), int(r * 0.62))
        pygame.draw.line(surf, color, (cx + r * 0.3, cy - r * 0.3), (cx + r * 0.6, cy - r * 0.7), lw)
        for ang in (0, 1.2, 2.4, 3.6, 4.8):
            pygame.draw.line(
                surf,
                C_GOLD,
                (cx + r * 0.62, cy - r * 0.74),
                (cx + r * 0.62 + r * 0.28 * math.cos(ang), cy - r * 0.74 + r * 0.28 * math.sin(ang)),
                2,
            )
    elif kind == "reflect":
        pygame.draw.line(surf, color, (cx + r * 0.35, cy - r * 0.85), (cx + r * 0.35, cy + r * 0.85), lw + 2)
        pygame.draw.line(surf, color, (cx - r * 0.85, cy - r * 0.7), (cx + r * 0.3, cy), lw)
        pygame.draw.line(surf, color, (cx + r * 0.3, cy), (cx - r * 0.7, cy + r * 0.65), lw)
        pygame.draw.polygon(
            surf, color, [(cx - r * 0.9, cy + r * 0.75), (cx - r * 0.35, cy + r * 0.7), (cx - r * 0.7, cy + r * 0.25)]
        )


# ============================================================================
#  TABLE (players on screen)
# ============================================================================
ARENA_X0, ARENA_X1 = 430, 1230
AV_R = 44


def layout(players, viewer_id, view=None):
    """Compute where every player is drawn on the screen.

    The opponents stand in a row at the top and the viewer lower in the middle.  With view (CampView)
    everybody has a seat at the campfire.
    """
    if view:
        return view.layout(players)
    pos = {}
    others = [p for p in players if p["id"] != viewer_id]
    k = len(others)
    for i, p in enumerate(others):
        pos[p["id"]] = (
            ((ARENA_X0 + ARENA_X1) / 2, 190) if k == 1 else (ARENA_X0 + (ARENA_X1 - ARENA_X0) * (i + 0.5) / k, 190)
        )
    pos[viewer_id] = (
        (ARENA_X0 + ARENA_X1) / 2,
        430,
    )  # a bit lower so its action icon does not cover the bots' bullet row
    return pos


def avatar_color(p):
    """Return the fixed colour of a player's seat."""
    return AVATAR_COLORS[p["id"] % len(AVATAR_COLORS)]


def draw_table(
    ctx,
    players,
    pos,
    *,
    alive_vis=None,
    bubbles=None,
    rings=None,
    tnow=0.0,
    shake=None,
    bullets_vis=None,
    number_badges=None,
    dim=False,
):
    """Draw all players with their bullets, Reflect status and action bubbles.

    alive_vis maps ids to whether the player is still shown alive, bubbles maps ids to
    (action, target name, scale), and rings maps ids to a highlight colour.
    """
    s = ctx.screen
    for p in players:
        pid = p["id"]
        x, y = pos[pid]
        if shake and pid in shake:
            amp = shake[pid]
            x += math.sin(tnow * 70) * amp
            y += math.cos(tnow * 55) * amp * 0.5
        alive = p["alive"] if not alive_vis else alive_vis.get(pid, p["alive"])
        col = avatar_color(p) if alive else (70, 72, 90)
        if alive:
            glow(s, (x, y), AV_R + 26, col, 70)
        pygame.draw.circle(s, col, (int(x), int(y)), AV_R)
        pygame.draw.circle(s, (255, 255, 255) if alive else (110, 112, 130), (int(x), int(y)), AV_R, 3)
        # agent silhouette
        dark = (18, 20, 42) if alive else (40, 42, 58)
        pygame.draw.circle(s, dark, (int(x), int(y - 9)), 13)
        pygame.draw.ellipse(s, dark, (x - 23, y + 5, 46, 34))
        if not alive:
            pygame.draw.line(s, C_RED, (x - 26, y - 26), (x + 26, y + 26), 7)
            pygame.draw.line(s, C_RED, (x + 26, y - 26), (x - 26, y + 26), 7)
        text(ctx, "small", p["name"], (x, y + AV_R + 6), C_TEXT if alive else C_MUTED, "midtop", shadow=True)
        b = p["bullets"] if bullets_vis is None else bullets_vis.get(pid, p["bullets"])
        by = y + AV_R + 34
        bc = C_RED if b >= MG_COST else (C_GOLD if b >= 7 else C_TEXT)
        if alive:
            draw_icon(s, "shoot", int(x - 28), int(by + 9), 13, bc)
            text(ctx, "med", f"{b}", (x - 10, by - 6), bc)
            draw_icon(
                s, "defense", int(x + 32), int(by + 9), 10, C_PURPLE if p["has_reflect"] else (75, 78, 100)
            )  # Reflect still available?
            if b >= MG_COST:
                text(ctx, "tiny", "MG READY", (x + 50, by + 9), C_RED, "midleft")
        if rings and pid in rings and alive:
            rc = rings[pid]
            rad = AV_R + 10 + 4 * math.sin(tnow * 9)
            pygame.draw.circle(s, rc, (int(x), int(y)), int(rad), 4)
            glow(s, (x, y), int(rad) + 14, rc, 110)
        if number_badges and pid in number_badges:
            pygame.draw.circle(s, (0, 0, 0), (int(x + 34), int(y - 34)), 14)
            text(ctx, "small", number_badges[pid], (x + 34, y - 34), C_TEXT, "center")
        if bubbles and pid in bubbles and alive:
            act, sub, sc = bubbles[pid]
            if sc > 0:
                size = int(34 * sc)
                cx, cy = int(x), int(y - AV_R - 36)
                rect = pygame.Rect(0, 0, size * 2, size * 2)
                rect.center = (cx, cy)
                c = ACT_COLOR[act]
                rrect(s, rect, (24, 28, 60), 14)
                rrect(s, rect, c, 14, 3)
                draw_icon(s, act, cx, cy - 3, int(size * 0.62), c)
                if sc >= 0.95 and sub:
                    text(ctx, "tiny", f"> {sub}", (cx, cy - size - 2), c, "midbottom", shadow=True)


def draw_header(ctx, round_no, right_text=""):
    """Draw the background, the round number, the mode label and the MENU button."""
    s = ctx.screen
    s.fill(C_BG)
    for i in range(0, H, 4):  # subtle scanlines
        pygame.draw.line(s, (13, 15, 34), (0, i), (W, i))
    text(ctx, "med", f"ROUND {round_no}" if round_no else "", (24, 22), C_GOLD)
    if right_text:
        text(ctx, "small", right_text, (W - 24, 28), C_MUTED, "topright")
    if ctx.in_match:
        hot = MENU_BTN.collidepoint(pygame.mouse.get_pos())
        rrect(s, MENU_BTN, (70, 40, 60) if hot else C_PANEL, 10)
        text(ctx, "small", "< MENU", MENU_BTN.center, C_TEXT if hot else C_MUTED, "center")
        ctx.btn_shown = True


PROB_STRIP = pygame.Rect(16, 432, 380, 38)  # bottom of the left column: label + SHOW P / HIDE P
PROB_ROW_H = 76


def draw_log(ctx):
    """Draw the side log and, when SHOW P is on, the bots' probabilities.

    The log is on top; the bots' probabilities appear in their own panels below it.
    """
    s = ctx.screen
    bottom = 470
    pp = None
    if ctx.bot_names:
        bottom = PROB_STRIP.y - 6
        if ctx.show_p:
            nb = len(ctx.bot_names)
            ph = 38 + ((nb + 1) // 2 if nb > 1 else 1) * PROB_ROW_H
            pp = pygame.Rect(16, PROB_STRIP.y - 6 - ph, 380, ph)
            bottom = pp.y - 6
    panel = pygame.Rect(16, 70, 380, bottom - 70)
    rrect(s, panel, C_PANEL, 16)
    text(ctx, "small", "WHAT JUST HAPPENED", (panel.x + 16, panel.y + 12), C_MUTED)
    lines = []
    for line, col in ctx.log[-40:]:
        for ln in wrap(ctx, "tiny", line, panel.w - 32)[:2]:
            lines.append((ln, col))
    max_lines = max(1, (panel.bottom - 12 - (panel.y + 42)) // 19)
    y = panel.y + 42
    for ln, col in lines[-max_lines:]:
        text(ctx, "tiny", ln, (panel.x + 16, y), col)
        y += 19
    if not ctx.bot_names:
        return
    if pp:
        rrect(s, pp, C_PANEL, 16)
        text(ctx, "small", "BOT PROBABILITIES (last round)", (pp.x + 16, pp.y + 8), C_MUTED)
        cols = 1 if len(ctx.bot_names) == 1 else 2
        cw = (pp.w - 24) // cols
        for k, (pid, name) in enumerate(ctx.bot_names.items()):
            cx, cy = pp.x + 16 + (k % cols) * cw, pp.y + 32 + (k // cols) * PROB_ROW_H
            text(ctx, "tiny", name, (cx, cy), avatar_color({"id": pid}))
            mix = ctx.insight.get(pid)
            if mix is None:
                text(ctx, "tiny", "eliminated" if ctx.insight else "(after round 1)", (cx + 8, cy + 18), C_MUTED)
                continue
            for j, (a, p) in enumerate(mix[:3]):
                text(
                    ctx,
                    "tiny",
                    f"{ACT_NAME.get(a, a)}  {p * 100:3.0f}%",
                    (cx + 8, cy + 18 + j * 17),
                    ACT_COLOR.get(a, C_TEXT),
                )
    rrect(s, PROB_STRIP, C_PANEL, 16)
    text(ctx, "tiny", "Bot probabilities", (PROB_STRIP.x + 16, PROB_STRIP.centery), C_MUTED, "midleft")
    hot = PROB_BTN.collidepoint(pygame.mouse.get_pos())
    rrect(s, PROB_BTN, C_PANEL2 if hot else (28, 33, 68), 10)
    rrect(s, PROB_BTN, C_PURPLE, 10, 2)
    text(ctx, "small", "HIDE P" if ctx.show_p else "SHOW P", PROB_BTN.center, C_PURPLE, "center")
    ctx.pbtn_shown = True


def elim_text(names):
    """Build the banner text that says who was eliminated.

    Examples: 'You are eliminated', 'Bot 1 eliminated', 'You and Bot 1 are eliminated'.
    """
    if len(names) == 1:
        return f"{names[0]} are eliminated" if names[0] == "You" else f"{names[0]} eliminated"
    return ", ".join(names[:-1]) + f" and {names[-1]} " + ("are eliminated" if "You" in names else "eliminated")


def describe_events(players, outcome):
    """Describe a round in plain words for the side log."""
    names = {p["id"]: p["name"] for p in players}
    lines = []
    acts = outcome["actions"]
    for pid, a in acts.items():
        extra = f" -> {names[a['target']]}" if a.get("target") is not None else ""
        lines.append((f"{names[pid]}: {ACT_NAME[a['action']]}{extra}", C_TEXT))
    for e in outcome["events"]:
        k, a, t = e
        if k == "hit":
            lines.append((f"{names[a]} hit {names[t]}", C_RED))
        elif k == "blocked":
            lines.append((f"{names[t]} blocked {names[a]}", C_GREEN))
        elif k == "reflected":
            lines.append((f"{names[t]} reflected {names[a]}'s bullet - {names[a]} dies", C_PURPLE))
        elif k == "cancel":
            lines.append((f"{names[a]} and {names[t]}: bullets cancelled", C_BLUE))
        elif k == "mg":
            lines.append((f"{names[a]}'s Machine Gun killed {names[t]}", C_RED))
        elif k == "mg_clash":
            lines.append((f"{names[a]} and {names[t]}: MG clash, both die", C_RED))
    for pid in outcome["deaths"]:
        lines.append((elim_text([names[pid]]), C_RED))
    if not outcome["deaths"]:
        lines.append(("Nobody died.", C_GREEN))
    return lines


# ============================================================================
#  BUTTONS
# ============================================================================
TARGET_KEYS = "QWER"  # after Shoot or Machine Gun: the opponents from left to right (digits stay free: the same digit again takes the action back)


def button_rects():
    """Return the positions of the six action buttons."""
    w, h, gap = 178, 150, 14
    x0 = (W - (6 * w + 5 * gap)) // 2
    return {a: pygame.Rect(x0 + i * (w + gap), 538, w, h) for i, a in enumerate(ACT_ORDER)}


def button_state(a, me, players):
    """Tell whether an action button can be used and what it costs.

    It returns (enabled, cost label, reason why it is disabled).
    """
    b = me["bullets"]
    bc = bomb_cost(players)
    if a == "reload":
        return True, "+1 bullet", ""
    if a == "defense":
        return True, "free", ""
    if a == "shoot":
        return b >= 1, "1 bullet", "need 1" if b < 1 else ""
    if a == "bomb":
        return b >= bc, f"{bc} bullet{'s' if bc > 1 else ''}", f"need {bc}" if b < bc else ""
    if a == "reflect":
        return me["has_reflect"], "once per game", "used" if not me["has_reflect"] else ""
    return b >= MG_COST, "10 bullets", "need 10" if b < MG_COST else ""


def draw_buttons(ctx, me, players, *, hover=None, selected=None, locked=False):
    """Draw the six action buttons."""
    s = ctx.screen
    for a, r in button_rects().items():
        ok, cost, why = button_state(a, me, players)
        c = ACT_COLOR[a]
        face = (28, 33, 68) if ok else (24, 26, 40)
        if hover == a and ok and not locked:
            face = (44, 52, 100)
        rr = r.copy()
        if selected == a:
            rr.inflate_ip(8, 8)
            glow(s, rr.center, 100, c, 110)
        rrect(s, rr, face, 16)
        rrect(s, rr, c if ok else (62, 64, 84), 16, 4 if selected == a else 2)
        draw_icon(s, a, rr.centerx, rr.y + 58, 32, c if ok else (70, 72, 92))
        text(ctx, "body", ACT_NAME[a], (rr.centerx, rr.y + 102), C_TEXT if ok else (85, 88, 110), "midtop")
        text(
            ctx, "tiny", why if (why and not ok) else cost, (rr.centerx, rr.y + 128), C_MUTED if ok else C_RED, "midtop"
        )
        kb = pygame.Rect(rr.x + 8, rr.y + 8, 24, 24)
        rrect(s, kb, (10, 12, 26), 6)
        text(ctx, "tiny", ACT_KEY[a], kb.center, c if ok else (70, 72, 92), "center")
