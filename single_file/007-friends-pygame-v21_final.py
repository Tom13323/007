#!/usr/bin/env python3
"""
007 - Only one shall stand   (version 21, final)
=================================================
v21 = v15 + the campfire: a walk through the forest leads to a fire, where the bots are friends sitting around it.
      Rules, Game Setup, buttons and log are pieces of paper; shots are drawn in crayon.  The friends show
      their choice with their hands, react to every round and applaud the winner.  There is time to look at
      each result, and sounds for the fire, crickets, claps and shots.  The actions have the keys 1 to 6.
      Quit ends the game under the stars.
      Rules, bots and records are those of v15 (see 007-premode-pygame-v15_final.py).

File map (search for these section titles)
    LAYER 0 - RULES ENGINE               what every action costs and who is out
    LAYER 1 - TWO-PLAYER GAME            the solved game for two players
    LAYER 2 - OPPONENT MODEL             what a bot knows about your habits
    LEARNING FROM RESULTS                moves that lost become less likely
    LAYER 1+2+3 - THE BOT                Easy, Normal, Hard
    PERMANENT BOT MEMORY + GAME RECORDS  what is saved between games
    NEURAL MODE                          the trained network v1
    NEURAL MODE v2                       the second network
    SOLVER TOOL                          solves the two-player game again (--solve)
    UI                                   everything on the screen: table, buttons, your turn, round animation,
                                         match, tutorial, setup screen, main()
    CAMPFIRE TABLE                       the match drawn around the fire (class CampView)
    OPENING                              the walk to the fire, "Are you ready?", farewell

Command line
    python 007-friends-pygame-v21_final.py             play   (simple screens only: the folder opening/ is not in this repository;
                                                              the campfire starts with play.py)
    python 007-friends-pygame-v21_final.py --help      all options
"""
import argparse
import base64
import json
import math
import os
import random
import sys
import time
import zlib
from array import array
from collections import defaultdict

try:
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame
except ImportError:                       # engine and bots work without pygame
    pygame = None

try:
    import numpy as np                    # only the Neural mode needs numpy
except ImportError:
    np = None

# ============================================================================
#  LAYER 0 - RULES ENGINE (pure functions, no pygame)
# ============================================================================
MG_COST = 10


def make_player(pid, name, human=False):
    """Create a new player with 0 bullets, an unused Reflect and alive status."""
    return {"id": pid, "name": name, "bullets": 0, "has_reflect": True,
            "alive": True, "human": human}


def alive_players(players):
    """Return the players who are still in the game."""
    return [p for p in players if p["alive"]]


def bomb_cost(players):
    """Return the bullet cost of a Bomb, which is one bullet per other living player."""
    return max(1, len(alive_players(players)) - 1)


def legal_actions(p, players):
    """Return every action this player may choose right now."""
    if not p["alive"]:
        return []
    acts = ["reload", "defense"]
    b = p["bullets"]
    if b >= 1:
        acts.append("shoot")
    if len(alive_players(players)) >= 2 and b >= bomb_cost(players):
        acts.append("bomb")
    if p["has_reflect"]:
        acts.append("reflect")
    if b >= MG_COST:
        acts.append("mg")
    return acts


def resolve_round(players, actions):
    """Resolve one round in which all players act at the same time.

    `actions` maps each player id to {"action": str, "target": id or None}.  The result is
    {"players": new list, "deaths": [ids], "events": [...], "actions": cleaned actions}.

    Rules:
      * Bullets and the Reflect charge are spent the moment an action is chosen.
      * A Machine Gun kills its target whatever it does; two players firing MG at each other both die.
      * Two players who Shoot / Bomb each other cancel, so both survive that exchange.
      * Defense blocks Shoot and Bomb.  Reflect also survives them and kills every attacker.
      * Any other target of a Shoot or Bomb dies, including a player who reloads.
      * A Bomb is a Shoot at every other living player.
      * Survivors who chose Reload gain 1 bullet.
    """
    new = [dict(p) for p in players]
    by_id = {p["id"]: p for p in new}
    live_ids = [p["id"] for p in new if p["alive"]]
    bcost = max(1, len(live_ids) - 1)

    acts = {}
    for pid in live_ids:
        p = by_id[pid]
        raw = actions.get(pid) or {}
        act, tgt = raw.get("action", "reload"), raw.get("target")
        if act == "shoot" and p["bullets"] < 1:
            act = "reload"
        elif act == "mg" and p["bullets"] < MG_COST:
            act = "reload"
        elif act == "bomb" and (p["bullets"] < bcost or len(live_ids) < 2):
            act = "reload"
        elif act == "reflect" and not p["has_reflect"]:
            act = "defense"
        elif act not in ("reload", "shoot", "defense", "bomb", "reflect", "mg"):
            act = "reload"
        if act in ("shoot", "mg"):
            if tgt not in live_ids or tgt == pid:
                others = [i for i in live_ids if i != pid]
                tgt = others[0] if others else None
                if tgt is None:
                    act = "reload"
        else:
            tgt = None
        acts[pid] = {"action": act, "target": tgt}

    for pid, a in acts.items():                       # spend resources immediately
        p, act = by_id[pid], a["action"]
        if act == "shoot":
            p["bullets"] -= 1
        elif act == "mg":
            p["bullets"] -= MG_COST
        elif act == "bomb":
            p["bullets"] -= bcost
        elif act == "reflect":
            p["has_reflect"] = False

    attacks, mg_hits = set(), []
    for pid, a in acts.items():
        if a["action"] == "shoot":
            attacks.add((pid, a["target"]))
        elif a["action"] == "bomb":
            attacks.update((pid, t) for t in live_ids if t != pid)
        elif a["action"] == "mg":
            mg_hits.append((pid, a["target"]))

    deaths, events = set(), []
    mg_set = set(mg_hits)
    for (a, t) in sorted(mg_hits):
        if (t, a) in mg_set:
            if a < t:
                events.append(("mg_clash", a, t))
            deaths.update((a, t))
        else:
            events.append(("mg", a, t))
            deaths.add(t)

    seen_cancel = set()
    for (a, t) in sorted(attacks):
        ta = acts[t]["action"]
        if ta == "reflect":
            deaths.add(a)
            events.append(("reflected", a, t))
        elif ta == "defense":
            events.append(("blocked", a, t))
        elif (t, a) in attacks:
            key = frozenset((a, t))
            if key not in seen_cancel:
                seen_cancel.add(key)
                events.append(("cancel", a, t))
        else:
            deaths.add(t)
            events.append(("hit", a, t))

    for pid in live_ids:
        p = by_id[pid]
        if pid in deaths:
            p["alive"] = False
        elif acts[pid]["action"] == "reload":
            p["bullets"] += 1
    return {"players": new, "deaths": sorted(deaths), "events": events, "actions": acts}


# ============================================================================
#  LAYER 1 - TWO-PLAYER GAME: MATRIX-GAME SOLVER + VALUE ITERATION
# ============================================================================
def solve_matrix_game(A):
    """Solve a zero-sum matrix game by linear programming and return both optimal mixes and its value.

    A[i][j] is the payoff to the row player, who maximises.  The function uses a pure-Python simplex
    method with Bland's rule and returns (row mix, column mix, value of the game).
    """
    m, n = len(A), len(A[0])
    lo = min(min(r) for r in A)
    shift = 1.0 - lo                                   # make every entry >= 1
    T = [[A[i][j] + shift for j in range(n)] + [1.0 if k == i else 0.0 for k in range(m)] + [1.0]
         for i in range(m)]
    z = [-1.0] * n + [0.0] * m + [0.0]
    basis = [n + i for i in range(m)]
    eps = 1e-11
    for _ in range(1000):
        col = -1
        for c in range(n + m):
            if z[c] < -eps:
                col = c
                break
        if col < 0:
            break
        row, best = -1, None
        for i in range(m):
            a = T[i][col]
            if a > eps:
                r = T[i][-1] / a
                if best is None or r < best - 1e-12 or (abs(r - best) <= 1e-12 and basis[i] < basis[row]):
                    best, row = r, i
        if row < 0:
            break
        pv = T[row][col]
        T[row] = [v / pv for v in T[row]]
        for i in range(m):
            if i != row:
                f = T[i][col]
                if f != 0.0:
                    Ti, Tr = T[i], T[row]
                    T[i] = [Ti[k] - f * Tr[k] for k in range(n + m + 1)]
        f = z[col]
        z = [z[k] - f * T[row][k] for k in range(n + m + 1)]
        basis[row] = col
    S = z[-1]
    y = [0.0] * n
    for i, b in enumerate(basis):
        if b < n:
            y[b] = T[i][-1]
    x = [max(0.0, z[n + i]) for i in range(m)]
    sx, sy = sum(x) or 1.0, sum(y) or 1.0
    return [v / sx for v in x], [v / sy for v in y], 1.0 / S - shift


CAP = 12            # bullets above this are treated as CAP inside the solved table
GAMMA = 0.985       # tiny discount: prefer winning sooner, makes cycles converge
CANON = ["reload", "defense", "shoot", "reflect", "mg"]     # Bomb == Shoot with 2 players

# Bullet bonus, used only during play: for every round the bot has just defended in a row (at most
# STREAK_K_CAP rounds), a round in which nobody dies is worth an extra
#     STREAK_K * (my bullet change - their bullet change)        (zero-sum, so the game stays solvable)
# The longer the bot hides without hurting anybody, the more it needs ammunition.  The solved table
# itself has no bullet bonus: tests with 400-game matches showed that any bonus there makes the bot
# waste its Reflect early, so the table stays the true-game equilibrium.
STREAK_K = 0.04
STREAK_K_CAP = 3
V2P_SCALE = 2.0          # packed-table scale


def legal2(b, r):
    """Return the actions of one side in a 2-player position.

    Bomb is left out, because with two players it is the same as Shoot.
    """
    acts = ["reload", "defense"]
    if b >= 1:
        acts.append("shoot")
    if r:
        acts.append("reflect")
    if b >= MG_COST:
        acts.append("mg")
    return acts


def s2idx(b1, b2, r1, r2):
    """Convert a 2-player position into its index in the solved value table.

    A position is (my bullets, your bullets, my Reflect, your Reflect).  Bullets above CAP count as CAP.
    """
    return ((min(b1, CAP) * (CAP + 1) + min(b2, CAP)) * 2 + int(bool(r1))) * 2 + int(bool(r2))


def trans2(b1, b2, r1, r2, a1, a2):
    """Play one 2-player round with the real rules and report where it leads.

    It returns ("T", result, 0) when the round ends the game, with +1, -1 or 0 for side 1.  Otherwise
    it returns ("S", index of the next position, change in the bullet difference).
    """
    ps = [make_player(0, "a"), make_player(1, "b")]
    ps[0]["bullets"], ps[1]["bullets"] = b1, b2
    ps[0]["has_reflect"], ps[1]["has_reflect"] = bool(r1), bool(r2)
    out = resolve_round(ps, {0: {"action": a1, "target": 1}, 1: {"action": a2, "target": 0}})
    q = out["players"]
    if not q[0]["alive"] and not q[1]["alive"]:
        return ("T", 0.0, 0.0)
    if not q[0]["alive"]:
        return ("T", -1.0, 0.0)
    if not q[1]["alive"]:
        return ("T", 1.0, 0.0)
    shape = (q[0]["bullets"] - b1) - (q[1]["bullets"] - b2)       # bullet swing this round
    return ("S", s2idx(q[0]["bullets"], q[1]["bullets"], q[0]["has_reflect"], q[1]["has_reflect"]), shape)


def compute_value_table(max_iter=200, tol=2e-4, verbose=False):
    """Solve the whole 2-player game by value iteration.

    V[s] is the value of position s for player 1, from +1 (certain win) to -1 (certain loss).  All values
    start at 0.  For every position the function builds the payoff table of my action against your
    action: +1, -1 or 0 when the round ends the game, otherwise GAMMA times the value of the next
    position.  V[s] becomes the value of that matrix game.  This repeats until no value changes by
    more than `tol`.
    """
    states = [(b1, b2, r1, r2) for b1 in range(CAP + 1) for b2 in range(CAP + 1)
              for r1 in (0, 1) for r2 in (0, 1)]
    plan = []
    for (b1, b2, r1, r2) in states:
        la, lo = legal2(b1, r1), legal2(b2, r2)
        grid = [[trans2(b1, b2, r1, r2, a, o) for o in lo] for a in la]
        plan.append((s2idx(b1, b2, r1, r2), grid))
    V = [0.0] * len(states)
    for it in range(max_iter):
        delta = 0.0
        for idx, grid in plan:
            A = [[(t[1] if t[0] == "T" else GAMMA * V[t[1]]) for t in row] for row in grid]
            v = solve_matrix_game(A)[2]
            delta = max(delta, abs(v - V[idx]))
            V[idx] = v
        if verbose:
            print(f"  iteration {it + 1}: max change {delta:.6f}", flush=True)
        if delta < tol:
            break
    return V


def pack_table(V):
    """Compress the value table into the text that is embedded in this file."""
    arr = array("h", [int(round(max(-V2P_SCALE, min(V2P_SCALE, v)) / V2P_SCALE * 30000)) for v in V])
    return base64.b64encode(zlib.compress(arr.tobytes(), 9)).decode("ascii")


def unpack_table(b64):
    """Turn the embedded text back into the value table."""
    arr = array("h")
    arr.frombytes(zlib.decompress(base64.b64decode(b64)))
    return [v / 30000.0 * V2P_SCALE for v in arr]


_V2P = None
_DUEL_CACHE = {}


def get_v2p():
    """Return the solved 2-player value table, loading it on first use.

    The table is normally unpacked from _V2P_B64.  Only if that text is missing is the game solved
    from scratch, which takes about a minute.
    """
    global _V2P
    if _V2P is None:
        if _V2P_B64:
            _V2P = unpack_table(_V2P_B64)
        else:
            print("[007] no embedded table - solving the 2-player game (one-off, ~1 min)...", flush=True)
            _V2P = compute_value_table(verbose=False)
    return _V2P


def duel_solution(p1, p2, boost=0):
    """Compute the equilibrium mix of actions for the current 2-player position.

    p1 is the row player.  `boost` is the number of rounds p1 has just defended in a row; each one adds
    STREAK_K to the value of gaining bullets, because the longer a player hides, the more it needs
    ammunition.  The result is (p1's actions, p2's actions, p1's mix, p2's mix, value, payoff table).
    """
    b1, b2 = p1["bullets"], p2["bullets"]
    r1, r2 = bool(p1["has_reflect"]), bool(p2["has_reflect"])
    boost = max(0, min(int(boost), STREAK_K_CAP))
    key = (b1, b2, r1, r2, boost)
    hit = _DUEL_CACHE.get(key)
    if hit:
        return hit
    V = get_v2p()
    k_eff = STREAK_K * boost
    la, lo = legal2(b1, r1), legal2(b2, r2)
    A = []
    for a in la:
        row = []
        for o in lo:
            t = trans2(b1, b2, r1, r2, a, o)
            row.append(t[1] if t[0] == "T" else GAMMA * V[t[1]] + k_eff * t[2])
        A.append(row)
    x, y, v = solve_matrix_game(A)
    if len(_DUEL_CACHE) > 20000:
        _DUEL_CACHE.clear()
    sol = (la, lo, x, y, v, A)
    _DUEL_CACHE[key] = sol
    return sol


def duel_value(me, opp):
    """Return how good a 2-player position is for `me` according to the solved table."""
    return get_v2p()[s2idx(me["bullets"], opp["bullets"], me["has_reflect"], opp["has_reflect"])]


# ============================================================================
#  LAYER 2 - OPPONENT MODEL
# ============================================================================
def bucket(b):
    """Group a bullet count into one of 6 bands so that habits can be counted with little data.

    The bands are 0, 1-2, 3-5, 6-8, 9 and 10+.
    """
    return 0 if b == 0 else 1 if b <= 2 else 2 if b <= 5 else 3 if b <= 8 else 4 if b == 9 else 5


STREAK_PRIOR = {1: 0.50, 2: 0.33, 3: 0.15, 4: 0.05}   # P(opponent defends AGAIN | it has defended d rounds in a row; 4 = "4 or more")
STREAK_PRIOR_WEIGHT = 6.0       # the prior is worth this many observations; real data takes over as it accumulates
_UNSET = object()


def streak_bucket(d):
    """Group a Defense streak length into 1, 2, 3 or '4 or more'."""
    return min(int(d), 4)


class OppMemory:
    """Model one opponent's habits from the moves it has made.

    It counts how often the opponent chose each action, by bullet band, by (band, last move) and by
    Defense streak.  The live part fades a little every round, so it follows the current game.  The
    base part holds earlier games; it is attached when a game starts and does not change during it.
    """

    def __init__(self, decay=0.93):
        """Create an empty model of one opponent.

        `decay` is how much every older observation still counts after each new one: 0.93 inside a game,
        1.0 for the saved long-term model, which fades once per game instead.  The tables are c0 (all
        moves), c1 (by bullet band), c2 (by band and last move), cs (by Defense streak) and tgt (who this
        opponent shoots at).
        """
        self.DECAY = decay
        self.c0 = defaultdict(float)
        self.c1 = defaultdict(lambda: defaultdict(float))
        self.c2 = defaultdict(lambda: defaultdict(float))
        self.cs = defaultdict(lambda: defaultdict(float))
        self.tgt = defaultdict(float)
        self.last = None
        self.streak = 0
        self.base = None
        self.base_w = 0.0

    def reset_game(self):
        """Start a new game by forgetting the last move and the current streak, keeping the counts."""
        self.last = None
        self.streak = 0

    def attach_base(self, base):
        """Attach the frozen counts from earlier games as the base of this model.

        Every stored game counts in full, with no cap, so the model improves with every game played.
        """
        self.base = base
        self.base_w = 1.0 if sum(base.c0.values()) > 0 else 0.0

    def update(self, bullets, action, target):
        """Count one observed move and update the Defense streak.

        All earlier counts fade by DECAY before the new move is added.
        """
        bk = bucket(bullets)
        sb = streak_bucket(self.streak)
        for k in self.c0:
            self.c0[k] *= self.DECAY
        self.c0[action] += 1.0
        for table, key in ((self.c1, bk), (self.c2, (bk, self.last)), (self.cs, sb)):
            row = table[key]
            for k in row:
                row[k] *= self.DECAY
            row[action] += 1.0
        if action in ("shoot", "mg") and target is not None:
            for k in list(self.tgt):
                self.tgt[k] *= self.DECAY
            self.tgt[target] += 1.0
        self.streak = self.streak + 1 if action == "defense" else 0
        self.last = action

    def _comb(self, name, key=None):
        """Add the live counts and the frozen base counts of one table row."""
        out = defaultdict(float)
        for src, w in ((self, 1.0), (self.base, self.base_w)):
            if src is None or w <= 0:
                continue
            t = getattr(src, name)
            row = t if key is None else t.get(key)
            if row:
                for k, v in row.items():
                    out[k] += w * v
        return out

    def dist(self, bullets, names, merge_bomb, last=_UNSET):
        """Estimate how likely each action is for this opponent in its current situation.

        Only the actions in `names` are considered.  The estimate starts from all moves, then is refined by
        the bullet band and by the last move, each step weighted by how much data it has.  The result is
        (probabilities or None, number of observations).
        """
        last = self.last if last is _UNSET else last

        def merged(row):
            """Count Bomb as Shoot when the caller asks for that."""
            out = defaultdict(float)
            for k, v in row.items():
                out["shoot" if (merge_bomb and k == "bomb") else k] += v
            return out
        r0 = merged(self._comb("c0"))
        n_all = sum(r0.values())
        if n_all <= 0:
            return None, 0.0
        s0 = sum(r0.get(a, 0.0) for a in names)
        if s0 <= 0:
            return None, 0.0
        p = {a: r0.get(a, 0.0) / s0 for a in names}
        bk = bucket(bullets)
        for row in (self._comb("c1", bk), self._comb("c2", (bk, last))):
            if row:
                r = merged(row)
                n = sum(r.get(a, 0.0) for a in names)
                p = {a: (r.get(a, 0.0) + 2.0 * p[a]) / (n + 2.0) for a in names}
        return p, n_all

    def streak_def_prob(self, d=None):
        """Estimate how likely this opponent is to defend again after its current Defense streak.

        It starts from the prior 50 / 33 / 15 / 5 % for streaks of 1 / 2 / 3 / 4+ and moves toward what has
        really been observed as data comes in.  The result is None when there is no streak.
        """
        d = self.streak if d is None else d
        if d <= 0:
            return None, 0.0
        sb = streak_bucket(d)
        row = self._comb("cs", sb)
        n = sum(row.values())
        pr = STREAK_PRIOR[sb]
        return (row.get("defense", 0.0) + STREAK_PRIOR_WEIGHT * pr) / (n + STREAK_PRIOR_WEIGHT), n

    def target_shares(self):
        """Return how often this opponent has shot at each player."""
        tot = sum(self.tgt.values())
        if tot < 2.0:
            return None, tot
        return {k: v / tot for k, v in self.tgt.items()}, tot

    def scale_inplace(self, f):
        """Multiply every count by f so that older games count less."""
        for row in [self.c0] + list(self.c1.values()) + list(self.c2.values()) + list(self.cs.values()) + [self.tgt]:
            for k in row:
                row[k] *= f

    def to_json(self):
        """Convert the counts to JSON for the memory files."""
        r4 = lambda row: {k: round(v, 4) for k, v in row.items()}
        return {"decay": self.DECAY, "c0": r4(self.c0),
                "c1": {str(k): r4(v) for k, v in self.c1.items()},
                "c2": {f"{k[0]}|{k[1]}": r4(v) for k, v in self.c2.items()},
                "cs": {str(k): r4(v) for k, v in self.cs.items()},
                "tgt": {str(k): round(v, 4) for k, v in self.tgt.items()}}

    @classmethod
    def from_json(cls, d, decay=None):
        """Rebuild a model from its JSON form."""
        m = cls(d.get("decay", 0.93) if decay is None else decay)
        m.c0.update(d.get("c0", {}))
        for k, row in d.get("c1", {}).items():
            m.c1[int(k)].update(row)
        for k, row in d.get("c2", {}).items():
            bk, last = k.split("|", 1)
            m.c2[(int(bk), None if last == "None" else last)].update(row)
        for k, row in d.get("cs", {}).items():
            m.cs[int(k)].update(row)
        for k, v in d.get("tgt", {}).items():
            m.tgt[int(k)] = v
        return m


# What a human does when it is NOT defending: mostly it reloads ("waits, then reloads").
HUMAN_REST = {"reload": 1.0, "shoot": 0.25, "bomb": 0.10, "reflect": 0.10}


def human_rest(names, emp=None, n=0.0):
    """Split the probability of the non-Defense moves the way a human usually plays them.

    It starts from a typical human split (mostly Reload) and blends in what this player has really done.
    """
    base = {a: HUMAN_REST.get(a, 0.0) for a in names if a != "defense"}
    if "mg" in names:                                   # 10+ bullets: it will fire
        base["mg"] = 3.0
        base["reload"] = 0.2
    if emp:
        obs = {a: emp.get(a, 0.0) for a in base}
        so, sb = sum(obs.values()), sum(base.values())
        if so > 1e-9 and sb > 1e-9:
            w = n / (n + 8.0)
            base = {a: (1 - w) * base[a] / sb + w * obs[a] / so for a in base}
    return base


def apply_streak(p, d, mem, rest_hint=None):
    """Adjust an action distribution so that its Defense share follows the Defense-streak model.

    `p` maps actions to probabilities.  The Defense share is set by the streak model and the other
    actions share the rest, in the proportions of `rest_hint` if given.  The result is (new
    distribution, whether it was applied).
    """
    if d <= 0 or "defense" not in p:
        return p, False
    pd, _ = mem.streak_def_prob(d)
    rest = {a: w for a, w in (rest_hint or p).items() if a != "defense" and a in p}
    if not rest:
        return p, False
    s = sum(rest.values())
    if s <= 1e-12:
        rest = {a: 1.0 for a in rest}
        if "reload" in rest:
            rest = {"reload": 1.0}
        s = sum(rest.values())
    out = {a: (1.0 - pd) * w / s for a, w in rest.items()}
    out["defense"] = pd
    return out, True


# ============================================================================
#  LEARNING FROM RESULTS (win / loss feedback per situation)
# ============================================================================
LEARN_BETA = 0.35         # a learned factor never moves an action's probability by more than +-35 %
LEARN_K = 6.0             # shrinkage: a situation needs real evidence before it counts
LEARN_RECENCY = 0.85      # the last decisions of a game get the blame / credit (weight 0.85 ** rounds-from-the-end)
LEARN_GAME_DECAY = 0.98   # old games fade slowly
HUMAN_GAME_DECAY = 0.97


def situation_key(my_bullets, max_opp_bullets, human_streak):
    """Build the situation label that the win / loss lessons are stored under.

    The label is: my bullet band | the richest opponent's bullet band | the human's Defense streak (0-3+).
    """
    return f"{bucket(my_bullets)}|{bucket(max_opp_bullets)}|{min(int(human_streak), 3)}"


class DecisionStats:
    """Store how well each action worked out in each situation in earlier games.

    For each situation and action it keeps how much better or worse than its fair share the bot
    finished after choosing that action.
    """

    def __init__(self):
        """Create empty statistics."""
        self.t = {}           # key -> action -> [sum of advantage x weight, sum of weight]

    def add(self, key, action, adv, w):
        """Record the outcome of one decision."""
        cell = self.t.setdefault(key, {}).setdefault(action, [0.0, 0.0])
        cell[0] += adv * w
        cell[1] += w

    def factor(self, key, action):
        """Return the multiplier that the lessons give this action in this situation.

        The factor lies within 1 +- LEARN_BETA and stays close to 1 while there is little evidence (LEARN_K).
        """
        cell = self.t.get(key, {}).get(action)
        if not cell:
            return 1.0
        m = max(-1.0, min(1.0, cell[0] / (cell[1] + LEARN_K)))
        return 1.0 + LEARN_BETA * m

    def decay(self, f):
        """Make older games count less."""
        for acts in self.t.values():
            for cell in acts.values():
                cell[0] *= f
                cell[1] *= f

    def to_json(self):
        """Convert the statistics to JSON."""
        return {k: {a: [round(c[0], 4), round(c[1], 4)] for a, c in acts.items()} for k, acts in self.t.items()}

    @classmethod
    def from_json(cls, d):
        """Rebuild the statistics from their JSON form."""
        s = cls()
        s.t = {k: {a: list(c) for a, c in acts.items()} for k, acts in d.items()}
        return s


# ============================================================================
#  LAYER 1+2+3 - THE BOT
# ============================================================================
def softmax(vals, tau):
    """Turn scores into probabilities, sharper for a small tau."""
    m = max(vals)
    e = [math.exp((v - m) / tau) for v in vals]
    s = sum(e)
    return [v / s for v in e]


def sample_index(probs, rng):
    """Draw a random index with the given probabilities."""
    r, acc = rng.random(), 0.0
    for i, p in enumerate(probs):
        acc += p
        if r <= acc:
            return i
    return len(probs) - 1


def eval_state(players, me_id):
    """Score a position for `me` between -1 (lost) and +1 (won).

    With two players left the value comes exactly from the solved table; with more players it is a
    heuristic based on bullets, Reflect and the number of players.
    """
    me = next(p for p in players if p["id"] == me_id)
    live = [p for p in players if p["alive"]]
    if not live:
        return 0.0
    if not me["alive"]:
        return -1.0
    others = [p for p in live if p["id"] != me_id]
    if not others:
        return 1.0
    if len(others) == 1:
        return GAMMA * duel_value(me, others[0])
    n = len(live)
    v = 0.6 * (2.0 / n - 1.0)
    v += 0.04 * min(me["bullets"], 10) + (0.15 if me["bullets"] >= MG_COST else 0.0)
    if me["has_reflect"]:
        v += 0.08
    for o in others:
        v -= 0.02 * min(o["bullets"], 10)
        if o["has_reflect"]:
            v -= 0.02
        if o["bullets"] >= MG_COST:
            v -= 0.5 / (n - 1)
        elif o["bullets"] == MG_COST - 1:
            v -= 0.2 / (n - 1)
    return max(-0.9, min(0.9, v))


class ThinkingBot:
    """Play as the game's bot, using the solved game, opponent models and look-ahead.

    One bot is created per seat and match.  choose() picks the action for a round and observe() sees
    what everybody did afterwards.  The layers are explained in the file header.
    """
    LEVELS = {
        "easy":   dict(tau=0.45, mistake=0.35, exploit=0.0, tol=0.0,  samples=60),
        "normal": dict(tau=0.12, mistake=0.03, exploit=0.5,  tol=0.12, samples=100),
        "hard":   dict(tau=0.05, mistake=0.0,  exploit=0.85, tol=0.30, samples=160),
    }
    PATTERN_ROUNDS = 8.0    # the 50/33/15/5 streak prior counts as this many observations when exploiting

    def __init__(self, pid, difficulty="normal", rng=None, samples=None, state=None):
        """Create a bot for one seat with the settings of its difficulty level.

        `state` is this seat's saved memory (see BotStore.load); None means the bot starts with no memory.
        """
        self.pid = pid
        self.cfg = dict(self.LEVELS[difficulty])
        if samples:
            self.cfg["samples"] = samples
        self.rng = rng or random.Random()
        self.mem = {}
        self.last_probs = []
        self.last_mix = []          # [(action, target id or None, probability)] of the last choice (REPLAY)
        self.my_streak = 0          # how many rounds in a row THIS bot has defended
        self.state = state
        if state is not None:       # earlier games = a frozen base; the new game is analysed on top of it
            self._mem(0).attach_base(state["human"])

    # ---- memory -----------------------------------------------------------
    def _mem(self, pid):
        """Return this bot's in-game model of one opponent, creating it when needed."""
        if pid not in self.mem:
            self.mem[pid] = OppMemory()
        return self.mem[pid]

    def observe(self, players_before, actions):
        """Update the opponent models and the bot's own Defense streak after a round."""
        for p in players_before:
            if p["alive"] and p["id"] != self.pid and p["id"] in actions:
                a = actions[p["id"]]
                self._mem(p["id"]).update(p["bullets"], a["action"], a.get("target"))
        mine = actions.get(self.pid)
        if mine:
            self.my_streak = self.my_streak + 1 if mine["action"] == "defense" else 0

    def _learn_factors(self, me, opps, names):
        """Return the multiplier for each action that the lessons from earlier games give."""
        if self.state is None:
            return {a: 1.0 for a in names}
        hm = self.mem.get(0)
        hs = hm.streak if (hm is not None and any(o["id"] == 0 for o in opps)) else 0
        key = situation_key(me["bullets"], max(o["bullets"] for o in opps), hs)
        return {a: self.state["learn"].factor(key, a) for a in names}

    # ---- public API ---------------------------------------------------------
    def choose(self, players, round_no=0):
        """Choose this bot's action for the round.

        With one opponent left it uses the solved 2-player strategy, otherwise the Monte-Carlo look-ahead.
        Defense and Reflect are not allowed when no opponent has a bullet, because they cannot help.
        """
        me = next(p for p in players if p["id"] == self.pid)
        opps = [p for p in players if p["alive"] and p["id"] != self.pid]
        if not opps:
            return {"action": "reload", "target": None}
        # Secured rule: opponents with 0 bullets cannot attack, so Defense and
        # Reflect are pointless (and Reflect would be wasted). Ban them; the
        # bot still chooses among Reload / Shoot / Bomb / MG as usual.
        ban = ("defense", "reflect") if all(o["bullets"] == 0 for o in opps) else ()
        if len(opps) == 1:
            return self._duel(me, opps[0], ban)
        return self._melee(me, opps, players, ban)

    # ---- 2 players left: solved game + safe exploitation --------------------
    def _duel(self, me, opp, ban=()):
        """Choose an action when only one opponent is left.

        Steps: 1) take the equilibrium mix of the solved position; 2) predict the opponent from its model,
        plus the Defense-streak pattern for the human; 3) lean toward the best answer to that prediction,
        but only as far as the worst case stays within `tol` of the equilibrium value; 4) apply the
        lessons from earlier games; 5) mix in the difficulty's random mistakes.
        """
        la, lo, x, y, v, A = duel_solution(me, opp, self.my_streak)
        mem = self._mem(opp["id"])
        emp, n = mem.dist(opp["bullets"], lo, merge_bomb=True)
        q = list(y)
        if emp:
            lam_m = n / (n + 3.0)
            q = [(1 - lam_m) * y[j] + lam_m * emp[lo[j]] for j in range(len(lo))]
            s = sum(q)
            q = [w / s for w in q]
        pattern = False
        if opp.get("human"):
            # "After d rounds of Defense a human defends again with 50 / 33 / 15 / 5 %":
            # weight every outcome by how likely the human's next move really is.
            hint = human_rest(lo, emp, n)
            qd, pattern = apply_streak(dict(zip(lo, q)), mem.streak, mem, hint)
            q = [qd[a] for a in lo]
        n_eff = n + (self.PATTERN_ROUNDS if pattern else 0.0)
        ev = [sum(q[j] * A[i][j] for j in range(len(lo))) for i in range(len(la))]
        soft = softmax(ev, 0.03)
        lam = self.cfg["exploit"] * (n_eff / (n_eff + 4.0)) if (emp or pattern) else 0.0
        mix = list(x)
        for _ in range(8):
            mix = [(1 - lam) * x[i] + lam * soft[i] for i in range(len(la))]
            worst = min(sum(mix[i] * A[i][j] for i in range(len(la))) for j in range(len(lo)))
            if worst >= v - self.cfg["tol"]:
                break
            lam *= 0.6
        fac = self._learn_factors(me, [opp], la)          # lessons from won / lost games (bounded +-35 %)
        mix = [m * fac[la[i]] for i, m in enumerate(mix)]
        s = sum(mix)
        mix = [m / s for m in mix]
        mk = self.cfg["mistake"]
        mix = [(1 - mk) * m + mk / len(la) for m in mix]
        if ban:
            mix = [0.0 if la[i] in ban else m for i, m in enumerate(mix)]
            if sum(mix) <= 1e-9:
                mix = [0.0 if la[i] in ban else 1.0 for i in range(len(la))]
        s = sum(mix)
        mix = [m / s for m in mix]
        self.last_probs = sorted(zip(la, mix), key=lambda t: -t[1])
        self.last_mix = [(b, opp["id"] if b in ("shoot", "mg") else None, m) for b, m in zip(la, mix) if b not in ban]
        a = la[sample_index(mix, self.rng)]
        return {"action": a, "target": opp["id"] if a in ("shoot", "mg") else None}

    # ---- 3+ players: Monte-Carlo one-ply look-ahead with the real engine -----
    def _opp_profile(self, o, alive, viewer):
        """Predict one opponent's next move for the look-ahead.

        It starts from that opponent's own equilibrium against its most dangerous rival, adjusts it for
        the number of armed players, and blends in what has been observed, plus the Defense-streak pattern
        for the human.  The result is a list of (action, target, probability).
        """
        rivals = [p for p in alive if p["id"] != o["id"]]
        rival = max(rivals, key=lambda p: (p["bullets"], p["id"] == viewer["id"]))
        la, lo, x, y, v, A = duel_solution(o, rival)
        prior = {a: x[i] for i, a in enumerate(la)}
        crowd = max(0, sum(1 for p in rivals if p["bullets"] >= 1) - 1)
        prior["reload"] /= (1.0 + 0.6 * crowd)
        prior["defense"] *= (1.0 + 0.3 * crowd)
        n = len(alive)
        if o["bullets"] >= n - 1 and "shoot" in prior:
            mv = prior["shoot"] * 0.25
            prior["shoot"] -= mv
            prior["bomb"] = mv
        s = sum(prior.values())
        prior = {a: w / s for a, w in prior.items()}
        mem = self.mem.get(o["id"])
        if mem:
            emp, nn = mem.dist(o["bullets"], list(prior), merge_bomb=False)
            if emp:
                lam = nn / (nn + (6.0 if o["human"] else 10.0))
                prior = {a: (1 - lam) * prior[a] + lam * emp[a] for a in prior}
        if mem and o.get("human"):
            names = list(prior)
            e2, n2 = mem.dist(o["bullets"], names, merge_bomb=False)
            prior, _ = apply_streak(prior, mem.streak, mem, human_rest(names, e2, n2))   # defense streak 50/33/15/5 %
        tw = {p["id"]: 1.0 + 0.5 * p["bullets"] + (1.5 if p["bullets"] >= 8 else 0.0) for p in rivals}
        if mem:
            shares, cnt = mem.target_shares()
            if shares:
                mu = cnt / (cnt + 6.0)
                tot = sum(tw.values())
                tw = {t: (1 - mu) * w / tot + mu * shares.get(t, 0.0) for t, w in tw.items()}
        tsum = sum(tw.values())
        out = []
        for a, pa in prior.items():
            if pa <= 0:
                continue
            if a in ("shoot", "mg"):
                for t, w in tw.items():
                    out.append((a, t, pa * w / tsum))
            else:
                out.append((a, None, pa))
        return out

    def _melee(self, me, opps, players, ban=()):
        """Choose an action when two or more opponents are left.

        It draws `samples` guesses of everybody else's moves, plays every own action against each guess
        with the real rules engine, and averages eval_state() of the results.  The final choice uses
        softmax(tau), the lessons from earlier games and the difficulty's mistake rate.
        """
        alive = [p for p in players if p["alive"]]
        rng, cfg = self.rng, self.cfg
        profiles_dist = {o["id"]: self._opp_profile(o, alive, me) for o in opps}
        cum = {}
        for oid, dist in profiles_dist.items():
            c, acc = [], 0.0
            for (a, t, p) in dist:
                acc += p
                c.append(acc)
            cum[oid] = (dist, c, acc)
        profiles = []
        for _ in range(cfg["samples"]):
            prof = {}
            for oid, (dist, c, tot) in cum.items():
                r = rng.random() * tot
                k = 0
                while k < len(c) - 1 and r > c[k]:
                    k += 1
                prof[oid] = {"action": dist[k][0], "target": dist[k][1]}
            profiles.append(prof)
        cands = []
        for a in legal_actions(me, players):
            if a in ban:
                continue
            if a in ("shoot", "mg"):
                cands += [(a, o["id"]) for o in opps]
            else:
                cands.append((a, None))
        ev = []
        for (a, t) in cands:
            tot = 0.0
            for prof in profiles:
                acts = dict(prof)
                acts[me["id"]] = {"action": a, "target": t}
                tot += eval_state(resolve_round(players, acts)["players"], me["id"])
            ev.append(tot / len(profiles))
        probs = softmax(ev, cfg["tau"])
        fac = self._learn_factors(me, opps, {a for a, _ in cands})      # lessons from won / lost games
        probs = [p * fac[a] for (a, _), p in zip(cands, probs)]
        s = sum(probs)
        probs = [p / s for p in probs]
        mk = cfg["mistake"]
        probs = [(1 - mk) * p + mk / len(cands) for p in probs]
        agg = defaultdict(float)
        for (a, t), p in zip(cands, probs):
            agg[a] += p
        self.last_probs = sorted(agg.items(), key=lambda t: -t[1])
        self.last_mix = [(b, o, p) for (b, o), p in zip(cands, probs)]
        a, t = cands[sample_index(probs, rng)]
        return {"action": a, "target": t}


# ============================================================================
#  PERMANENT BOT MEMORY + GAME RECORDS
# ============================================================================
SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # the folder of the whole project
DEFAULT_DATA_DIR = os.path.join(SCRIPT_DIR, "my_games", "old_bot")
# Which player counts each bot slot takes part in (and therefore learns from):
#   Bot 1 sits in 2-, 3- and 5-player games, Bot 2 in 3- and 5-, Bots 3 and 4 only in 5-player games.
SLOT_MODES = {1: (2, 3, 5), 2: (3, 5), 3: (5,), 4: (5,)}
MAX_SLOT = 4


TUNABLE_DEFAULTS = {"STREAK_PRIOR_WEIGHT": 6.0, "PATTERN_ROUNDS": 8.0}


def apply_params(params):
    """Put the tuned variables into force."""
    global STREAK_PRIOR_WEIGHT
    STREAK_PRIOR_WEIGHT = float(params["STREAK_PRIOR_WEIGHT"])
    ThinkingBot.PATTERN_ROUNDS = float(params["PATTERN_ROUNDS"])


def new_bot_state(slot):
    """Create the empty memory of one bot seat."""
    return {"slot": slot, "modes": list(SLOT_MODES[slot]), "games": 0, "wins": 0, "losses": 0, "draws": 0,
            "human": OppMemory(decay=1.0), "learn": DecisionStats()}


def bot_state_to_json(st):
    """Convert a bot seat's memory to JSON."""
    return {"version": 1, "slot": st["slot"], "modes_players": st["modes"],
            "games": st["games"], "bot_wins": st["wins"], "bot_losses": st["losses"], "draws": st["draws"],
            "human_model": st["human"].to_json(), "decision_stats": st["learn"].to_json()}


def bot_state_from_json(d, slot):
    """Rebuild a bot seat's memory from its JSON form."""
    st = new_bot_state(slot)
    st["games"], st["wins"] = d.get("games", 0), d.get("bot_wins", 0)
    st["losses"], st["draws"] = d.get("bot_losses", 0), d.get("draws", 0)
    st["human"] = OppMemory.from_json(d.get("human_model", {}), decay=1.0)
    st["learn"] = DecisionStats.from_json(d.get("decision_stats", {}))
    return st


def apply_record(st, rec, weight=1.0, sim=False):
    """Let one bot seat learn from one finished game.

    The game is rebuilt from its recorded actions with the real rules engine.  The same function is
    used after every game and by 007-train-bot.py, so both give identical results.
      * The seat's model of the human counts what the human did.
      * After a loss (win) the bot's late decisions become less (more) likely in the same situation,
        measured against the fair share 1/n.
    With sim=True (a practice game against a simulated human) only the lessons are learned, usually
    with a weight below 1.  It returns False when this seat did not take part in the game.
    """
    slot, n = st["slot"], rec["n"]
    if slot >= n:
        return False
    hm, ls = st["human"], st["learn"]
    if not sim:
        hm.scale_inplace(HUMAN_GAME_DECAY)
        ls.decay(LEARN_GAME_DECAY)
        hm.reset_game()
    players = [make_player(i, f"P{i}") for i in range(n)]
    hs = 0                                   # the human's defense streak (for the situation key)
    decisions = []
    for rd in rec["rounds"]:
        acts = {int(k): v for k, v in rd.items()}
        me = players[slot]
        if me["alive"] and slot in acts:
            mo = max((p["bullets"] for p in players if p["alive"] and p["id"] != slot), default=0)
            decisions.append((situation_key(me["bullets"], mo, hs), acts[slot]["action"]))
        h = players[0]
        if h["alive"] and 0 in acts:
            if not sim:
                hm.update(h["bullets"], acts[0]["action"], acts[0].get("target"))
            hs = hs + 1 if acts[0]["action"] == "defense" else 0
        else:
            hs = 0
        players = resolve_round(players, acts)["players"]
    winner = rec.get("winner")
    res = 1.0 if winner == slot else (0.0 if winner is None else -1.0)
    adv = res - (2.0 / n - 1.0)
    for j, (key, action) in enumerate(reversed(decisions)):
        w = weight * (LEARN_RECENCY ** j)
        ls.add(key, action, adv * w, w)
    if not sim:
        st["games"] += 1
        st["wins"] += res > 0
        st["losses"] += res < 0
        st["draws"] += res == 0
    return True


def make_record(rec_id, cfg, n, history, winner):
    """Build the record of a finished game that is saved and can be replayed."""
    return {"v": 1, "id": rec_id, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "n": n, "mode": n - 1,
            "difficulty": cfg.get("difficulty", "normal"), "timer": cfg.get("timer", 10), "winner": winner,
            "rounds": [{str(pid): {"action": a["action"], "target": a.get("target")} for pid, a in r.items()}
                       for r in history]}


class BotStore:
    """Read and write the bots' memory files and the game records.

    The folder holds bot1_memory.json ... bot4_memory.json, game_records.jsonl (one game per line)
    and tuned_params.json.
    """

    def __init__(self, data_dir=None):
        """Use the given data folder, or my_games/old_bot."""
        self.dir = data_dir or DEFAULT_DATA_DIR
        self.records_path = os.path.join(self.dir, "game_records.jsonl")

    def memory_path(self, slot):
        """Return the path of one seat's memory file."""
        return os.path.join(self.dir, f"bot{slot}_memory.json")

    def load(self, slot):
        """Load one seat's memory, or an empty memory if there is no usable file."""
        try:
            with open(self.memory_path(slot), encoding="utf-8") as f:
                return bot_state_from_json(json.load(f), slot)
        except (OSError, ValueError):
            return new_bot_state(slot)

    def save(self, st):
        """Save one seat's memory safely through a temporary file."""
        os.makedirs(self.dir, exist_ok=True)
        path = self.memory_path(st["slot"])
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(bot_state_to_json(st), f, indent=1)
        os.replace(path + ".tmp", path)

    def records(self):
        """Return every recorded game, skipping damaged lines."""
        out = []
        try:
            with open(self.records_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            out.append(json.loads(line))
                        except ValueError:
                            pass                      # skip a damaged line, keep the rest
        except OSError:
            pass
        return out

    def next_id(self):
        """Return the number of the next game record."""
        return len(self.records()) + 1

    # ---- tuned variables (written by 007-train-bot.py after every game) ------
    @property
    def params_path(self):
        """Return the path of the tuned-variables file."""
        return os.path.join(self.dir, "tuned_params.json")

    def load_params(self):
        """Load the tuned variables, using the defaults where the file has none."""
        out = dict(TUNABLE_DEFAULTS)
        try:
            with open(self.params_path, encoding="utf-8") as f:
                d = json.load(f)
            for k in TUNABLE_DEFAULTS:
                if isinstance(d.get(k), (int, float)) and d[k] >= 0:
                    out[k] = float(d[k])
            out["history"] = d.get("history", [])
        except (OSError, ValueError, AttributeError):
            pass
        return out

    def save_params(self, params):
        """Save the tuned variables safely through a temporary file."""
        os.makedirs(self.dir, exist_ok=True)
        with open(self.params_path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(params, f, indent=1)
        os.replace(self.params_path + ".tmp", self.params_path)

    def add_game(self, rec):
        """Save a finished game and let every bot seat that played learn from it."""
        os.makedirs(self.dir, exist_ok=True)
        with open(self.records_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        for slot in range(1, MAX_SLOT + 1):
            if slot < rec["n"]:
                st = self.load(slot)
                apply_record(st, rec)
                self.save(st)

    @staticmethod
    def summary(records):
        """Count the recorded games, wins, losses and draws."""
        s = {"games": len(records), "wins": 0, "losses": 0, "draws": 0, "by_mode": {}}
        for r in records:
            w = r.get("winner")
            k = "wins" if w == 0 else ("draws" if w is None else "losses")
            s[k] += 1
            m = s["by_mode"].setdefault(r["n"], [0, 0, 0])
            m[0 if w == 0 else (2 if w is None else 1)] += 1
        return s


# ============================================================================
#  NEURAL MODE - THE TRAINED NETWORK (neural_network_bot/neural_v1.npz)
# ============================================================================
# The functions below are copied from the training program (Tracker, opp_order, _block, encode,
# legal_mask, decode, NpNet, load_np, masked_probs, sample) with an nn_ prefix, so the network sees
# exactly the same 124 inputs.  The rules engine of this
# file is identical to the one the network was trained with.
NN_MODEL_PATH = os.path.join(SCRIPT_DIR, "neural_network_bot", "neural_v1.npz")
NN_DATA_DIR = os.path.join(SCRIPT_DIR, "my_games", "neural_v1")
NN_RECORD_DIFFICULTY = "hard"        # the name of this bot in the game records

NN_KINDS = ["reload", "defense", "shoot", "bomb", "reflect", "mg"]
NN_LAST = ["none"] + NN_KINDS
# flat action space: 0 reload, 1 defense, 2 bomb, 3 reflect, 4-7 shoot opponent slot k, 8-11 MG opponent slot k
NN_ACT_KIND = ["reload", "defense", "bomb", "reflect"] + ["shoot"] * 4 + ["mg"] * 4
NN_PBLOCK = 23
NN_OBS_DIM = 5 * NN_PBLOCK + 9        # 124 inputs


class NNTracker:
    """The public history of one game, as every player can see it ."""

    def __init__(self, n):
        """Start an empty history for n players."""
        self.last = ["none"] * n
        self.streak = [0] * n
        self.counts = [[0] * 6 for _ in range(n)]
        self.acted = [0] * n
        self.hit_by = [set() for _ in range(n)]     # who attacked this player last round
        self.round = 0

    def update(self, players_before, acts):
        """Add one finished round."""
        live = [p["id"] for p in players_before if p["alive"]]
        new_hit = [set() for _ in self.last]
        for pid, a in acts.items():
            k = a["action"]
            self.last[pid] = k
            self.streak[pid] = self.streak[pid] + 1 if k == "defense" else 0
            self.counts[pid][NN_KINDS.index(k)] += 1
            self.acted[pid] += 1
            if k in ("shoot", "mg") and a.get("target") is not None:
                new_hit[a["target"]].add(pid)
            elif k == "bomb":
                for t in live:
                    if t != pid:
                        new_hit[t].add(pid)
        self.hit_by = new_hit
        self.round += 1


def nn_opp_order(players, me):
    """Living opponents, richest first (ties: seat order after me).  Slot k of the net = order[k]."""
    n = len(players)
    opps = [p for p in players if p["alive"] and p["id"] != me]
    opps.sort(key=lambda p: (-p["bullets"], (p["id"] - me) % n))
    return [p["id"] for p in opps]


def _nn_block(p, tr, bc, human_pid, me):
    """The 23 inputs that describe one player."""
    b, pid = p["bullets"], p["id"]
    f = [1.0, min(b, 12) / 12.0, float(b == 0), float(b >= 1), float(b >= bc), float(b >= MG_COST),
         float(p["has_reflect"]), min(tr.streak[pid], 5) / 5.0]
    oh = [0.0] * 7
    oh[NN_LAST.index(tr.last[pid])] = 1.0
    f += oh
    a = max(1, tr.acted[pid])
    f += [c / a for c in tr.counts[pid]]
    f.append(float(pid == human_pid))
    if pid == me:
        f.append(float(len(tr.hit_by[me]) > 0))          # somebody attacked me last round
    else:
        f.append(float(pid in tr.hit_by[me]))            # this opponent attacked me last round
    return f


def nn_encode(players, me, tr, human_pid):
    """Turn the position into the network's 124 inputs, from player `me`'s point of view."""
    n = len(players)
    alive = [p for p in players if p["alive"]]
    bc = max(1, len(alive) - 1)
    order = nn_opp_order(players, me)
    x = _nn_block(players[me], tr, bc, human_pid, me)
    for k in range(4):
        x += _nn_block(players[order[k]], tr, bc, human_pid, me) if k < len(order) else [0.0] * NN_PBLOCK
    na = [0.0] * 4
    na[min(len(alive), 5) - 2] = 1.0
    x += na + [float(n == 2), float(n == 3), float(n >= 4), min(tr.round, 50) / 50.0, bc / 4.0]
    return x, order


def nn_legal_mask(players, me, order, secured):
    """Which of the 12 outputs are legal.  secured = no Defense / Reflect when every opponent has 0 bullets."""
    p = players[me]
    b = p["bullets"]
    bc = max(1, sum(1 for q in players if q["alive"]) - 1)
    m = [True, True, b >= bc, p["has_reflect"]]
    m += [k < len(order) and b >= 1 for k in range(4)]
    m += [k < len(order) and b >= MG_COST for k in range(4)]
    if secured and all(players[o]["bullets"] == 0 for o in order):
        m[1] = m[3] = False
    return m


def nn_decode(idx, order):
    """Turn an output number back into an action and a target."""
    k = NN_ACT_KIND[idx]
    if k == "shoot":
        return {"action": "shoot", "target": order[idx - 4]}
    if k == "mg":
        return {"action": "mg", "target": order[idx - 8]}
    return {"action": k, "target": None}


def nn_mix(probs, mask, order):
    """List every legal output as (action, target id or None, probability)."""
    out = []
    for i, p in enumerate(probs):
        if mask[i]:
            d = nn_decode(i, order)
            out.append((d["action"], d["target"], float(p)))
    return out


class NNNet:
    """The small numpy network: hidden layers with ReLU, then the 12 action scores ."""

    def __init__(self, path):
        """Load the weights saved by the training."""
        d = np.load(path)
        hidden, i = [], 0
        while f"h{i}_W" in d:
            hidden.append((np.asarray(d[f"h{i}_W"], np.float32), np.asarray(d[f"h{i}_b"], np.float32)))
            i += 1
        self.hidden = hidden
        self.pi = (np.asarray(d["pi_W"], np.float32), np.asarray(d["pi_b"], np.float32))

    def forward(self, x):
        """Return the 12 action scores for one input vector."""
        h = np.asarray(x, np.float32)
        for W_, b_ in self.hidden:
            h = np.maximum(h @ W_ + b_, 0.0)
        return h @ self.pi[0] + self.pi[1]


def nn_masked_probs(lg, mask, temp=1.0):
    """Softmax over the legal outputs only."""
    z = np.where(mask, lg / temp, -1e9)
    z = z - z.max()
    e = np.exp(z) * mask
    return e / e.sum()


def nn_sample(probs, rng):
    """Draw one output number from the probabilities."""
    r, acc = rng.random(), 0.0
    for i, p in enumerate(probs):
        acc += p
        if r < acc and p > 0:
            return i
    return int(np.argmax(probs))


_NN = {"net": None, "error": None}


def nn_status():
    """Return None if the Neural mode can be used, otherwise the reason why not."""
    if _NN["net"] is not None:
        return None
    if np is None:
        return "Neural mode needs numpy:  pip install numpy"
    if not os.path.exists(NN_MODEL_PATH):
        return "Neural mode needs neural_network_bot/neural_v1.npz."
    return _NN["error"]


def get_nn():
    """Load the trained network on first use (it is never changed)."""
    if _NN["net"] is None and nn_status() is None:
        try:
            _NN["net"] = NNNet(NN_MODEL_PATH)
        except Exception as err:                       # a damaged file must not break the game
            _NN["error"] = f"Neural mode: could not load the network ({err})"
    return _NN["net"]


class NetBot:
    """A bot seat played by the trained network.  Same interface as ThinkingBot: choose() and observe().

    It has one strength (no difficulty) and keeps no memory between games.
    """

    def __init__(self, pid, rng=None):
        """Create the bot for seat pid."""
        self.pid = pid
        self.rng = rng or random.Random()
        self.tr = None
        self.last_probs = []
        self.last_mix = []          # [(action, target id or None, probability)] of the last choice (REPLAY)

    def choose(self, players, round_no=0):
        """Choose this bot's action for the round from the network's probabilities."""
        if self.tr is None:
            self.tr = NNTracker(len(players))
        human = next((p["id"] for p in players if p.get("human")), None)
        x, order = nn_encode(players, self.pid, self.tr, human)
        if not order:
            return {"action": "reload", "target": None}
        m = np.array(nn_legal_mask(players, self.pid, order, secured=True))
        p = nn_masked_probs(get_nn().forward(x), m)
        agg = {}
        for i, q in enumerate(p):
            if q > 0:
                agg[NN_ACT_KIND[i]] = agg.get(NN_ACT_KIND[i], 0.0) + float(q)
        self.last_probs = sorted(agg.items(), key=lambda t: -t[1])      # for the SHOW P panel
        self.last_mix = nn_mix(p, m, order)
        return nn_decode(nn_sample(p, self.rng), order)

    def observe(self, players_before, actions):
        """Add the finished round to the public history."""
        if self.tr is None:
            self.tr = NNTracker(len(players_before))
        self.tr.update(players_before, actions)


class NeuralStore(BotStore):
    """Game records of the Neural mode (my_games/neural_v1).

    Only game_records.jsonl is written.  The bot memory files in that folder are left
    exactly as they are; the network does not use them.
    """

    def __init__(self, data_dir=None):
        """Use the given folder, or my_games/neural_v1."""
        super().__init__(data_dir or NN_DATA_DIR)

    def add_game(self, rec):
        """Append one finished game to the records (nothing else is changed)."""
        os.makedirs(self.dir, exist_ok=True)
        with open(self.records_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


# ============================================================================
#  NEURAL MODE v2 - THE SECOND TRAINED NETWORK (neural_network_bot/neural_v2.npz)
# ============================================================================
# Copied from the training program of v2 (Tracker, _block, encode) with an nn2_ prefix, so the
# network sees exactly the 154 inputs it was trained on.  What is the same as v1 is reused from the
# section above: the opponent order, the legal-move mask, decode, the network class and the sampling (both
# training programs have the same functions).
NN2_MODEL_PATH = os.path.join(SCRIPT_DIR, "neural_network_bot", "neural_v2.npz")
NN2_DATA_DIR = os.path.join(SCRIPT_DIR, "my_games", "neural_v2")
NN2_RECORD_DIFFICULTY = "neural_v2"   # the name of this bot in the game records
NN2_RECENT_DECAY = 0.93               # recent moves: older rounds fade by this factor per round
NN2_STREAK_K = 5.0                    # Defense streak input s / (s + 5)
NN2_ROUND_K = 20.0                    # round input r / (r + 20)
NN2_PBLOCK = 29
NN2_OBS_DIM = 5 * NN2_PBLOCK + 9      # 154 inputs


class NN2Tracker(NNTracker):
    """The v1 public history plus each player's recent moves ."""

    def __init__(self, n):
        """Start an empty history for n players."""
        super().__init__(n)
        self.recent = [[0.0] * 6 for _ in range(n)]     # fading move counts (0.93 per round)

    def update(self, players_before, acts):
        """Add one finished round."""
        for pid, a in acts.items():
            rc = self.recent[pid]
            for i in range(6):
                rc[i] *= NN2_RECENT_DECAY
            rc[NN_KINDS.index(a["action"])] += 1.0
        super().update(players_before, acts)


def _nn2_block(p, tr, bc, human_pid, me):
    """The 29 inputs that describe one player."""
    b, pid = p["bullets"], p["id"]
    s = tr.streak[pid]
    f = [1.0, min(b, 12) / 12.0, float(b == 0), float(b >= 1), float(b >= bc), float(b >= MG_COST),
         float(p["has_reflect"]), s / (s + NN2_STREAK_K)]
    oh = [0.0] * 7
    oh[NN_LAST.index(tr.last[pid])] = 1.0
    f += oh
    a = max(1, tr.acted[pid])
    f += [c / a for c in tr.counts[pid]]                                    # whole-game move shares
    rs = sum(tr.recent[pid])
    f += [c / rs for c in tr.recent[pid]] if rs > 0 else [0.0] * 6         # recent move shares
    f.append(float(pid == human_pid))
    if pid == me:
        f.append(float(len(tr.hit_by[me]) > 0))          # somebody attacked me last round
    else:
        f.append(float(pid in tr.hit_by[me]))            # this opponent attacked me last round
    return f


def nn2_encode(players, me, tr, human_pid):
    """Turn the position into the v2 network's 154 inputs, from player `me`'s point of view."""
    n = len(players)
    alive = [p for p in players if p["alive"]]
    bc = max(1, len(alive) - 1)
    order = nn_opp_order(players, me)
    x = _nn2_block(players[me], tr, bc, human_pid, me)
    for k in range(4):
        x += _nn2_block(players[order[k]], tr, bc, human_pid, me) if k < len(order) else [0.0] * NN2_PBLOCK
    na = [0.0] * 4
    na[min(len(alive), 5) - 2] = 1.0
    x += na + [float(n == 2), float(n == 3), float(n >= 4), tr.round / (tr.round + NN2_ROUND_K), bc / 4.0]
    return x, order


_NN2 = {"net": None, "error": None}


def nn2_status():
    """Return None if the Neural v2 mode can be used, otherwise the reason why not."""
    if _NN2["net"] is not None:
        return None
    if np is None:
        return "Neural mode needs numpy:  pip install numpy"
    if not os.path.exists(NN2_MODEL_PATH):
        return "Neural v2 needs neural_network_bot/neural_v2.npz."
    return _NN2["error"]


def get_nn2():
    """Load the v2 network on first use (it is never changed)."""
    if _NN2["net"] is None and nn2_status() is None:
        try:
            net = NNNet(NN2_MODEL_PATH)
            if net.hidden[0][0].shape[0] != NN2_OBS_DIM or net.pi[0].shape[1] != len(NN_ACT_KIND):
                raise ValueError("not a v2 network (154 inputs, 12 outputs)")
            _NN2["net"] = net
        except Exception as err:                       # a damaged file must not break the game
            _NN2["error"] = f"Neural v2: could not load the network ({err})"
    return _NN2["net"]


class NetBot2:
    """A bot seat played by the v2 network.  Same interface as ThinkingBot: choose() and observe().

    It plays exactly as the tested bot in training (temperature 1, no Defense / Reflect when every
    opponent has 0 bullets, sampled from the probabilities) and keeps no memory between games.
    """

    def __init__(self, pid, rng=None):
        """Create the bot for seat pid."""
        self.pid = pid
        self.rng = rng or random.Random()
        self.tr = None
        self.last_probs = []
        self.last_mix = []          # [(action, target id or None, probability)] of the last choice (REPLAY)

    def choose(self, players, round_no=0):
        """Choose this bot's action for the round from the network's probabilities."""
        if self.tr is None:
            self.tr = NN2Tracker(len(players))
        human = next((p["id"] for p in players if p.get("human")), None)
        x, order = nn2_encode(players, self.pid, self.tr, human)
        if not order:
            return {"action": "reload", "target": None}
        m = np.array(nn_legal_mask(players, self.pid, order, secured=True))
        p = nn_masked_probs(get_nn2().forward(x), m)
        agg = {}
        for i, q in enumerate(p):
            if q > 0:
                agg[NN_ACT_KIND[i]] = agg.get(NN_ACT_KIND[i], 0.0) + float(q)
        self.last_probs = sorted(agg.items(), key=lambda t: -t[1])      # for the SHOW P panel
        self.last_mix = nn_mix(p, m, order)
        return nn_decode(nn_sample(p, self.rng), order)

    def observe(self, players_before, actions):
        """Add the finished round to the public history."""
        if self.tr is None:
            self.tr = NN2Tracker(len(players_before))
        self.tr.update(players_before, actions)


class CloneBot:
    """Play like the recorded human, for the trainer's practice games.

    It samples moves from a bot's model of the human and is used by 007-train-bot.py.
    """

    def __init__(self, pid, model, rng=None):
        """Create a copy of the human from a bot's model of them."""
        self.pid, self.model = pid, model
        self.rng = rng or random.Random()
        self.last, self.streak = None, 0

    def observe(self, players_before, actions):
        """Track this player's own last move and Defense streak."""
        a = actions.get(self.pid)
        if a:
            self.streak = self.streak + 1 if a["action"] == "defense" else 0
            self.last = a["action"]

    def choose(self, players, round_no=0):
        """Choose a move the way the recorded human tends to."""
        me = next(p for p in players if p["id"] == self.pid)
        acts = legal_actions(me, players)
        emp, n = self.model.dist(me["bullets"], acts, merge_bomb=False, last=self.last)
        p = dict(emp) if emp else {a: 1.0 for a in acts}
        s = sum(p.values())
        p = {a: w / s for a, w in p.items()}
        p, _ = apply_streak(p, self.streak, self.model, human_rest(acts, emp, n))
        a = acts[sample_index([p[x] for x in acts], self.rng)]
        tgt = None
        if a in ("shoot", "mg"):
            opps = [o for o in players if o["alive"] and o["id"] != self.pid]
            ws = [1.0 + 0.5 * o["bullets"] for o in opps]
            tgt = opps[sample_index([w / sum(ws) for w in ws], self.rng)]["id"]
        return {"action": a, "target": tgt}


# ============================================================================
#  SOLVER TOOL (--solve) AND THE SOLVED TABLE
# ============================================================================
def run_solve():
    """Re-solve the 2-player game and print the text to embed in this file."""
    t0 = time.time()
    V = compute_value_table(verbose=True)
    s = pack_table(V)
    print(f"solved {len(V)} states in {time.time() - t0:.1f}s, embedded string length {len(s)}")
    print(s)
    return 0


# Solved table: (b1,b2,r1,r2) -> value for player 1, produced by `--solve`.
_V2P_B64 = (
    "eNqF0nlM0wcUB/Bf75ueQGvpAW3pAa1TdDhkKkoYI+pUJDodYlGDmcfQ6TYmeIFjm06ZxyJRqch0GkSdGsYIinPoZIiTQu8CpRYK"
    "tpRC7+vXNVn238zeS755/33yXh4ALI/chwIAaO+29bjvuarGmkfhM9nTT82J5gXOvVOjwznDlQ7FpGjwK2Ot/YgtQ39KF//6z/Ff"
    "1FR105jXslrZ2tdhahja+zza4+nfoNz+5L8bSp2Py6StwANATqQz5l0JSP3VEUq4wJvpQYfsgaeu7pmFAaZ/zXSBc4eP4z3mkE8u"
    "87S4wNd3Jz6ekTtlY/ctPEelzTm0YTB/jPpKrhT3LVXJ+ideLHlxsd/Wd6JX1Evtr+qrZoQJRbO64jYhq6D9KAcMAASgAQIAlEhH"
    "KC8aitBDXYHWSElYEGjyZYfrg93egHtzcJn/omvzdIfP5Q44Muw/ujxT5VaGpdrebL2hPaw6aMjWcAYYygGtXPWWsunlqObeQBbr"
    "GXGCdZLUivHDu7E0pAPaDuTCEbHNLoDbYt52MBA2R2tBdzg91BabSaHf/NkRdXCVP9/jCzb64G6kc47v7Mz39l3WXOfUxK/GlZqF"
    "w2e0NzWEgXFDg/pz1SXlbb1BxeTWkDu5ckoW/gkykzCKGocXQLORjbDzEDaAglXEpOvg+lg6QH5kKXACPBIBQoRofXh+qM0nidQF"
    "VvmOzjwLnHaznc0TXFer7cFwndY7Uq+T63erZENnNUgtZqDT+FStTamgfsk7RLsVdw7dShzBGJBdsGJ0GQIPy4cMwFEwCuRh1Ajd"
    "F5PWgjdj6QU/DTcCEpAdKQugo3mhm4HVbnh4vbd/Rm5r8hROzjOf071jqdLXG6vVSaZyLU8vVNUONWh6Bbb4PalvJx4gP8AqKIX4"
    "TMxlBAr3AOWEd0EXoySIQ1AXACDKYFhISfQ7mDomnYrsiV21FmwPoiCSyPFQn6cIzPOzPCb7Aj9parfluH7d2FbDiaG9Gv9Ikc5r"
    "iFfnm2q074uLGZNiLBMa/wNhZYKCuBWfi74cR8DdQWEQbdgSdA9cDc1HlyPNUD9Qj2yHV0ACYB5CHZPSwqrY15REtvnWQRzBLb4D"
    "jrLQpunOsZ8MTeNHjZ+ZSrVkyxf6a4MOdaH5lu62NJdTICtNVjIGycuZNTQU+SN8LxVHCuP+QgeJOwl30AuQBwm7cWuRYdht3HXM"
    "fngzZDa2HdUIvQFeQFMQAKALCJEAsDFocmYA8z1dE9sG79gKhszmn3VYa4nxzHBQs2K0xXAyA5cOmXdNSkpuY1xLmUyqo1dRrcwi"
    "+ifUDuIZOjnBTDThixIKaFJCMVZBa6G8wj5DcalO0iV0PfwY+UrcVURvlEvswQLAjDcOAwCLpmpGEqaLzEYraHxsTxq5+uqh/l3b"
    "I9P5rH9aIX0o0ciU6euER/mHJV2i93hPuHdFu4TLuFh2ubAs9TnrD+aO1GrBaeYNxn7BRX4OozjxQ/5BXnbCKtqFlNbkx6TXcZXs"
    "ZhbwhvrXSZyzNf3RnHjZSFq60CpVSNaK6HxXWqlYIVAmn5bsFJXxLJwqcZ1wXzKafVLUnPotZ4rZIPxawGZ56R+kNvL49EVUKM/C"
    "/j9n39zJdO3catlLKVNUPHtF2jeS1YItUoEkKMzh+dKyxIOCimSdpFSE5bdxbOJK4YaUFhZFvCZ1F/feLKSokL8x6XfaUsESzpuc"
    "vwHcmmnq"
)

# ============================================================================
#  UI - everything below needs pygame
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

ACT_COLOR = {"reload": (120, 205, 255), "shoot": (255, 205, 70), "defense": (90, 225, 150),
             "bomb": (255, 150, 60), "reflect": (190, 125, 255), "mg": (255, 85, 95)}
ACT_NAME = {"reload": "RELOAD", "shoot": "SHOOT", "defense": "DEFENSE", "bomb": "BOMB",
            "reflect": "REFLECT", "mg": "MACHINE GUN"}
ACT_ORDER = ["reload", "shoot", "defense", "bomb", "reflect", "mg"]
ACT_KEY = {a: str(i + 1) for i, a in enumerate(ACT_ORDER)}      # keys 1 to 6, in the order of the buttons
AVATAR_COLORS = [(70, 175, 255), (255, 145, 70), (185, 115, 255), (70, 205, 195), (255, 105, 165)]

SHOTS_TAKEN = set()


class QuitGame(Exception):
    """Signal that the window was closed."""
    pass


class ReturnToMenu(Exception):
    """Signal that the player left the running match."""


class ReplayStop(Exception):
    """Signal that the player stopped a replay."""


MENU_BTN = pygame.Rect(W - 134, 56, 110, 32) if pygame else None


def speed():
    """Return the animation speed factor."""
    return 4.0 if OPTS.fast else 1.0


def snap(ctx, tag):
    """Save a screenshot of a key screen when testing with --shots."""
    if OPTS.shots and tag not in SHOTS_TAKEN:
        SHOTS_TAKEN.add(tag)
        os.makedirs(OPTS.shots, exist_ok=True)
        pygame.image.save(ctx.screen, os.path.join(OPTS.shots, f"{tag}.png"))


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


class Ctx:
    """Hold everything that the screens share."""
    def __init__(self, screen, fonts, clock):
        """Create the shared state for a new window."""
        self.screen, self.fonts, self.clock = screen, fonts, clock
        self.cfg = {}
        self.log = []
        self.insight = {}           # {bot id: [(action, probability), ...]} of the last round
        self.bot_names = {}         # {bot id: name} of the bots in the running match (empty in hot-seat / replay)
        self.show_p = False         # SHOW P / HIDE P button state
        self.pbtn_shown = False     # the SHOW P button was drawn this frame
        self.players = []
        self.t_game = 0.0
        self.in_match = False       # True while a match is running (shows the MENU button)
        self.btn_shown = False      # the MENU button was drawn this frame
        self.paused = 0.0           # seconds spent in the confirm dialog (not charged to the round timer)
        self.store = None           # BotStore: permanent bot memory + game records
        self.nn_store = None        # NeuralStore: records of the Neural mode (my_games/neural_v1)
        self.nn2_store = None       # NeuralStore: records of the Neural v2 mode (my_games/neural_v2)
        self.stats = BotStore.summary([])    # games played so far in the chosen mode (setup / game-over screens)
        self.stats_old = self.stats          # ... against the Easy / Normal / Hard bots
        self.stats_nn = self.stats           # ... against the neural network v1
        self.stats_nn2 = self.stats          # ... against the neural network v2
        self.last_mixes = None      # every bot's probabilities of every round of the last match (saved in the record)
        self.reveal_note = None     # extra line under the round result (sample game)
        self.replay_mix = None      # {bot id: [[action, target, p], ...]} of the round REPLAY is showing
        self.replaying = False      # True while a recorded game is replayed (Esc stops it)
        self.secret_rect = None     # clickable spot of the hidden line on the golden-rules page
        self.secret_found = False   # the hidden line is shown (each click on it shows / hides it again)
        self.view = None            # CampView: the campfire screens; None = the old dark screens
        self.friends = {}           # {seat: friend id} of the friends at the campfire (opening)


def _find_font(bold):
    """Find a font file on this computer."""
    wdir = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    names = (["segoeuib.ttf", "arialbd.ttf", "calibrib.ttf", "simhei.ttf"] if bold else
             ["segoeui.ttf", "arial.ttf", "calibri.ttf", "simhei.ttf"])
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
    return {"title": f(62, True), "big": f(40, True), "med": f(27, True), "body": f(22), "bodyb": f(22, True),
            "small": f(18), "tiny": f(15), "num": f(30, True)}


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
        pygame.draw.polygon(surf, color, [(px + r * 0.45, py - r * 0.05), (px - r * 0.1, py - r * 0.4),
                                          (px + r * 0.05, py + r * 0.35)])
        pygame.draw.rect(surf, color, (cx - r * 0.12, cy - r * 0.3, r * 0.24, r * 0.6), border_radius=2)
    elif kind in ("shoot", "mg"):
        n = 3 if kind == "mg" else 1
        for i in range(n):
            oy = cy + (i - (n - 1) / 2) * r * 0.62
            body = pygame.Rect(cx - r * 0.8, oy - r * 0.2, r * 1.0, r * 0.4)
            pygame.draw.rect(surf, color, body, border_radius=3)
            pygame.draw.polygon(surf, color, [(cx + r * 0.2, oy - r * 0.2), (cx + r * 0.85, oy),
                                              (cx + r * 0.2, oy + r * 0.2)])
            pygame.draw.line(surf, (20, 20, 40), (cx - r * 0.45, oy - r * 0.2), (cx - r * 0.45, oy + r * 0.2), 2)
    elif kind == "defense":
        pts = [(cx - r * 0.75, cy - r * 0.75), (cx + r * 0.75, cy - r * 0.75), (cx + r * 0.75, cy + r * 0.1),
               (cx, cy + r * 0.9), (cx - r * 0.75, cy + r * 0.1)]
        pygame.draw.polygon(surf, color, pts)
        pygame.draw.polygon(surf, (20, 20, 40), pts, 2)
        pygame.draw.line(surf, (20, 20, 40), (cx, cy - r * 0.6), (cx, cy + r * 0.6), 2)
    elif kind == "bomb":
        pygame.draw.circle(surf, color, (int(cx - r * 0.05), int(cy + r * 0.2)), int(r * 0.62))
        pygame.draw.line(surf, color, (cx + r * 0.3, cy - r * 0.3), (cx + r * 0.6, cy - r * 0.7), lw)
        for ang in (0, 1.2, 2.4, 3.6, 4.8):
            pygame.draw.line(surf, C_GOLD, (cx + r * 0.62, cy - r * 0.74),
                             (cx + r * 0.62 + r * 0.28 * math.cos(ang), cy - r * 0.74 + r * 0.28 * math.sin(ang)), 2)
    elif kind == "reflect":
        pygame.draw.line(surf, color, (cx + r * 0.35, cy - r * 0.85), (cx + r * 0.35, cy + r * 0.85), lw + 2)
        pygame.draw.line(surf, color, (cx - r * 0.85, cy - r * 0.7), (cx + r * 0.3, cy), lw)
        pygame.draw.line(surf, color, (cx + r * 0.3, cy), (cx - r * 0.7, cy + r * 0.65), lw)
        pygame.draw.polygon(surf, color, [(cx - r * 0.9, cy + r * 0.75), (cx - r * 0.35, cy + r * 0.7),
                                          (cx - r * 0.7, cy + r * 0.25)])


# ---------------------------------------------------------------------------
#  Table (players on screen)
# ---------------------------------------------------------------------------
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
        pos[p["id"]] = ((ARENA_X0 + ARENA_X1) / 2, 190) if k == 1 else \
            (ARENA_X0 + (ARENA_X1 - ARENA_X0) * (i + 0.5) / k, 190)
    pos[viewer_id] = ((ARENA_X0 + ARENA_X1) / 2, 430)      # a bit lower so its action icon does not cover the bots' bullet row
    return pos


def avatar_color(p):
    """Return the fixed colour of a player's seat."""
    return AVATAR_COLORS[p["id"] % len(AVATAR_COLORS)]


def draw_table(ctx, players, pos, *, alive_vis=None, bubbles=None, rings=None, tnow=0.0, shake=None,
               bullets_vis=None, number_badges=None, dim=False):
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
            draw_icon(s, "defense", int(x + 32), int(by + 9), 10, C_PURPLE if p["has_reflect"] else (75, 78, 100))   # Reflect still available?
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
    for i in range(0, H, 4):                     # subtle scanlines
        pygame.draw.line(s, (13, 15, 34), (0, i), (W, i))
    text(ctx, "med", f"ROUND {round_no}" if round_no else "", (24, 22), C_GOLD)
    if right_text:
        text(ctx, "small", right_text, (W - 24, 28), C_MUTED, "topright")
    if ctx.in_match:
        hot = MENU_BTN.collidepoint(pygame.mouse.get_pos())
        rrect(s, MENU_BTN, (70, 40, 60) if hot else C_PANEL, 10)
        text(ctx, "small", "< MENU", MENU_BTN.center, C_TEXT if hot else C_MUTED, "center")
        ctx.btn_shown = True


PROB_STRIP = pygame.Rect(16, 432, 380, 38) if pygame else None      # bottom of the left column: label + SHOW P / HIDE P
PROB_BTN = pygame.Rect(16 + 380 - 112, 436, 100, 30) if pygame else None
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
    for (line, col) in ctx.log[-40:]:
        for ln in wrap(ctx, "tiny", line, panel.w - 32)[:2]:
            lines.append((ln, col))
    max_lines = max(1, (panel.bottom - 12 - (panel.y + 42)) // 19)
    y = panel.y + 42
    for (ln, col) in lines[-max_lines:]:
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
                text(ctx, "tiny", f"{ACT_NAME.get(a, a)}  {p * 100:3.0f}%", (cx + 8, cy + 18 + j * 17), ACT_COLOR.get(a, C_TEXT))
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


# ---------------------------------------------------------------------------
#  Buttons
# ---------------------------------------------------------------------------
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
        text(ctx, "tiny", why if (why and not ok) else cost, (rr.centerx, rr.y + 128),
             C_MUTED if ok else C_RED, "midtop")
        kb = pygame.Rect(rr.x + 8, rr.y + 8, 24, 24)
        rrect(s, kb, (10, 12, 26), 6)
        text(ctx, "tiny", ACT_KEY[a], kb.center, c if ok else (70, 72, 92), "center")


# ---------------------------------------------------------------------------
#  Human turn
# ---------------------------------------------------------------------------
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
        text(ctx, "body", "The game is terminated and you return to the game selection screen.",
             (box.centerx, box.y + 80), C_MUTED, "midtop")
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
        if (e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and ctx.in_match and pshown
                and (PROB_CAMP if ctx.view else PROB_BTN).collidepoint(e.pos)):
            ctx.show_p = not ctx.show_p
            continue                               # swallow the click (must not skip the reveal)
        if (e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and ctx.in_match and shown
                and (MENU_CAMP if ctx.view else MENU_BTN).collidepoint(e.pos)):
            if confirm_menu(ctx):
                raise ReturnToMenu()
            continue                               # swallow the click that opened the dialog
        if ctx.replaying and e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
            raise ReplayStop()
        out.append(e)
    return out


TARGET_KEYS = "QWER"            # after Shoot or Machine Gun: the opponents from left to right (digits stay free: the same digit again takes the action back)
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
        _SCAN_TO_KEY = {pygame.KSCAN_ESCAPE: pygame.K_ESCAPE, pygame.KSCAN_SPACE: pygame.K_SPACE,
                        pygame.KSCAN_RETURN: pygame.K_RETURN, pygame.KSCAN_RIGHT: pygame.K_RIGHT}   # Space / Enter too (an IME can swallow them)
        for ch in "abcdefghijklmnopqrstuvwxyz123456789":
            _SCAN_TO_KEY[getattr(pygame, "KSCAN_" + ch.upper())] = getattr(pygame, "K_" + ch)
        for i in range(1, 10):
            _SCAN_TO_KEY[getattr(pygame, f"KSCAN_KP{i}")] = getattr(pygame, f"K_{i}")
    return _SCAN_TO_KEY.get(getattr(e, "scancode", None), 0)


def human_turn(ctx, me, players, round_no, hotseat=False):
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
    auto_stage = 0
    rng = random.Random()
    shown_target = False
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
                            if (ctx.view.on_player(p["id"], e.pos) if ctx.view else
                                    (e.pos[0] - px) ** 2 + (e.pos[1] - py) ** 2 <= (AV_R + 16) ** 2):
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
                elif pending and k == getattr(pygame, "K_" + ACT_KEY[pending]):      # the same key again: choose anew, the time runs on
                    pending = None
                elif pending:                            # no other action by mistake while a target is asked for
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
        if OPTS.autoplay:
            if auto_stage == 0 and el > 0.35 / speed():
                snap(ctx, "02_choosing")
                legal = legal_actions(me, players)
                wts = {"reload": 3, "defense": 1.5, "shoot": 2.5, "bomb": 1, "reflect": 0.6, "mg": 4}
                a = rng.choices(legal, [wts[x] for x in legal])[0]
                if a in ("shoot", "mg"):
                    pending, auto_stage = a, 1
                else:
                    return finish(a)
            elif auto_stage == 1 and el > 0.7 / speed():
                snap(ctx, "03_targeting_" + pending)
                return finish(pending, rng.choice(opps)["id"])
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
        text(ctx, "title", f"{max(0, math.ceil(left))}", (W // 2 + (random.randint(-shake, shake)), 50),
             C_RED if left < 3 else C_TEXT, "midtop", shadow=True)
        rings = {p["id"]: ACT_COLOR[pending] if pending == "mg" else C_BLUE for p in opps} if pending else None
        badges = {p["id"]: c for p, c in zip(opps, TARGET_KEYS)} if pending else None
        draw_table(ctx, players, pos, rings=rings, tnow=now, number_badges=badges)
        draw_log(ctx)
        if hotseat:
            text(ctx, "med", f"{me['name']}'s turn", (W // 2, 448), C_GOLD, "midtop")
        if pending:
            col = C_RED if pending == "mg" else C_BLUE
            text(ctx, "body", f"Pick a target for {ACT_NAME[pending]}: click a blinking player (or press {' '.join(TARGET_KEYS[:len(opps)])}).  {ACT_KEY[pending]} cancels.",
                 (745, 515), col, "midright")
        else:
            text(ctx, "body", "Choose your action  -  your choice is final once you click.",
                 (745, 515), C_MUTED, "midright")
        draw_buttons(ctx, me, players, hover=hover, selected=pending)
        pygame.display.flip()


def pass_screen(ctx, name, color):
    """Show the 'pass the device' screen between two players in Testing mode."""
    t0 = time.time()
    ctx.btn_shown = False                          # this screen has no MENU button
    while True:
        ctx.clock.tick(60)
        go = False
        for e in pump_events(ctx):
            if e.type == pygame.MOUSEBUTTONDOWN or (e.type == pygame.KEYDOWN and key_of(e) in (pygame.K_RETURN, pygame.K_SPACE)):
                go = True
        if OPTS.autoplay and time.time() - t0 > 0.2 / speed():
            go = True
        if go:
            return
        ctx.screen.fill(C_BG)
        glow(ctx.screen, (W // 2, H // 2 - 40), 220, color, 120)
        text(ctx, "med", "Pass the device to", (W // 2, 230), C_MUTED, "midtop")
        text(ctx, "title", name, (W // 2, 270), color, "midtop", shadow=True)
        text(ctx, "body", "Make sure the other players are not looking.  Click or press Enter when ready.",
             (W // 2, 400), C_TEXT, "midtop")
        pygame.display.flip()


# ---------------------------------------------------------------------------
#  Reveal animation
# ---------------------------------------------------------------------------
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
    for (kind, a, t) in outcome["events"]:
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
            sched.append({"k": "bullet", "t0": t0 + TR + 0.12, "dur": TR, "p0": pos[t], "p1": pos[a], "col": ACT_COLOR["reflect"]})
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
            for i in range(1, 6):                                   # trail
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
            pygame.draw.circle(s, (255, 255, 255), (int(it["p"][0]), int(it["p"][1])),
                               int(40 * (1 - f)) + 2, 3)
            glow(s, it["p"], 70, it["col"], int(150 * (1 - f)))
        elif k == "shield":
            rad = AV_R + 14 + 10 * f
            pygame.draw.circle(s, it["col"], (int(it["p"][0]), int(it["p"][1])), int(rad), 5)
            glow(s, it["p"], int(rad) + 20, it["col"], int(160 * (1 - f)))
        elif k == "ring":
            rad = 20 + 160 * ease_out(f)
            pygame.draw.circle(s, it["col"], (int(it["p"][0]), int(it["p"][1])), int(rad), max(2, int(8 * (1 - f))))


REPLAY_MSG_X = 1080                # REPLAY: centre of the result text and the "next round" line, right of "You"
REPLAY_Y, REPLAY_H = 542, 172      # REPLAY: the probability cards at the bottom of the screen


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
            item(ACT_NAME[a], total.get(a), x + (i % 2) * (w - 16) // 2, y + 25 + (i // 2) * 22, ACT_COLOR[a], did.get("action") == a)
        for i, a in enumerate(("shoot", "mg")):
            ay = y + 69 + i * 44
            item(ACT_NAME[a], total.get(a), x, ay, ACT_COLOR[a], False)
            parts = [(names[t], t, q) for _, t, q in sorted((e for e in mix if e[0] == a), key=lambda e: e[1])]
            space, step = "  ", 12
            need = sum(ctx.fonts["tiny"].size(f"{nm}  {q * 100:.1f}%")[0] + 12 for nm, _, q in parts)
            if need > w - 24:                      # four targets: "Bot 3" is written "B3" so that all fit
                parts = [(nm.replace("Bot ", "B"), t, q) for nm, t, q in parts]
                space, step = " ", 8
            ax = x + 6
            for nm, t, q in parts:
                ax += item(nm, q, ax, ay + 22, avatar_color({"id": t}), did.get("action") == a and did.get("target") == t, space) + step


SHOW_TIME = 2.0                 # campfire screens: seconds for the choices, the shots and what they did
FAST_TIMER = 2                  # Fast mode: seconds for every choice
CLAP_FASTER, SHOW_FASTER = 2, 2      # Fast mode: the claps, and a round in which nobody is out (then there are no reactions and no LOOK_TIME)
LOOK_TIME = 2.5                 # ... and then to look at the result before the next round, whether somebody is out or not


def fast_mode(ctx):
    """True in a match with the timer of Fast mode; REPLAY always has the normal speed."""
    return ctx.cfg.get("timer") == FAST_TIMER and not ctx.replaying


def look_time(ctx, outcome):
    """Seconds between the result of a round and the next round (REPLAY waits for a key instead)."""
    if fast_mode(ctx) and not outcome["deaths"]:
        return 0.0
    return LOOK_TIME if ctx.view and not ctx.replaying else 0.9


def play_reveal(ctx, players_before, outcome, viewer_id, wait_click):
    """Animate the result of one round.

    It shows everybody's action, the shots and their results, then the result banner.  Space or Enter
    jumps to the end; with wait_click it then waits for one more press.  On the campfire screens the
    choices then stay for look_time() seconds.  Fast mode: claps twice as fast; when nobody is out the
    whole round is twice as fast and the next one starts at once, otherwise it is shown as usual.
    """
    pos = layout(players_before, viewer_id, ctx.view)
    acts = outcome["actions"]
    names = {p["id"]: p["name"] for p in players_before}
    sched, death, end = build_schedule(pos, acts, outcome, bool(ctx.view))
    after = {p["id"]: p for p in outcome["players"]}
    lines = describe_events(players_before, outcome)
    t_real0 = time.time()
    banner_t = SHOW_TIME if ctx.view else end + 0.15
    total = banner_t + look_time(ctx, outcome)
    fast = fast_mode(ctx)
    hasty = fast and not outcome["deaths"]               # only the choices, no reactions, no result to look at
    if ctx.view:
        calm = ctx.cfg.get("timer") == FAST_TIMER and not outcome["deaths"]      # nobody reacts, in the REPLAY of such a round neither
        ctx.view.plan(ctx.round_no, players_before, outcome, sched, death, banner_t + (0.0 if calm else LOOK_TIME), calm)
    lead = ctx.view.lead if ctx.view else 0.0            # the two claps come before the choices: t starts below 0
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
        t = moment((time.time() - t_real0) * speed())
        for e in pump_events(ctx):
            if e.type == pygame.KEYDOWN and key_of(e) in (pygame.K_SPACE, pygame.K_RETURN):
                skip = True
            if e.type == pygame.MOUSEBUTTONDOWN and t > banner_t:
                skip = True
        if skip and t < total:
            # campfire: the first press goes to the result of the round, the next one goes on (as the hint says)
            goal = banner_t if ctx.view and not ctx.replaying and t < banner_t else total
            t_real0 -= (seconds(goal) - seconds(t)) / speed()
            t = goal
            skip = False
        if t >= banner_t and not logged:
            ctx.log = ctx.log + [(f"-- Round {ctx.round_no} --", C_GOLD)] + lines
            logged = True
            if ctx.view:
                ctx.view.last = (ctx.round_no, tuple((pid, a["action"], a.get("target")) for pid, a in acts.items()),
                                 tuple(tuple(ev) for ev in outcome["events"]), tuple(outcome["deaths"]))
        alive_vis = {pid: (death.get(pid, 99) > t and players_before[i]["alive"])
                     for i, pid in enumerate(p["id"] for p in players_before)}
        bubbles = {}
        for pid, a in acts.items():
            sc = ease_out(t / 0.5)
            tn = names[a["target"]] if a.get("target") is not None else ""
            bubbles[pid] = (a["action"], tn, sc)
        bullets_vis = {pid: (after[pid]["bullets"] if t >= 0.9 else
                             next(p for p in players_before if p["id"] == pid)["bullets"]) for pid in after}
        shake = {pid: 6 for pid, dt in death.items() if 0 <= dt - t < 0.3}
        if ctx.view:
            ctx.view.again = lambda args=(ctx, players_before, acts, alive_vis, bullets_vis, shake, sched, t, outcome["deaths"],
                                          t - banner_t if t >= banner_t and not hasty else None): ctx.view.reveal(*args)
            ctx.view.again()
            ctx.view.show(ctx.screen)
            if 0.7 < t < 1.4:
                snap(ctx, "04_reveal_actions")
            elif t > 1.05 + 0.45 + 0.07:
                snap(ctx, "05_reveal_impact")
            if t >= total:
                return
            continue
        draw_header(ctx, ctx.round_no, ctx.cfg["label"])
        draw_table(ctx, players_before, pos, alive_vis=alive_vis, bubbles=bubbles, tnow=t,
                   shake=shake, bullets_vis=bullets_vis)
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
            else:                                  # REPLAY: beside "You", above the probabilities
                rows = wrap(ctx, "med", msg, 330)
                for i, ln in enumerate(rows):
                    text(ctx, "med", ln, (REPLAY_MSG_X, 436 - 34 * (len(rows) - 1 - i)), col, "center", shadow=True, alpha=a)
        if t < 1.4:
            snap_tag = "04_reveal_actions" if t > 0.7 else None
            if snap_tag:
                pygame.display.flip()
                snap(ctx, snap_tag)
        elif t > 1.05 + 0.45 + 0.07:
            pygame.display.flip()
            snap(ctx, "05_reveal_impact")
        if t >= total:
            if wait_click:
                text(ctx, "body", "Click or press Space to continue", (W // 2, 640), C_GOLD, "midtop")
                pygame.display.flip()
                if OPTS.autoplay and t > total + 0.2:
                    return
                for e in pump_events(ctx):
                    if e.type == pygame.MOUSEBUTTONDOWN or (e.type == pygame.KEYDOWN and key_of(e) in (pygame.K_SPACE, pygame.K_RETURN)):
                        return
                continue
            return
        pygame.display.flip()


# ---------------------------------------------------------------------------
#  Match loop
# ---------------------------------------------------------------------------
def run_match(ctx):
    """Play one whole match and return its result and history.

    It creates the bots with their saved memory (in Neural mode: network bots, no memory).  Every round
    the bots choose, the human(s) choose, the round is resolved and animated, and the bots observe the
    result.  It returns (players, rounds, action history).
    """
    cfg = ctx.cfg
    n = cfg["opponents"] + 1
    hot = cfg["hotseat"]
    players = []
    for i in range(n):
        if hot:
            players.append(make_player(i, f"Player {i + 1}", True))
        else:
            players.append(make_player(i, ctx.view.names[i] if ctx.view else "You" if i == 0 else f"Bot {i}", i == 0))
    if ctx.view:
        ctx.view.last = None
        ctx.view.luck = random.Random().random()         # another match, other reactions
    bots = {}
    if not hot:
        rng_seed = OPTS.seed
        for p in players[1:]:
            if cfg["difficulty"] == "neural":                     # every seat played by the trained network
                bots[p["id"]] = NetBot(p["id"], random.Random(None if rng_seed is None else rng_seed + p["id"]))
                continue
            if cfg["difficulty"] == "neural2":                    # every seat played by the v2 network
                bots[p["id"]] = NetBot2(p["id"], random.Random(None if rng_seed is None else rng_seed + p["id"]))
                continue
            bots[p["id"]] = ThinkingBot(p["id"], cfg["difficulty"],
                                        random.Random(None if rng_seed is None else rng_seed + p["id"]),
                                        samples=None if n <= 3 else max(60, ThinkingBot.LEVELS[cfg["difficulty"]]["samples"] * 3 // 4),
                                        state=ctx.store.load(p["id"]))     # this bot's permanent memory (my_games/old_bot/botN_memory.json)
    ctx.log = [("Everyone starts with 0 bullets and one Reflect charge.", C_MUTED),
               ("Reload is risky: anyone who attacks you kills you.", C_MUTED)]
    ctx.insight = {}
    ctx.bot_names = {pid: players[pid]["name"] for pid in bots}      # drives the SHOW P / HIDE P panel
    round_no = 1
    history = []                                   # every round's actions, for the game record / replay
    mixes = []                                     # every bot's probabilities each round, for REPLAY
    ctx.in_match = True
    while len(alive_players(players)) > 1:
        ctx.round_no = round_no
        public = [dict(p) for p in players]
        actions = {pid: b.choose(public, round_no) for pid, b in bots.items() if players[pid]["alive"]}
        if bots:
            ctx.next_insight = {pid: list(b.last_probs) for pid, b in bots.items() if pid in actions}
            mixes.append({str(pid): [[a, t, round(p, 4)] for a, t, p in b.last_mix] for pid, b in bots.items() if pid in actions})
        for h in [p for p in players if p["alive"] and p["human"]]:
            if hot:
                pass_screen(ctx, h["name"], avatar_color(h))
            actions[h["id"]] = human_turn(ctx, h, players, round_no, hotseat=hot)
        outcome = resolve_round(players, actions)
        history.append(outcome["actions"])
        play_reveal(ctx, players, outcome, 0 if not hot else min(p["id"] for p in players if p["alive"]), hot)
        if bots:
            ctx.insight = ctx.next_insight
        for b in bots.values():
            b.observe(public, outcome["actions"])
        players = outcome["players"]
        round_no += 1
    ctx.in_match = False
    ctx.bot_names = {}
    ctx.last_mixes = mixes if bots else None
    return players, round_no - 1, history


def _wait_next(ctx):
    """Wait for one key press or click at the end of a replayed round."""
    if ctx.view:
        pass                                       # the scene is drawn again in every frame below
    elif ctx.replay_mix is None:
        text(ctx, "body", "Click or press Space for the next round", (W // 2, 640), C_GOLD, "midtop")
    else:                                          # the probabilities use the bottom of the screen
        text(ctx, "small", "Click or press Space for the next round", (REPLAY_MSG_X, 462), C_GOLD, "midtop")
    t0 = time.time()
    while True:
        ctx.clock.tick(60)
        if ctx.view:
            ctx.view.again()
            ctx.view.show(ctx.screen)
        else:
            pygame.display.flip()
        if OPTS.autoplay and time.time() - t0 > 0.2:
            return
        for e in pump_events(ctx):
            if e.type == pygame.MOUSEBUTTONDOWN or (e.type == pygame.KEYDOWN and key_of(e) in (pygame.K_SPACE, pygame.K_RETURN)):
                return


def replay_game(ctx, rec):
    """Replay a recorded game round by round.

    A press during the animation goes straight to the next round; after the animation the round waits
    for one press.  Esc stops the replay.
    """
    n = rec["n"]
    players = [make_player(i, ctx.view.names[i] if ctx.view else "You" if i == 0 else f"Bot {i}", i == 0) for i in range(n)]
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
            full = ((SHOW_TIME + ctx.view.lead if ctx.view else end + 0.15) + 0.9) / speed()      # how long play_reveal runs if nobody presses anything
            t0 = time.time()
            play_reveal(ctx, players, outcome, 0, False)   # False = return at the end / right after a press
            if time.time() - t0 >= full - 0.05:            # watched to the end (no press yet): wait for one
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
    return (f"Games played: {stats['games']}   |   you won {stats['wins']}   "
            f"bots won {stats['losses']}   draws {stats['draws']}")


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
        if not ctx.cfg["hotseat"] and not w["human"]:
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
    answered = None                                      # when the player said yes to "Shall we restart?"
    while True:
        ctx.clock.tick(60)
        t = time.time() - t0
        if answered is not None and t - answered >= (LATE_TIMES[1] if late else READY_ANSWER) / speed():
            return "again"
        if sample and t >= SAMPLE_WIN_SECONDS:
            return "menu"
        ready = not late or t >= ctx.view.asks_at(players) + LATE_BUTTONS      # the player shall read the question first
        for e in pump_events(ctx):
            if not ready:
                continue
            if sample:
                if t > 0.6 and e.type in (pygame.MOUSEBUTTONDOWN, pygame.KEYDOWN):
                    return "menu"
                continue
            if (ctx.view and answered is None and not late and e.type == pygame.MOUSEBUTTONDOWN and e.button == 1
                    and ctx.view.sample_rect().collidepoint(e.pos)):
                sample_game(ctx)
                continue
            again = (e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and btn_again.collidepoint(e.pos)
                     or e.type == pygame.KEYDOWN and key_of(e) == pygame.K_RETURN)
            if ctx.view and (again or answered is not None):
                if answered is None:                     # say yes first, then start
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
        if OPTS.autoplay and ready and t > 0.8 / speed():
            if not ctx.view:
                return "again"
            if answered is None:
                answered = t
                ctx.view.answer(t, late)
        if ctx.view:
            ctx.view.over(ctx, players, rounds, rec, [] if sample or not ready else [
                ("Continue", "Enter", PEN["green"], btn_again), ("Menu", None, PEN["blue"], btn_menu), ("Quit", None, PEN["red"], btn_quit)] if late else [b for b in (
                ("Replay", "R", PEN["purple"], btn_replay), ("Again", "Enter", PEN["green"], btn_again),
                ("Menu", None, PEN["blue"], btn_menu), ("Quit", None, PEN["red"], btn_quit)) if rec or b[0] != "Replay"], t, late)
            ctx.view.show(ctx.screen)
            if t > 0.7:
                snap(ctx, "06_game_over")
            continue
        draw_header(ctx, 0, ctx.cfg["label"])
        text(ctx, "med", "MATCH OVER", (24, 22), C_GOLD)
        draw_table(ctx, players, pos, tnow=t)
        sc = ease_out(t / 0.6)
        glow(ctx.screen, (W // 2, 380), int(240 * sc) + 10, col, 70)
        text(ctx, "title", msg, (W // 2, 380), col, "center", shadow=True, alpha=int(255 * sc))
        text(ctx, "body", f"Match lasted {rounds} round{'s' if rounds != 1 else ''}.", (W // 2, 450), C_MUTED, "center")
        if not ctx.cfg["hotseat"] and not sample:
            text(ctx, "small", f"Saved as game #{rec['id']} - the bots have learned from it." if rec else
                 "This game could not be saved.", (W // 2, 482), C_MUTED, "center")
            text(ctx, "small", stats_line(ctx.stats), (W // 2, 510), C_GOLD, "center")
        for r, label, c, show in ((btn_replay, "REPLAY (R)", C_PURPLE, bool(rec)), (btn_again, "AGAIN", C_GREEN, True),
                                  (btn_menu, "MENU", C_BLUE, True), (btn_quit, "QUIT", C_RED, True)):
            if not show or sample:
                continue
            rrect(ctx.screen, r, (28, 33, 68), 16)
            rrect(ctx.screen, r, c, 16, 3)
            text(ctx, "med", label, r.center, c, "center")
        pygame.display.flip()
        snap(ctx, "06_game_over")


# ---------------------------------------------------------------------------
#  Tutorial and menu
# ---------------------------------------------------------------------------
TUTORIAL = [                                    # (title, lines): page 1 = title page, page 2 = Instruction
    ("007", ["Multi-round simultaneous decision games, see who's the last to survive."]),
    ("Instruction", None),
]

# page 2: (action, description) in two columns, left column top to bottom, then the right column
INSTRUCTION_COLS = [
    [("reload", "+1 bullet, defenseless"),
     ("defense", "free, defend bullets"),
     ("reflect", "only once, reflect bullets & kill attacker")],
    [("shoot", "-1 bullet, attack another player"),
     ("bomb", "-(living players - 1) bullets, shoot everyone else"),
     ("mg", "-10 bullets, neglect defense and reflect")],
]

# Hover demo on the Instruction page: a tiny looping round played by the real rules engine and the real
# round animation.  (bullets per player, {player: (action, target)}, caption)
DEMO_SCENES = {
    "reload": ([0, 1], {0: ("reload", None), 1: ("defense", None)}, "Reload: +1 bullet, but any attack would kill you"),
    "shoot": ([1, 0], {0: ("shoot", 1), 1: ("reload", None)}, "Hit!  Shoot beats Reload"),
    "defense": ([0, 1], {0: ("defense", None), 1: ("shoot", 0)}, "Blocked!  Defense beats Shoot"),
    "bomb": ([2, 0, 0], {0: ("bomb", None), 1: ("reload", None), 2: ("reload", None)}, "Bomb hits everyone else at once"),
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
    t = t % (end + 1.3)                                  # loop: the round, then a short pause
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
        if t >= 0.15:                                    # action bubble beside the player
            k = out["actions"][p["id"]]["action"]
            bx = x + (r + 34) * (1 if p["id"] == 0 else -1)
            draw_icon(ctx.screen, k, int(bx), int(y), 13, ACT_COLOR[k])
    draw_sched(ctx, sched, t)
    if t >= end - 0.2:
        text(ctx, "body", DEMO_SCENES[a][2], (panel.centerx, panel.bottom - 36), C_GOLD, "midtop")


ACTION_HELP = {
    "reload": "+1 bullet. You are defenseless while reloading.",
    "shoot": "1 bullet. Hit one chosen player.",
    "defense": "Free, unlimited. Blocks Shoot and Bomb. Useless against MG.",
    "bomb": "(living players - 1) bullets. Shoots everyone else at once.",
    "reflect": "Once per game. Survive Shoot/Bomb, kill the attackers.",
    "mg": "10 bullets. Unstoppable. MG vs MG: both die.",
}


# ---------------------------------------------------------------------------
#  Title page background: docs/classic/forest_bg.png (pine forest at night, white tree contours).
#  Optional: if the file is missing, the title page uses the plain background.
# ---------------------------------------------------------------------------
FOREST_FILE = os.path.join(SCRIPT_DIR, "docs", "classic", "forest_bg.png")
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


# Sample game: a fixed 1 vs 4 game.  One entry per round: every player's (action, target), what to tell the
# player, an extra line for the result (or None).  Seat 0 is the player, who can only make the shown move.
SAMPLE_ROUNDS = [
    ({0: ("reload", None), 1: ("reload", None), 2: ("reload", None), 3: ("reload", None), 4: ("reload", None)},
     "Click here or press [1] to gain one bullet", None),
    ({0: ("defense", None), 1: ("shoot", 0), 2: ("reload", None), 3: ("shoot", 1), 4: ("defense", None)},
     "Click here or press [3] to defend", None),
    ({0: ("reload", None), 2: ("reload", None), 3: ("reflect", None), 4: ("shoot", 3)},
     "Click here or press [1] to gain one bullet", None),
    ({0: ("shoot", 2), 2: ("bomb", None), 3: ("reload", None)},
     "Click here or press [2] to shoot", "You and Bot 2: bullets cancelled"),
    ({0: ("reflect", None), 2: ("shoot", 0)},
     "Click here or press [5] to reflect", None),
]
SAMPLE_TARGET_HINT = "Click here to confirm your target"
SAMPLE_WIN_SECONDS = 3.0
SAMPLE_WORDS = "Sample game? Click here"      # the paper beside the player
START_WORDS = "Click here or press [Space] to start"
SAMPLE_FADE = 0.3                # seconds from the campfire to the sample game and back


def spotlight(ctx, center, radius):
    """Turn the drawn frame grey except for a circle that keeps its normal brightness."""
    s = ctx.screen
    frame = s.copy()
    if hasattr(pygame.transform, "grayscale"):                # pygame 2.1.4 or newer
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
    d = -1 if down else 1                                     # the arrow's tail is above (-1) or below (+1) its tip
    x, y = tip[0], tip[1] + d * int(4 + 4 * math.sin(t * 5))
    pygame.draw.line(s, (255, 255, 255), (x, y + d * 14), (x, y + d * 50), 7)
    pygame.draw.polygon(s, (255, 255, 255), [(x, y), (x - 14, y + d * 20), (x + 14, y + d * 20)])
    right = not down or not 400 < x < 830                     # text on the side that does not cover "You"
    rows = wrap(ctx, "med", hint, (W - x if right else x) - 50)
    for i, ln in enumerate(rows):
        text(ctx, "med", ln, (x + (28 if right else -28), tip[1] + (32 if not down else -7) + (i - (0 if not down else len(rows) - 1)) * 34),
             (255, 255, 255), "midleft" if right else "midright", shadow=True)


def sample_turn(ctx, players, round_no, action, target, hint):
    """Wait until the player makes the one move the sample game asks for.  The timer stands at 10."""
    me = players[0]
    view = ctx.view
    pos = layout(players, 0, view)
    btn = (view or sys.modules[__name__]).button_rects()[action]
    picking = False                                           # True = the action is chosen, now the target
    t0 = time.time()
    while True:
        ctx.clock.tick(60)
        now = time.time()
        for e in pump_events(ctx):
            click = e.pos if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 else None
            key = key_of(e) if e.type == pygame.KEYDOWN else None
            if picking:
                x, y = pos[target]
                if (click and (view.on_player(target, click) if view else (click[0] - x) ** 2 + (click[1] - y) ** 2 <= (AV_R + 16) ** 2)) or key == getattr(pygame, "K_" + TARGET_KEYS[0].lower()):
                    return
            elif (click and btn.collidepoint(click)) or key == getattr(pygame, "K_" + ACT_KEY[action]):
                if target is None:
                    return
                picking, t0 = True, now
        if view:                                              # the campfire: the clock stands still until the right move is made
            limit = ctx.cfg["timer"]
            view.choose(ctx, me, players, round_no, limit, limit, None, action if picking else None, [players[target]] if picking else [])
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
        draw_table(ctx, players, pos, rings={target: C_BLUE} if picking else None, tnow=now,
                   number_badges={target: TARGET_KEYS[0]} if picking else None)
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
    import casting                                            # a module of the folder opening/
    seats = [s for s in casting.library()["seats"]["5"]]
    here = {("S2" if slot == "S3" else slot): m["id"] for slot, m in view.cast.members.items()}
    free = [p["id"] for p in casting.library()["people"] if p["id"] not in here.values()]
    view.dice.shuffle(free)
    trip = view.trip
    trip.cast = casting.Cast(trip.seats, 5, view.dice.randrange(2 ** 30), friends=[here.get(s) or free.pop() for s in seats])
    trip.strip = view.base_strip
    new = CampView(view.op, type("Seated", (), {"trip": trip, "u": 10.8 + time.time() - view.t0}))
    new.sample, new.clear_at = True, time.time() + SAMPLE_FADE
    return new


def fade_out(ctx):
    """The campfire gets dark for a moment."""
    view, last, t0 = ctx.view, ctx.view.s.copy(), time.time()
    while (q := (time.time() - t0) / SAMPLE_FADE) < 1:
        ctx.clock.tick(60)
        view.s.blit(last, (0, 0))
        view.op.put(view.s, view.op.solid((640, 360), view.op.NAVY), 0, 0, q)
        view.show(ctx.screen)


def sample_game(ctx):
    """Play the scripted teaching game.  Nothing is recorded and no bot learns from it.

    The real rules engine and the real round animation are used; only the moves are fixed.  < MENU leaves it.
    """
    old_cfg, old_log, old_view, old_round = ctx.cfg, ctx.log, ctx.view, getattr(ctx, "round_no", 0)
    old_stats, old_names, old_insight = ctx.stats, ctx.bot_names, ctx.insight
    ctx.cfg = {"label": "SAMPLE GAME  |  1 vs 4 Bots  |  Space = skip", "timer": 10, "hotseat": False, "opponents": 4, "difficulty": "easy"}
    if old_view:
        fade_out(ctx)
        ctx.view = sample_view(old_view)
    ctx.log = [("Everyone starts with 0 bullets and one Reflect charge.", C_MUTED),
               ("Reload is risky: anyone who attacks you kills you.", C_MUTED)]
    ctx.insight, ctx.bot_names = {}, {}
    players = [make_player(i, ctx.view.names[i] if ctx.view else "You" if i == 0 else f"Bot {i}", i == 0) for i in range(5)]
    ctx.in_match = True
    try:
        for round_no, (moves, hint, note) in enumerate(SAMPLE_ROUNDS, 1):
            ctx.round_no = round_no
            sample_turn(ctx, players, round_no, moves[0][0], moves[0][1], hint)
            outcome = resolve_round(players, {i: {"action": a, "target": t} for i, (a, t) in moves.items()})
            ctx.reveal_note = note
            play_reveal(ctx, players, outcome, 0, False)
            players = outcome["players"]
        ctx.in_match = False
        game_over(ctx, players, len(SAMPLE_ROUNDS), sample=True)
    except ReturnToMenu:
        pass
    finally:
        ctx.in_match, ctx.reveal_note, ctx.cfg, ctx.log, ctx.round_no = False, None, old_cfg, old_log if old_view else [], old_round
        ctx.stats, ctx.bot_names, ctx.insight = old_stats, old_names, old_insight
        if old_view:                                          # back to the friends who were here before
            fade_out(ctx)
            old_view.trip.cast, old_view.trip.strip = old_view.cast, old_view._strip
            old_view.clear_at = time.time() + SAMPLE_FADE
            ctx.view = old_view


def tutorial(ctx):
    """Show the two introduction pages."""
    page = 0
    btn_next = pygame.Rect(W // 2 + 20, H - 100, 260, 64)
    btn_back = pygame.Rect(W // 2 - 280, H - 100, 260, 64)
    btn_skip = pygame.Rect(W - 170, 20, 150, 44)      # title page only
    btn_sample = pygame.Rect(btn_next.x, btn_next.y - 54, btn_next.w, 46)      # Instruction page only, above Next
    t0 = time.time()
    last = time.time()
    demo_a, demo_t0 = None, 0.0                       # hover demo on the Instruction page
    while True:
        ctx.clock.tick(60)
        for e in pump_events(ctx):
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                if page == 0 and btn_skip.collidepoint(e.pos):
                    return
                if TUTORIAL[page][0] == "Instruction" and btn_sample.collidepoint(e.pos):
                    sample_game(ctx)
                    return                          # on to the game setup screen
                if TUTORIAL[page][0] == "Instruction" and ctx.secret_rect and ctx.secret_rect.collidepoint(e.pos):
                    ctx.secret_found = not ctx.secret_found          # click again to hide it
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
        if OPTS.autoplay and time.time() - last > 0.25 / speed():
            last = time.time()
            snap(ctx, f"00_tutorial_{page}")
            if page == len(TUTORIAL) - 1:
                return
            page += 1
        title, lines = TUTORIAL[page]
        bg = forest_bg() if page == 0 else None
        if bg is not None:
            ctx.screen.blit(bg, (0, 0))                  # forest behind the title page
        else:
            ctx.screen.fill(C_BG)
        text(ctx, "title" if page == 0 else "big", title, (W // 2, 18 if page else 80), C_GOLD, "midtop", shadow=True)
        if page:                                     # subtitle of the Instruction page
            text(ctx, "body", "Put your mouse on each action to see the animation", (W // 2, 76), C_MUTED, "midtop")
        ctx.secret_rect = None
        if lines:                                    # page 1: tagline + one sentence
            text(ctx, "big", "How's your luck? Wanna Gamble?", (W // 2, 220), C_RED, "midtop", shadow=True)
            y = 310
            for ln in lines:
                for wl in wrap(ctx, "body", ln, 980):
                    text(ctx, "body", wl, (W // 2, y), C_TEXT, "midtop", shadow=True)
                    y += 32
        else:                                        # page 2: the 6 actions, key in front of every name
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
            ctx.secret_rect = pygame.Rect(W // 2 - 300, 524, 600, 36)     # hidden note: a click shows / hides it
            text(ctx, "body", "Press here ->", (W // 2 - 150, 528), C_MUTED, "topright")   # points at the hidden note
            if ctx.secret_found:
                text(ctx, "body", "Machine gun vs. Shoot: TIE!", (W // 2, 528), C_GOLD, "midtop")
            mx, my = pygame.mouse.get_pos()                # hover demo: the card under the mouse
            hov = next((a for a, r in cards.items() if r.collidepoint(mx, my)), None)
            if hov != demo_a:
                demo_a, demo_t0 = hov, time.time()
            if demo_a:
                r = cards[demo_a]
                panel = pygame.Rect(0, 0, 520, 250)
                panel.top = min(max(r.y - 20, 100), btn_sample.y - 10 - 250)
                panel.left = 50 + 600 + 30 if r.x < W // 2 else 50 + 30   # over the other column
                draw_action_demo(ctx, demo_a, panel, time.time() - demo_t0)
        if page == 0:
            text(ctx, "tiny", f"{page + 1} / {len(TUTORIAL)}", (W // 2, H - 24), C_MUTED, "midtop")
        for r, label, c, show in ((btn_next, "Instruction" if page == 0 else "Next", C_GOLD, True),
                                  (btn_back, "BACK", C_BLUE, page > 0), (btn_skip, "SKIP", C_MUTED, page == 0),
                                  (btn_sample, "Sample game", C_GREEN, page > 0)):
            if not show:
                continue
            rrect(ctx.screen, r, (28, 33, 68), 16)
            rrect(ctx.screen, r, c, 16, 3)
            text(ctx, "med", label, r.center, c, "center")
        pygame.display.flip()


def menu(ctx, cfg):
    """Show the game setup screen and return the chosen settings."""
    cfg["opponents"] = 4                              # Game Setup always opens on 1 vs 4 Bots
    cards = [(1, "1 vs 1 Bot", "1H1B - a duel against the solved-game bot"),
             (2, "1 vs 2 Bots", "1H2B - three-way survival"),
             (4, "1 vs 4 Bots", "1H4B - five-player free-for-all")]
    card_rects = [pygame.Rect(70 + i * 380, 130, 360, 150) for i in range(3)]
    diffs = ["easy", "normal", "hard", "neural", "neural2"]
    diff_rects = [pygame.Rect(70 + i * 126, 360, 116, 54) for i in range(5)]
    timers = [3, 5, 10, FAST_TIMER]
    timer_rects = [pygame.Rect(720 + i * 130, 360, 110, 54) for i in range(4)]
    hot_rect = pygame.Rect(70, 480, 230, 56)          # Testing mode button; its colour shows ON (red) / OFF
    start_rect = pygame.Rect(W // 2 - 140, 600, 280, 76)
    help_rect = pygame.Rect(70, 610, 200, 56)
    diff_desc = {"easy": "More randomness.",
                 "normal": "Plays near-optimal and slowly learns your habits.",
                 "hard": "Near-optimal and exploits habits.",
                 "neural": "Neural network v1 (trained 2026-11-13). It does not learn from new games.",
                 "neural2": "Neural network v2 (trained 2026-12-19), also uses the machine gun. "
                            "It does not learn from new games."}
    get_nn()
    get_nn2()
    errs = {"neural": nn_status(), "neural2": nn2_status()}   # None = that NEURAL button can be used
    if errs.get(cfg["difficulty"]):
        cfg["difficulty"] = "normal"
    t0 = time.time()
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
                if hot_rect.collidepoint(e.pos):
                    cfg["hotseat"] = not cfg["hotseat"]
                if help_rect.collidepoint(e.pos):
                    tutorial(ctx)
                if start_rect.collidepoint(e.pos):
                    return cfg
            if e.type == pygame.KEYDOWN and e.key == pygame.K_RETURN:
                return cfg
        if OPTS.autoplay and time.time() - t0 > 0.3 / speed():
            snap(ctx, "01_menu")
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
            if d in ("neural", "neural2"):                # name on two lines: NEURAL / v1 or v2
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
        on = cfg["hotseat"]
        rrect(ctx.screen, hot_rect, (90, 36, 46) if on else C_PANEL, 14)
        rrect(ctx.screen, hot_rect, C_RED if on else (60, 66, 110), 14, 3)
        text(ctx, "body", "Testing mode", hot_rect.center, C_TEXT, "center")      # red = ON
        text(ctx, "bodyb", "press SPACE to skip the animation of the round", (hot_rect.right + 28, hot_rect.centery),
             C_TEXT, "midleft")
        text(ctx, "body", stats_line(mode_stats(ctx, cfg)), (W // 2, 552), C_GOLD, "midtop")
        rrect(ctx.screen, help_rect, C_PANEL, 14)
        rrect(ctx.screen, help_rect, C_BLUE, 14, 2)
        text(ctx, "body", "HOW TO PLAY", help_rect.center, C_BLUE, "center")
        rrect(ctx.screen, start_rect, (40, 60, 40), 18)
        rrect(ctx.screen, start_rect, C_GREEN, 18, 4)
        text(ctx, "big", "START", start_rect.center, C_GREEN, "center")
        pygame.display.flip()


# ============================================================================
#  CAMPFIRE TABLE - the match drawn around the fire
# ============================================================================
# Only drawing.  The scene, the friends, the paper, the crayon icons and the pen letters come from opening/.
# Everything is drawn at 640x360 and doubled, like the opening.  Rectangles and positions that the input code
# uses are given in window pixels.  ctx.view is None when the match uses the old dark screens (no opening
# folder, --skip-opening, --hotseat).
INK, INK_SOFT = "#1f2340", "#3f4360"
PEN = {"red": "#c02f3a", "green": "#1f8a50", "blue": "#2f63ba", "purple": "#7446b8"}
ACT_ART = {"reload": 0, "defense": 1, "reflect": 2, "shoot": 3, "bomb": 4, "mg": 5}      # numbers of the crayon icons
ACT_WORD = {"reload": "Reload", "shoot": "Shoot", "defense": "Defense", "bomb": "Bomb", "reflect": "Reflect", "mg": "Machine Gun"}
CAMP_TAG = {"S1": (143, 217), "S2": (222, 186), "S3": (394, 158), "S4": (416, 186), "S5": (495, 217), "You": (318, 338)}


def out_text(names):
    """Say who is out: 'Mia is out', 'You are out', 'Max and Mia are out'."""
    if not names:
        return "Nobody is out"
    who = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return who + (" is out" if len(names) == 1 and names[0] != "You" else " are out")


class CampView:
    """The campfire scene of one opening, with everything a match has to show on top of it."""

    def __init__(self, op, g):
        """Take over the seated scene of the opening g (op = the module opening_preview)."""
        self.op, self.trip, self.cast = op, g.trip, g.trip.cast
        self.s = pygame.Surface((640, 360))
        slots = sorted(self.cast.members, key=lambda k: self.trip.seats[k]["base"][0])     # left to right = seat 1, 2, ...
        self.slot = {0: "You", **{i: k for i, k in enumerate(slots, 1)}}
        self.pid = {k: i for i, k in self.slot.items()}
        self.names = {i: "You" if i == 0 else self.cast.members[k].get("name") or f"Friend {i}" for i, k in self.slot.items()}
        self.t0 = time.time() - (g.u - 10.8)              # the scene's own clock runs on
        self.born = time.time()                          # the papers slide in once
        self.out, self.shake, self.winner = set(), {}, None
        self.last = None                                 # (round, actions, events, deaths) of the last shown round
        self.cache, self.dimmed = {}, {}
        self.base_draw, self.base_pose, self.base_strip = self.cast.draw, self.cast.pose, self.trip.strip
        self.cast.draw, self.cast.pose, self.trip.strip = self._friend, self._pose, self._strip
        self.face = op.pic("paper/note0").subsurface((7, 6, 218, 104)).copy()
        self.lib, self.rules = self._library()           # the animations after a round and their timetable
        self.clips, self.missing = {}, set()
        self.show_plan, self.show_t, self.show_from = None, 0.0, (None, 0.0)
        self.new = bool(self.lib and "clap" in self.lib and self.rules)      # the friends drawn from the 2D pictures
        self.big = bool(self.new and self.lib.get("you_big"))      # the player is drawn like the friends
        self.frame = self.cast.frame if hasattr(self.cast, "frame") else [96, 112, 106]
        self.tall = self.frame[2] - 106                  # how much higher these friends are
        self.lead = self.lib["clap"]["reveal"] if self.new else 0.0      # seconds of clapping before the choices
        self.phase, self.until = "ready", 0.0            # what the friends may do to pass the time, and how long
        self.dice, self.pastime = random.Random(OPTS.seed), {}           # own dice: never those of the bots
        self.grudge = defaultdict(int)                   # {(player, attacker): attacks since the last long look}
        self.luck = random.Random().random()             # what the reactions of a match are drawn from (see plan); REPLAY uses the number of its match again
        self.clapped, self.asker, self.reply = 0, None, None
        self.shot_sounds = []
        self.heard, self.line, self.talk_until = {}, None, []      # what everybody did last, the last speech bubble, who is speaking until when
        self.fresh = set()                               # who went out in the round that is being shown: not happy yet
        self.sample, self.clear_at = False, 0.0          # True: this is the sample game; until when the picture comes out of the dark

    # ---- the animations after a round
    @staticmethod
    def _library():
        """Return (cast_blender.json, round_show.json), or (None, None) when this art has no such animations."""
        try:
            import casting                               # a module of the folder opening/
            lib = casting.library()
            if "round_play" not in lib:                  # the hand-drawn friends
                return None, None
            with open(os.path.join(OPENING_DIR, "data", lib.get("show", "round_show.json")), encoding="utf-8") as f:
                rules = json.load(f)
            need = {"sign_at", "feelings", "feeling_seconds", "look_seconds", "looks", "last_feeling", "out", "out_idle", "out_you",
                    "out_idle_you", "fans", "win_you", "fps", "again_and_again", "on_feet", "stand", "icons"} - set(rules)
            if need:
                raise ValueError("missing: " + ", ".join(sorted(need)))
            for mood in ("won", "reflected", "blocked", "clash", "failed", "saw_out", "quiet"):
                if not rules["feelings"].get(mood):
                    raise ValueError("feelings: nothing for " + mood)
            for key in ("sign_at", "feeling_seconds", "look_seconds", "looks"):
                rules[key] + 0                           # must be a number
            if "clap" in lib and not ({"idle", "applause_seconds"} <= set(rules) and all(rules["feelings"].get(k) for k in
                                         ("wrong_target", "guarded_out", "reflect_vain", "reload_out", "saw_miss", "reload_safe", "calm", "no_bullets"))):
                raise ValueError("idle, applause_seconds or one of the new feelings is missing")
            if not rules["last_feeling"] and "clap" not in lib or min(sec + 0 for key in ("out", "out_you") for _, sec in rules[key]) <= 0:
                raise ValueError("last_feeling is empty or a time in out / out_you is 0")
            dx, dy = rules["stand"]
            return lib, rules
        except (OSError, ValueError, TypeError, AttributeError) as err:             # a mistake in the timetable must not stop the game
            print(f"[007] animations after a round not used ({err})", file=sys.stderr)
            return None, None

    def clip(self, pid, name):
        """The frames of one action as [(picture, warm light)], or None when the library has no such picture."""
        key = (pid, name)
        if key not in self.clips:
            who = "YOU" if pid == 0 else self.cast.members[self.slot[pid]]["id"]
            path = f"{self.lib.get('you_folder', self.lib['folder']) if pid == 0 else self.lib['folder']}/{who}_{name}"
            w = self.lib.get("you_wide", {}).get(name, self.frame[0]) if pid == 0 and self.big else 96 if pid == 0 else self.lib.get("wide", {}).get(name, self.frame[0])
            frames = None
            if os.path.isfile(os.path.join(OPENING_DIR, "assets", path + ".png")):
                strip, frames = self.op.pic(path), []
                for k in range(strip.get_width() // w):
                    im = strip.subsurface((w * k, 0, w, strip.get_height()))
                    if pid and self._right(pid):
                        im = pygame.transform.flip(im, True, False)
                    warm = im.copy()
                    warm.fill((78, 33, 5, 0), special_flags=pygame.BLEND_RGBA_ADD)
                    frames.append((im, warm))
            elif path not in self.missing:
                self.missing.add(path)
                print(f"[007] no picture {path}.png", file=sys.stderr)
            self.clips[key] = frames or None
        return self.clips[key]

    def _right(self, pid):
        """True for friends on the right of the fire: their pictures are mirrored."""
        return self.trip.seats[self.slot[pid]]["base"][0] > 318

    def _toward(self, pid, name, other):
        """The picture strip in which this action is turned to somebody (friends/aim.py), or the usual one."""
        x, y = self.trip.seats[self.slot[pid]]["base"]
        ox, oy = self.trip.seats[self.slot[other]]["base"]
        if pid == 0:                                     # seen from behind: five directions from left to right
            angle = math.degrees(math.atan2(y - oy, ox - x))
            way = min((("_r1", 31), ("_r2", 60), ("_mid", 90), ("_l2", 120), ("_l1", 149)), key=lambda w: abs(w[1] - angle))[0]
        else:
            dx = (x - ox) if self._right(pid) else (ox - x)      # towards the fire
            angle = math.degrees(math.atan2(y - oy, max(dx, 1)))
            way = "_back" if dx < -20 else "_up" if angle > 12 else "" if angle > -14 else "_low" if angle > -50 else "_down"
        return name + way if self.clip_exists(pid, name + way) else name

    def _look(self, pid, other):
        """The frame of 'look' that looks at somebody (see 'look' in cast_blender.json), or None = straight on."""
        x, y = self.trip.seats[self.slot[pid]]["base"]
        ox, oy = self.trip.seats[self.slot[other]]["base"]
        if pid == 0:
            return None if abs(ox - x) < 20 else 0 if ox < x - 120 else 1 if ox < x else 2 if ox < x + 120 else 3
        if other == 0:
            return 2
        if (ox > x) == self._right(pid):                 # away from the fire
            return 3
        return 1 if oy < y - 12 else 0

    def _mood(self, mood, act, death, events, armed, more, reloads):
        """Finer moods of the new friends: they look at what they did themselves and at who else is out.

        armed = somebody had a bullet when the round began, more = somebody had more bullets than this player,
        reloads = somebody reloaded in this round.
        Who reloads is relieved only when somebody was better armed; otherwise they just look round.
        """
        if act == "reflect" and mood != "reflected":
            return "reflect_vain"
        if not armed:
            return "calm" if act == "reload" else "no_bullets"
        if mood in ("won", "reflected"):
            return mood
        if act == "bomb":                                # paid for everybody and hit nobody
            return "failed"
        if mood == "failed" and reloads:
            return "wrong_target"
        if death and act in ("defense", "reflect"):
            return "guarded_out"
        if mood == "saw_out" and act == "reload":
            return "reload_out"
        if mood == "quiet":
            if act == "reload" and more:
                return "reload_safe"
            if any(kind in ("blocked", "reflected") for kind, _, _ in events):
                return "saw_miss"
            if act == "reload":
                return "calm"
        return mood

    def plan(self, rnd, players, outcome, sched, death, total, hasty=False):
        """Decide what everybody does in this round: {id: [(from, to, action, frame or None), ...]} in seconds.

        First the hand sign of the choice.  Who is out then goes through the list 'out'; everybody else
        reacts to what happened to them, looks at the others and reacts once more.  hasty = nobody reacts (Fast mode).
        """
        self.show_plan = None
        self.clapped = 0
        self.shot_sounds = self._shot_sounds(sched, death)
        if self.rules is None:
            return
        self.phase, self.fresh = "reveal", set(death)
        rules, acts, events, plans = self.rules, outcome["actions"], outcome["events"], {}
        pos = self.layout(players)
        sign = {pid: self._toward(pid, a["action"], a["target"]) if self.new and a["action"] in ("shoot", "mg") else a["action"] for pid, a in acts.items()}
        if rnd == 1:                                     # who has attacked whom how often in this match (and in its REPLAY)
            self.grudge = defaultdict(int)
        stare = {}
        for kind, a, t in events:                        # attacked twice by the same person and still there: a long look at them
            for pid, by in ((t, a), (a, t)) if kind == "cancel" else ((t, a),) if kind == "blocked" else ():
                self.grudge[pid, by] += 1
                if self.new and not hasty and self.grudge[pid, by] >= 2 and pid not in stare and pid not in death and by not in death:
                    stare[pid] = by
                    self.grudge[pid, by] = 0
        landed = [(it["t0"] + it["dur"], it["p0"], it["p1"]) for it in sched if it["k"] in ("bullet", "beam")]
        r = random.Random(f"{self.luck} {rnd}")          # new dice in every round, the same ones in its REPLAY; the bots' dice are not touched
        endings = rules["out"][-1][0]                    # playing dead is as likely as each other ending, but only one of those who are out may do it
        ways = 1 + (len(endings) if isinstance(endings, list) else 1)
        liar = next((pid for pid in r.sample(sorted(death), len(death)) if (pid or self.big) and r.random() < 1 / ways), None)
        for p in players:
            pid = p["id"]
            steps = plans[pid] = []

            def add(name, seconds, frame=None):
                """Put the next action behind the last one."""
                t0 = steps[-1][1]
                steps.append((t0, min(total, t0 + seconds), name, frame))
            if self.new and pid in acts:
                self.pastime.pop(pid, None)
                if pid or self.big:
                    steps.append((-self.lead, 0.0, "clap", None))
            if self.new and pid not in acts:             # out since an earlier round: claps and counts with the others, then goes on passing the time
                self.pastime.pop(pid, None)
                steps.append((-self.lead, 0.0, "clap", None))
                continue
            if pid not in acts:                          # out since an earlier round: watches and reacts too
                at = max([t for t, _, _ in landed] or [1.5]) + r.uniform(0, 0.5)
                steps.append((at, at + 1.6, rules["fans"], None))
                continue
            if pid in death:
                steps.append((rules["sign_at"], death[pid], sign[pid], None))
                todo = rules["out" if pid or self.big else "out_you"]
                if self.new and rules.get("out_lie") and pid == liar:      # plays dead, then sits up again
                    todo = rules["out_lie"]
                pace = min(1.0, (total - death[pid]) / sum(sec for _, sec in todo))
                for name, sec in todo:                   # a list of names: one of them by chance
                    add(r.choice(name) if isinstance(name, list) else name, sec * pace)
                continue
            if hasty:
                steps.append((rules["sign_at"], total, sign[pid], None))
                continue
            mine = [e for e in events if pid in e[1:]]
            did = {kind for kind, a, _ in mine if a == pid}
            got = {kind for kind, _, t in mine if t == pid}
            mood = ("won" if did & {"hit", "mg"} else "reflected" if "reflected" in got else "blocked" if "blocked" in got else
                    "clash" if "cancel" in did | got else "failed" if did else "saw_out" if death else "quiet")
            if self.new:
                most = max(q["bullets"] for q in players if q["alive"])
                mood = self._mood(mood, acts[pid]["action"], death, events, most > 0, most > p["bullets"],
                                  any(a["action"] == "reload" for a in acts.values()))
            seen = [t for t, a, b in landed if pos[pid] in (a, b)] or [t for t, _, _ in landed] or [1.5]
            at = max(seen) + r.uniform(0.05, 0.35)
            steps.append((rules["sign_at"], at, sign[pid], None))
            feeling = r.choice(rules["feelings"][mood])
            if pid == 0 and not self.big:
                feeling = rules.get("you_instead", {}).get(feeling, feeling)
            if pid in stare:
                feeling = "glare"
                add(self._toward(pid, "glare", stare[pid]), rules.get("longer", {}).get("glare", 2.0))
            else:
                add(feeling, rules.get("longer", {}).get(feeling, rules["feeling_seconds"]))
            if feeling == "around":                      # already looks at everybody
                continue
            others = [q["id"] for q in players if q["id"] != pid and q["id"] in acts]
            r.shuffle(others)
            first = {x for e in mine for x in e[1:]} | set(death)       # who mattered in this round comes first
            others.sort(key=lambda q: q not in first)
            for q in others[:rules["looks"]]:
                if steps[-1][1] + rules["look_seconds"] + 1.2 > total:
                    break
                frame = self._look(pid, q)
                add("breathe" if frame is None else "look", rules["look_seconds"], frame)
            if rules["last_feeling"] and steps[-1][1] + 1.2 <= total:
                add(r.choice([f for f in rules["last_feeling"] if f != feeling] or rules["last_feeling"]), rules["feeling_seconds"])
        self.show_plan = plans

    def _doing(self, pid):
        """What somebody does now: (action, frame, seconds since it began, share done); action None = the usual idle."""
        t, rules = self.show_t, self.rules
        for t0, t1, name, frame in self.show_plan.get(pid, ()) if self.show_plan else ():
            if t0 <= t < t1:
                frames = self.clip(pid, name)
                if not frames:
                    break
                dt = t - t0
                if name == "clap":
                    frame = [k for at, k in self.lib["clap"]["timeline"] if at <= dt + 1e-6][-1]
                    if frame is None:
                        break
                if frame is None:
                    play = self.lib["you_play" if pid == 0 and self.new else "round_play"].get(name)
                    if play:
                        k = int(dt * play["fps"])
                        if name == "around":             # not everybody the same way at the same moment
                            k = (k + 3 * pid) % len(play["order"])
                        frame = play["order"][k] if k < len(play["order"]) else play["stay"]
                    else:
                        k = int(dt * (rules.get("fps_you", rules["fps"]) if pid == 0 else rules["fps"]).get(name, 5))
                        frame = k % len(frames) if name in rules["again_and_again"] else k
                return name, min(frame, len(frames) - 1), dt, dt / (t1 - t0)
        now = time.time() + pid * 0.4
        name = None
        if self.new and (pid or self.big):
            playing = self.show_plan and self.show_plan.get(pid) and t < self.show_plan[pid][-1][1]
            does = (None, 0, 0.0, 1.0) if playing else self._pass_time(pid)
            return does if does[0] or pid else ("breathe", int(now * rules["fps"]["breathe"]) % 2, 0.0, 1.0)
        gone = pid in self.out and (not self.show_plan or not self.show_plan.get(pid) or t >= self.show_plan[pid][-1][1]
                                    or t < self.show_plan[pid][0][0])
        if gone:
            name = rules["out_idle" if pid else "out_idle_you"]
        elif pid == 0:
            name = rules["win_you"] if self.winner == 0 and (now - self.won_at) % 3 < 1.6 else "breathe"
        if name and self.clip(pid, name):
            return name, int(now * rules["fps"].get(name, 2)) % len(self.clip(pid, name)), now % 60, 1.0
        return None, 0, 0.0, 1.0

    def _pass_time(self, pid):
        """What a new friend does between the rounds: applause for the winner, or something from the list 'idle'."""
        now, rules, rest = time.time(), self.rules, (None, 0, 0.0, 1.0)

        def picture(name, dt):
            """This moment of an action."""
            play, frames = self._play(pid, name), self.clip(pid, name)
            if not frames:
                return rest
            k = int(dt * play["fps"])
            return name, min(play["order"][k] if k < len(play["order"]) else play["stay"], len(frames) - 1), dt, 1.0

        if self.winner is not None:
            dt = now - self.won_at
            if pid == self.winner and dt % 4.2 < 2.9:    # proud, then waves
                return picture("proud", dt % 4.2) if dt % 4.2 < 1.5 else picture("wave", dt % 4.2 - 1.5)
            if pid != self.winner and dt < rules["applause_seconds"]:
                play = self._play(pid, "cheer")
                return picture("cheer", (dt + pid * 0.05) % (len(play["order"]) / play["fps"]))
            if pid == self.winner:
                return rest
        out = pid in self.out and self.phase != "over"
        what = rules["idle"].get("out" if out else self.phase) if pid or out else None      # the player only sits while playing
        doing = self.pastime.get(pid)
        if doing and now < doing[2]:
            return picture(doing[0], now - doing[1]) if doing[0] else rest
        if not what or out and pid in self.fresh:
            return rest
        name, last = None, doing[0] if doing else ""
        if doing is None and what.get("first"):          # who has just got up again smiles first
            name = what["first"]
        elif last is None or doing is None and self.phase == "ready":      # after a rest comes an action, and the other way round
            left = 99.0 if out or self.phase != "choose" else self.until - now
            can = [a for a in what["do"] if self._long(pid, a) <= left and self.clip_exists(pid, a)]
            name = self.dice.choice(can) if can else None
        seconds = self._long(pid, name) if name else self.dice.uniform(*what["rest"])
        self.pastime[pid] = (name, now, now + seconds)
        return picture(name, 0.0) if name else rest

    def _play(self, pid, name):
        """Order and speed of an action."""
        return self.lib["you_play" if pid == 0 else "round_play"].get(name, {"order": [0], "fps": 1, "stay": 0})

    def _long(self, pid, name):
        """Seconds an action takes."""
        play = self._play(pid, name)
        return len(play["order"]) / play["fps"]

    def clip_exists(self, pid, name):
        """True when this friend has the action (the twig belongs to one friend only)."""
        who = "YOU" if pid == 0 else self.cast.members[self.slot[pid]]["id"]
        return os.path.isfile(os.path.join(OPENING_DIR, "assets", self.lib["folder"], f"{who}_{name}.png"))

    def sounds(self):
        """pa, pa before the choices, and applause for the winner."""
        if not self.new:
            return
        if self.phase == "over":
            if self.winner is not None and time.time() - self.won_at < self.rules["applause_seconds"]:
                play = self.lib["round_play"]["cheer"]
                k = int((time.time() - self.won_at) * play["fps"])
                if k != self.clapped and play["order"][k % len(play["order"])] == 1:
                    play_sound("pa1.wav" if k % 2 else "pa2.wav", 0.45)
                self.clapped = k
            return
        for i, (at, name) in enumerate(self.lib["clap"]["sounds"]):
            if self.show_t + self.lead >= at and self.clapped == i:
                self.clapped = i + 1
                if self.show_t < 0:                      # not when the player has skipped the claps
                    play_sound(name)
                    self.together("say_zero_again" if i else "say_zero")      # the second one a little higher
        claps = len(self.lib["clap"]["sounds"])
        if self.clapped == claps and self.show_t >= SEVEN_AT:
            self.clapped = claps + 1
            self.together("say_seven")

        while self.shot_sounds and self.show_t >= self.shot_sounds[0][0]:
            at, what = self.shot_sounds.pop(0)
            if self.show_t - at < 0.25:                  # not when the player has skipped the shots
                name, volume = SHOT_SOUNDS[what]
                if name:
                    play_sound(name, volume)

    @staticmethod
    def _shot_sounds(sched, death):
        """What is heard in this round: [(time, name in SHOT_SOUNDS), ...].  The same sound only once at the same moment."""
        heard = {(at, "out") for at in death.values()}
        for it in sched:
            what = {("ring", ACT_COLOR["bomb"]): "bomb", ("bullet", ACT_COLOR["shoot"]): "shoot", ("bullet", ACT_COLOR["reflect"]): "reflect",
                    ("shield", ACT_COLOR["defense"]): "block", ("beam", ACT_COLOR["mg"]): "mg"}.get((it["k"], it["col"]))
            if what:
                heard.add((it["t0"], what))
        return sorted(heard)

    def together(self, what):
        """The count: one voice for everybody, or all the friends (not the player) at the same moment."""
        if not COUNT_WORDS:
            return
        if COUNT_VOICE:
            play_sound(f"voices/{COUNT_VOICE}_{what}_1.wav", VOICE_VOLUME * COUNT_VOLUME)
            return
        friends = [pid for pid in self.slot if pid]
        for pid in friends:
            self.speak(pid, what, COUNT_VOLUME / len(friends) ** 0.5, True)

    def voices(self):
        """Somebody begins to do something: a small word for it, in their own voice.  Never more than VOICES_AT_ONCE."""
        if not self.new or not ACTION_WORDS:
            return
        for pid in self.slot:
            name, _, dt, _ = self._doing(pid)
            last, before, said = self.heard.get(pid, (None, 0.0, True))
            if name != last or (dt < before - 0.3 and name != "cheer"):      # the applause goes round and round: one word is enough
                quiet = VOICES.get(name)                 # (chance, volume, seconds after the beginning)
                said = not quiet or self.dice.random() > quiet[0]
            if not said and dt >= VOICES[name][2]:
                said = True
                if dt < VOICES[name][2] + 0.5:
                    self.speak(pid, name, VOICES[name][1])
            self.heard[pid] = (name, dt, said)

    def speak(self, pid, what, volume=1.0, always=False):
        """One word of this player.  always = a speech bubble: it is heard even when others are talking."""
        now = time.time()
        self.talk_until = [t for t in self.talk_until if t > now]
        if not always and len(self.talk_until) >= VOICES_AT_ONCE:
            return
        who = "YOU" if pid == 0 else self.cast.members[self.slot[pid]]["id"]
        n = self.dice.choice((1, 2))
        folder = os.path.join(OPENING_DIR, "assets", "sounds", "voices")
        name = next((f"{who}_{what}_{k}.wav" for k in (n, 1) if os.path.isfile(os.path.join(folder, f"{who}_{what}_{k}.wav"))), None)
        sound = play_sound("voices/" + name, VOICE_VOLUME * volume) if name else None
        if sound:
            self.talk_until.append(now + sound.get_length())

    def _on_feet(self, name, frame):
        """True when the friend has left the stump in this picture."""
        return name in self.rules["on_feet"] and frame >= self.rules["on_feet"][name]

    def _away(self, pid, name, done):
        """How far a friend who is out has walked from the stump, in pixels."""
        if not pid or name not in self.rules["on_feet"] or name in ("getup", "turn_back"):
            return 0, 0
        dx, dy = self.rules["stand"]
        q = done if name == "walk_back" else 1.0
        return round(dx * q) * (-1 if self._right(pid) else 1), round(dy * q)

    def _icon(self, s, name, dt, x, y):
        """The small sign beside a head: '!', a drop, stars or a note."""
        if name not in self.rules["icons"]:
            return
        icon, hold = self.rules["icons"][name]
        strip = self.op.pic("emotes/" + icon)
        n, k = strip.get_width() // 32, int(dt * 7)
        if hold is None:
            k %= n
        elif k >= n + hold * 7:
            return
        s.blit(strip, (x - 16, y - 20), (32 * min(k, n - 1), 0, 32, 20))

    # ---- people
    def _dim(self, pose):
        """Return a pose in shadow (made once)."""
        if id(pose) not in self.dimmed:
            im = pose.copy()
            im.fill((92, 98, 142, 255), special_flags=pygame.BLEND_RGBA_MULT)
            self.dimmed[id(pose)] = (im, pose)
        return self.dimmed[id(pose)][0]

    def _pose(self, slot, t):
        """The pose of a friend: still when out, waving after winning, else the opening's idle."""
        if self.new:
            return self.base_pose(slot, t)
        if self.pid[slot] in self.out:
            return "breathe", 0
        if self.pid[slot] == self.winner:
            k = int((time.time() - self.won_at) * 8)
            return ("wave", (1, 2, 3, 4, 3, 4, 3, 4, 2, 5)[k % 24]) if k % 24 < 10 else self.base_pose(slot, t)
        return self.base_pose(slot, t)

    def _friend(self, s, slot, t, fire):
        """Draw one friend (called by the opening's scene in depth order)."""
        m, pid = self.cast.members[slot], self.pid[slot]
        x, m["x"] = m["x"], m["x"] + self.shake.get(pid, 0)
        name, k, dt, done = self._doing(pid) if self.rules else (None, 0, 0.0, 1.0)
        if self.phase == "leave" and self.clip(pid, "leave"):      # the end of the game: everybody stands up
            k = [k for at, k in STAND_UP if self.leave_t >= at + 0.012 * pid * (at > 0)][-1]
            pose, warm = self.clip(pid, "leave")[k]
            left, top = m["x"] - pose.get_width() // 2, m["y"] - self.frame[2] - LEAVE_UP
            s.blit(pose, (left, top))
            self.op.put(s, warm, left, top, (.16, .08, .34, .29, .06, .15, .22, .18)[fire] * .72)
        elif name:
            pose, warm = self.clip(pid, name)[k]
            dx, dy = self._away(pid, name, done)
            back = 1 if self._right(pid) else -1         # the side of the back of the head
            left, top = m["x"] - pose.get_width() // 2, m["y"] - self.frame[2]
            s.blit(pose, (left + dx, top + dy))
            if self._on_feet(name, k):                   # the empty stump stands in front of them
                stump = self.op.pic("emotes/stump")
                s.blit(pygame.transform.flip(stump, True, False) if back > 0 else stump, (x - 48, m["y"] - 106))
                self._icon(s, name, dt, x + dx, m["y"] + dy - 86)
            else:
                self.op.put(s, warm, left, top, (.16, .08, .34, .29, .06, .15, .22, .18)[fire] * .72)
                self._icon(s, name, dt, x + 30 * back, m["y"] - (62 if name == "dead" else 66) - self.tall * 2)
        elif pid in self.out and not self.new:
            s.blit(self._dim(m["clips"]["breathe"][0][0]), (m["x"] - self.frame[0] // 2, m["y"] - self.frame[2]))
        else:
            self.base_draw(s, slot, t, fire)
        m["x"] = x

    def _strip(self, s, name, k, w, x, y):
        """Draw a strip frame of the scene; the player's own figure can shake or sit in shadow."""
        if name == "idle0":
            x += self.shake.get(0, 0)
            if self.phase == "leave" and self.big:       # sitting down, played backwards
                pw, ph, foot = self.lib["you_big"]["walk"]
                q = (self.leave_t - YOU_WALK[0]) / (YOU_WALK[1] - YOU_WALK[0])
                if q >= 0:                               # some steps to the free ground between the stump and the fire
                    q = min(1.0, q)
                    (x0, y0, h0), (x1, y1, h1) = YOU_PLACES
                    px, py, h = round(lerp(x0, x1, q)), round(lerp(y0, y1, q)), round(lerp(h0, h1, q))
                    self.op.put(s, self.trip.footshades[h], px, py, 0.9, True)
                    if q < 1:
                        self.trip.step_sprite(s, px, py, h, int(q * YOU_STEPS) % 8, -1 if q < 0.85 else 0)
                    else:
                        im = self.op.pic(self.lib["folder"] + "/YOU_stand")
                        s.blit(im, (px - im.get_width() // 2, py - im.get_height() + 1))
                    s.blit(self.op.pic(self.lib["folder"] + "/YOU_walk_stump"), (round(x) - pw // 2, round(y) - foot))
                    return
                k = [k for at, k in YOU_STAND_UP if self.leave_t >= at][-1]
                s.blit(self.op.pic(self.lib["folder"] + "/YOU_walk_sit"), (round(x) - pw // 2, round(y) - foot), (pw * k, 0, pw, ph))
                return
            act, frame, dt, _ = self._doing(0) if self.rules else (None, 0, 0.0, 1.0)
            if act and self.big:
                im = self.clip(0, act)[frame][0]
                s.blit(im, (round(x) - im.get_width() // 2, round(y) - self.frame[2]))
                self._icon(s, act, dt, round(x) + (6 if act == "dead" else 34 if act == "lie" else 0), round(y) - (96 if act == "dead" else 86 if act == "lie" else 112))
                return
            if act:
                s.blit(self.clip(0, act)[frame][0], (round(x) - 48, round(y) - 106))
                self._icon(s, act, dt, round(x) + (24 if act == "dead" else 0), round(y) - (74 if act == "dead" else 86))
                return
            if 0 in self.out:
                im = self._dim(self.op.pic("motion/idle0"))
                s.blit(im, (round(x) - w // 2, round(y) - im.get_height()), (0, 0, w, im.get_height()))
                return
        self.base_strip(s, name, k, w, x, y)

    def chest(self, pid):
        """Where shots start and land."""
        x, y = self.trip.seats[self.slot[pid]]["base"]
        return x, y - (62 if pid == 0 and self.big else 52 if pid == 0 else 40 + self.tall // 2)

    def layout(self, players):
        """Positions in window pixels, for build_schedule."""
        return {p["id"]: tuple(2 * v for v in self.chest(p["id"])) for p in players}

    def on_player(self, pid, pos):
        """True when the window position is on that player."""
        x, y = self.trip.seats[self.slot[pid]]["base"]
        up = 2 * self.tall if pid else 0
        return pygame.Rect(2 * x - 76, 2 * y - 170 - up, 152, 204 + up).collidepoint(pos)

    # ---- pen and paper
    def pen(self, txt, mode=0, col=INK):
        """Pen letters: mode 0 or 1 bold, 2 large and bold.  (Thin strokes are too hard to read.)"""
        return self.op.lettering(txt, 3 if mode == 2 else 1, col)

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
        if w > fw:                                       # wider than the drawing: go on with its inner part, over the drawn edge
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
            self._keep(key, (pygame.mask.from_surface(im).to_surface(setcolor=(6, 8, 26, 130), unsetcolor=(0, 0, 0, 0)), im))
        self.s.blit(self.cache[key][0], (x + 2, y + 2))
        self.s.blit(im, (x, y))

    def art(self, name, x, y, alpha=1.0):
        """Draw one of the opening's paper drawings centred on a point."""
        self.op.put(self.s, name if not isinstance(name, str) else "paper/" + name, x, y, alpha, True)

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

    # ---- the pieces of the screen
    def scene(self, players, alive=None, bullets=None, shake=None, tnow=0.0, rings=(), ring_col=None):
        """The fire, everybody around it, crayon rings (possible targets) and the line under every seat."""
        shown = {p["id"]: p["alive"] if alive is None else alive.get(p["id"], p["alive"]) for p in players}
        self.out = {pid for pid, ok in shown.items() if not ok}
        self.shake = {pid: round(3 * math.sin(tnow * 70 + pid)) for pid in shake or ()}
        self.voices()
        self.trip.camp(self.s, time.time() - self.t0)
        for pid in rings:
            x, y = self.trip.seats[self.slot[pid]]["base"]
            self.circle(x, y - 10, 88, 24, ring_col, int(time.time() * 5) % 2)
        for p in players:
            pid = p["id"]
            x, y = CAMP_TAG[self.slot[pid]]
            if not shown[pid]:
                if self.rules:                           # words instead of a cross: nothing covers the falling and the cheering
                    w = self.pen(self.names[pid], 1).get_width()
                    x -= (w + 6 + self.pen("out", 1).get_width()) // 2
                    self.glow(self.names[pid], x, y, "#c6cae0", 1)
                    self.glow("out", x + w + 6, y, "#ff9a8c", 1)
                    continue
                self.glow(self.names[pid], x, y, "#c6cae0", 1, True)
                cx, cy = self.chest(pid)
                self.art("cross4", cx, cy + (12 if pid else 6), 0.85)
                continue
            n = str(p["bullets"] if bullets is None else bullets.get(pid, p["bullets"]))
            w = self.pen(self.names[pid], 1).get_width()
            wn = self.pen(n, 1).get_width()
            x -= (w + wn + 36) // 2
            self.glow(self.names[pid], x, y, "#fff1d0", 1)
            self.art("mini3", x + w + 11, y + 6)
            self.glow(n, x + w + 19, y, "#ff8a7a" if int(n) >= MG_COST else "#ffd36a", 1)
            self.art("mini2", x + w + wn + 30, y + 6, 1.0 if p["has_reflect"] else 0.3)      # Reflect still available?
            if not p["has_reflect"]:
                pygame.draw.line(self.s, "#ff7a6b", (x + w + wn + 24, y + 11), (x + w + wn + 36, y + 1))

    def note(self, ctx, now=None):
        """Top left: what happened last round, or on its back (SHOW P) the friends' probabilities.

        now = (round, actions, None, None): the round that is being shown, before its result is known.
        """
        if ctx.show_p and ctx.bot_names:
            rows = tuple((self.names[pid], tuple((a, round(p * 100)) for a, p in ctx.insight[pid][:3]) if pid in ctx.insight else None)
                         for pid in ctx.bot_names)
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
            items.append({"hit": (f"{name[a]} hit {obj[t]}", INK), "blocked": (f"{name[t]} blocked {obj[a]}", PEN["green"]),
                          "reflected": (f"{name[t]} reflected {obj[a]}", PEN["purple"]),
                          "cancel": (f"{name[a]} and {obj[t]} cancel out", PEN["blue"]),
                          "mg": (f"{name[a]} gunned down {obj[t]}", PEN["red"]),
                          "mg_clash": (f"{name[a]} and {obj[t]} clash", PEN["red"])}[kind])
        rows = (len(acts) + 1) // 2
        placed, x, line = [], 8, 0
        for txt, col in items:                                  # flow the sentences, at most three lines
            w = self.pen(txt, 0, col).get_width()
            if x > 8 and x + w > 198:
                x, line = 8, line + 1
            if line > 2:
                break
            placed.append((txt, col, x, line))
            x += w + 10
        im = self._titled(26 + 13 * rows + 12 * (placed[-1][3] + 1 if placed else 0), "What just happened", f"Round {rnd}")
        for i, (pid, act, target) in enumerate(acts):
            x, y = 8 + 96 * (i % 2), 18 + 13 * (i // 2)
            t = self.pen(name[pid], 0)
            im.blit(t, (x, y))
            x += t.get_width() + 5
            icon = self.op.pic(f"paper/mini{ACT_ART[act]}")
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
                icon = self.op.pic(f"paper/mini{ACT_ART[a]}")
                im.blit(icon, (50 + 47 * j, y + 6 - icon.get_height() // 2))
                im.blit(self.pen(f"{q}%", 0), (66 + 47 * j, y))
        return im

    def corner(self, ctx):
        """Top right: the chosen game, SHOW P and MENU."""
        off = round(140 * (1 - ease_out((time.time() - self.born) / 0.35)))
        txt = "Replay" if ctx.replaying else "Sample game" if self.sample else f"{len(self.names)} players   {DIFF_LABEL[ctx.cfg['difficulty']]}"
        w = max(118, self.pen(txt).get_width() + 14)
        self.lay(self.label(txt, w, 18, 21, 0), 634 - w + off, 6)
        mouse = pygame.mouse.get_pos()
        if ctx.in_match and ctx.bot_names:
            up = PROB_CAMP.collidepoint(mouse)
            self.lay(self.label("Hide P" if ctx.show_p else "Show P", 56, 18, 5, 1, PEN["purple"] if up else INK), 516 + off, 28 - up)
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
            for txt, y, mode, col in ((f"Round {rnd}", 3, 0, INK_SOFT), (str(max(0, math.ceil(left))), 14, 2, PEN["red"] if hurry else INK)):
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
                    im.set_at((round(w / 2 + 2 + (w / 2 + d) * math.cos(a)), round(h / 2 + 2 + (h / 2 + d) * math.sin(a))), col)
            self._keep(key, im)
        self.op.put(self.s, self.cache[key], x, y, 1, True)

    @staticmethod
    def button_rects():
        """The six action papers in window pixels: three on each side of the player."""
        return {a: pygame.Rect(2 * (6 + 86 * i if i < 3 else 380 + 86 * (i - 3)), 598, 164, 112) for i, a in enumerate(ACT_ORDER)}

    def buttons(self, me, players, hover, selected):
        """Draw the action papers; unusable ones are dark and say why."""
        rise = round(70 * (1 - ease_out((time.time() - self.born) / 0.35)))
        for a, r in self.button_rects().items():
            ok, cost, why = button_state(a, me, players)
            key = ("button", a, ok, cost, why)
            if key not in self.cache:
                im = self.paper(82, 56, 40 + ACT_ART[a]).copy()
                self.op.put(im, f"paper/icon{ACT_ART[a]}", 41, 18, 1, True)
                word = self.pen(ACT_WORD[a], 1)
                note = self.pen("once" if a == "reflect" and ok else (cost if ok else why), 0, INK_SOFT if ok else "#8a1420")
                if not ok:                               # dark paper first, so the words keep their full strength
                    im.fill((168, 168, 186, 255), special_flags=pygame.BLEND_RGBA_MULT)
                im.blit(word, (41 - word.get_width() // 2, 31))
                im.blit(note, (41 - note.get_width() // 2, 42))
                im.blit(self.pen(ACT_KEY[a], 1, INK_SOFT), (5, 4))
                self._keep(key, im)
            lift = 4 if selected == a or (hover == a and ok and not selected) else 0
            self.lay(self.cache[key], r.x // 2, r.y // 2 - lift + rise)
            if lift:
                self.circle(r.centerx // 2, r.y // 2 - lift + 18, 58, 30, "#e0483f" if a == "mg" else "#2fae6b", int(time.time() * 5) % 2)

    # ---- whole screens
    def choose(self, ctx, me, players, rnd, left, limit, hover, pending, opps):
        """The player is choosing an action or a target."""
        self.again = lambda: self.choose(ctx, me, players, rnd, left, limit, hover, pending, opps)
        self.winner = self.show_plan = None
        self.phase, self.until, self.fresh = "choose", time.time() + left, set()
        self.scene(players, rings=[p["id"] for p in opps] if pending else (), ring_col="#ff6a5e" if pending == "mg" else "#ffd54a")
        if pending:
            for i, p in enumerate(opps):
                x, y = self.trip.seats[self.slot[p["id"]]]["base"]
                self.lay(self.label(TARGET_KEYS[i], 17, 18, 60 + i), x - 48 - self.tall, y - 74)
            keys = " ".join(TARGET_KEYS[:len(opps)])
        if self.sample:                                  # the white arrow says what to do
            pass
        elif pending:
            self.glow("Who gets the Machine Gun?" if pending == "mg" else "Shoot who?", 318, 52, "#ff9a8c" if pending == "mg" else "#ffd36a", 0, True)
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
        if t != self.show_from[0]:                       # REPLAY waits at the last t: the figures move on meanwhile
            self.show_from = (t, time.time())
        self.show_t = t + time.time() - self.show_from[1]
        self.sounds()
        self.scene(players, alive, bullets, shake, t)
        self.effects(sched, t)
        pop = ease_out(t / 0.5)
        for pid, a in acts.items():
            if (alive.get(pid) or banner is not None or self.show_plan) and pop > 0.15:      # also what the friends who are out chose
                self.bubble(pid, a, round(7 * (1 - pop)))
        if ctx.replay_mix is not None:
            self.replay_cards(ctx, players, acts)
        if banner is not None or ctx.show_p and ctx.bot_names:
            self.note(ctx)
        elif t >= 0:                                     # this round's choices, never the result of the round before
            self.note(ctx, (ctx.round_no, tuple((pid, a["action"], a.get("target")) for pid, a in acts.items()), None, None))
        self.corner(ctx)
        self.clock(ctx.round_no)
        if banner is not None:
            msg = out_text([self.names[d] for d in deaths])
            mode = 2 if self.pen(msg, 2).get_width() < 205 else 1
            self.glow(msg, 318, 29, "#ff9a8c" if deaths else "#8fe6b0", mode, True)
        self.glow("Space: next   Esc: stop" if ctx.replaying else "Space: continue" if banner is not None else "Space: skip", 562 if ctx.replaying else 575, 28 if ctx.replaying else 50, "#e2e6ff", 0, True)

    def _balloon(self, w, seed, c, h=25):
        """An empty piece of paper with a pointed tail at x = c, for something that belongs to one player."""
        im = pygame.Surface((w, h + 5), pygame.SRCALPHA)
        im.blit(self.paper(w, h, seed, False), (0, 0))
        pygame.draw.polygon(im, self.face.get_at((100, 50)), [(c - 3, h - 3), (c + 3, h - 3), (c, h + 2)])
        pygame.draw.lines(im, INK, False, [(c - 4, h - 2), (c, h + 3), (c + 4, h - 2)])
        return im

    def _spot(self, pid, w, over=False):
        """Where the tall friends' paper of width w goes: (left, top, x of its tail).  over = a sentence before or after the match, when no other papers are there."""
        slot = self.slot[pid]
        x, y = self.trip.seats[slot]["base"]
        if slot == "S3":                                 # beside the head, the clock is above it
            return min(x + 27, 634 - w), y - 104, 9
        if slot in ("S2", "S4") and not over:            # above the head, clear of the note on the left
            left = max(222, x - w // 2) if slot == "S2" else min(634 - w, x - w // 2)
            return left, y - 137, max(9, min(w - 9, x - left))
        if over and slot in ("S1", "S5"):                # long sentences: above the head
            left = max(6, x + 20 - w) if slot == "S1" else min(634 - w, x - 20)
            return left, y - 137, max(9, min(w - 9, x - left))
        right = slot in ("S4", "S5")                     # beside the head, on the outer side
        left = min(634 - w, x + 24) if right else max(6, x - 24 - w)
        return left, y - (112 if over and slot in ("S2", "S4") else 104), 9 if right else w - 9

    def say(self, pid, txt, age, over=False):
        """A speech bubble: words on the instruction paper in the small bold letters.  age = seconds since it appeared."""
        if self.new and BUBBLE_WORDS and age < 0.3 and self.line != (pid, txt):      # every speech bubble is spoken once
            self.line = (pid, txt)
            self.speak(pid, "say_" + "".join(c for c in txt.lower().replace(" ", "_") if c.isalpha() or c == "_"), 1.0, True)
        key = ("say", pid if self.tall else pid == 0, txt, over)
        if key not in self.cache:
            rows = [self.pen(line, 1) for line in txt.split("\n")]
            w = max(t.get_width() for t in rows) + 16
            im = self._balloon(w, 90 + len(txt), 9 if pid == 0 else self._spot(pid, w, over)[2] if self.tall else w // 2, 12 + 13 * len(rows))
            for i, t in enumerate(rows):
                im.blit(t, (8, 7 + 13 * i))
            self._keep(key, im)
        im = self.cache[key]
        x, y = self.trip.seats[self.slot[pid]]["bubble"]
        x = x - (29 if self.big else 37) if pid == 0 else x - im.get_width() // 2          # the player's words start beside their head
        y -= 12
        if self.tall and pid:
            x, y, _ = self._spot(pid, im.get_width(), over)
            y -= im.get_height() - 30                    # more lines grow upwards
        self.lay(im, x, y + round(7 * (1 - ease_out(age / 0.2))))

    def greet(self, lines, t):
        """The player has just sat down.  lines = [(friend, word, from second, already waving?), ...]."""
        for line in lines:
            pid, word, at = line[:3]
            if t >= at and not line[3]:
                line[3] = True
                if self.new:                             # waves while saying it
                    self.pastime[pid] = ("wave", time.time(), time.time() + self._long(pid, "wave"))
        self.voices()
        self.trip.camp(self.s, time.time() - self.t0)
        for pid, word, at, _ in lines:
            if at <= t < at + GREET_LONG:
                self.say(pid, word, t - at, True)

    def ready(self, asker, t, answered):
        """Before the match: a friend asks, and the player answers.  answered = seconds since the answer, or None."""
        self.voices()
        self.trip.camp(self.s, time.time() - self.t0)
        self.say(asker, "Are you ready?", t, True)
        if answered is None:
            over = self.start_rect().collidepoint(pygame.mouse.get_pos())
            im = self.label(START_WORDS, 238, 26, 97, 1, PEN["blue"] if over else INK)
            self.lay(im, 320 - im.get_width() // 2, 30 + round(math.sin(t * 2.4)) - 2 * over - round(9 * (1 - ease_out(t / 0.2))))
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
        if hasattr(pygame.transform, "grayscale"):       # pygame 2.1.4 or newer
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
            for i in range(-grow, 17 + grow):            # row by row from the tip: a head of 8 rows, then the shaft
                w = min(i, 7) if i < 8 else 1
                if w + grow >= 0:
                    self.s.fill(col, (x - w - grow, y + d * i, 2 * (w + grow) + 1, 1))
        for i, line in enumerate(lines):
            half = self.pen(line, 1).get_width() // 2 + 3
            row = y - 32 - 13 * (len(lines) - 1 - i) if down else y + 21 + 13 * i
            self.glow(line, max(4 + half, min(636 - half, x + aside)), row, "#ffffff", 1, True)

    def bubble(self, pid, a, drop):
        """The paper above a player that shows the move and its target."""
        act, target = a["action"], a.get("target")
        key = ("bubble", act, target, pid if self.tall and pid else None)
        if key not in self.cache:
            icon = self.op.pic(f"paper/small{ACT_ART[act]}")
            t = self.pen("> " + self.names[target], 1) if target is not None else None
            w = 27 + (t.get_width() + 5 if t else 0)
            im = self._balloon(w, 30 + ACT_ART[act], self._spot(pid, w)[2] if self.tall and pid else w // 2)
            im.blit(icon, (13 - icon.get_width() // 2, 12 - icon.get_height() // 2))
            if t:
                im.blit(t, (25, 7))
            self._keep(key, im)
        im = self.cache[key]
        if self.tall and pid:
            x, y, _ = self._spot(pid, im.get_width())
            self.lay(im, x, y + drop)
            return
        x, y = self.trip.seats[self.slot[pid]]["bubble"]
        if pid == 0:
            x += im.get_width() // 2 - 13                      # grow away from the player's head
        elif self.show_plan:
            name, k, _, done = self._doing(pid)
            if name and pid in self.out and self._on_feet(name, k) and self._away(pid, name, done)[0] and done > 0.5:
                # the friend stands beside the stump: down to the free seat
                x, y = x + (12 - im.get_width() // 2 if self._right(pid) else im.get_width() // 2 - 12), y + 46
        self.lay(im, x - im.get_width() // 2, y - 12 + drop)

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
                    self.op.put(self.s, self.beam(round(x0), round(y0), round(x1), round(y1), min(4, int(f * 5))), 0, 0)
                    continue
                for j in range(6, 0, -1):                          # a chalk trail, bright enough for the dark ground
                    if f > 0.05 * j:
                        x, y = round(lerp(x0, x1, f - 0.05 * j)), round(lerp(y0, y1, f - 0.05 * j))
                        size = 3 if j < 3 else 2
                        pygame.draw.rect(self.s, lerp_col(it["col"], (74, 52, 70), 0.12 * j), (x - size // 2, y - size // 2, size, size))
                self.art(self.halo(f"bullet{kind_of.get(it['col'], 3)}"), lerp(x0, x1, f), lerp(y0, y1, f))
                continue
            x, y = (v / 2 for v in it["p"])
            if it["k"] == "ring":
                self.art(f"ring{min(4, int(f * 5))}", x, y, 1 - f ** 3)
            elif it["k"] == "burst":
                self.art(self.tint(f"hit{min(4, int(f * 5))}", it["col"]), x, y, 1 - f * f)
            elif it["k"] == "shield":                              # on the side the bullet came from
                src = next((b["p0"] for b in sched if b["k"] == "bullet" and b["p1"] == it["p"] and abs(b["t0"] + b["dur"] - it["t0"]) < 1e-6), None)
                dx, dy = (src[0] - it["p"][0], src[1] - it["p"][1]) if src else (1, 0)
                im = self.op.pic(f"paper/arc{2 if it['col'] == ACT_COLOR['reflect'] else 1}{min(2, int(f * 3))}")
                turn = (0 if dx >= 0 else 180) if abs(dx) >= abs(dy) else (90 if dy < 0 else 270)
                ox, oy = {0: (25, 0), 180: (-25, 0), 90: (0, -30), 270: (0, 26)}[turn]
                self.art(pygame.transform.rotate(im, turn) if turn else im, x + ox, y + oy, 1 - f * f)      # quarter turns keep the pixels

    def halo(self, name):
        """A crayon drawing with a cream edge, so that it stands out on the dark ground."""
        key = ("halo", name)
        if key not in self.cache:
            src = self.op.pic("paper/" + name)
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
            self._keep(key, pygame.mask.from_surface(self.op.pic("paper/" + name), 60).to_surface(setcolor=col, unsetcolor=(0, 0, 0, 0)))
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
                        im.set_at((x + d, y) if steep else (x, y + d), "#fff3e2" if d == 0 else r.choice(("#f0545a", "#e0434c", "#f0545a")))
            self._keep(key, im)
        return self.cache[key]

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
            icon = self.op.pic(f"paper/mini{ACT_ART[a]}")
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
            icon = self.op.pic(f"paper/mini{ACT_ART[a]}")
            im.blit(icon, (x, y + 6 - icon.get_height() // 2))
            x += 15
            for _, target, q in parts:
                t = self.pen(self.names[target][:2] + pct(q), 0)
                im.blit(t, (x, y))
                if did.get("action") == a and did.get("target") == target:
                    mark(x, x + t.get_width(), y + 11)
                x += t.get_width() + 3
        return im

    def asks_at(self, players):
        """Seconds from the end of the match to the question: first the applause for the winner."""
        return (self.rules or {}).get("applause_seconds", 1.0) if len(alive_players(players)) == 1 else 1.0

    def over(self, ctx, players, rounds, rec, buttons, t, late=False):
        """The match is over: who won, and what next.  late = one of the friends wants to go home."""
        self.show_plan = None
        live = alive_players(players)
        who = live[0]["id"] if len(live) == 1 else None
        if self.winner is None and who is not None or self.phase != "over":
            self.won_at = time.time()
        if self.phase != "over":
            self.phase, self.pastime, self.clapped, self.reply, self.line = "over", {}, 0, None, None
            self.asker = self.dice.choice([p["id"] for p in players if p["id"]])
        self.winner = who
        self.sounds()
        self.scene(players)
        top = 18 if self.tall else 0                     # tall friends: the result moves up, away from their hair
        msg = "Nobody is left" if who is None else ("You win!" if who == 0 else f"{self.names[who]} wins")
        self.glow(msg, 318, 26 - top - round(30 * (1 - ease_out(t / 0.6))), "#ffd36a" if who == 0 else "#fff1d0", 2, True)
        st = ctx.stats
        lines = (f"The match lasted {rounds} round{'' if rounds == 1 else 's'}.",
                 f"You {st['wins']}    Friends {st['losses']}    Draws {st['draws']}" if rec else "The sample game is not saved." if self.sample else "This game could not be saved.")
        key = ("result", lines)
        if key not in self.cache:
            im = self.paper(216, 34, 61).copy()
            for i, line in enumerate(lines):
                txt = self.pen(line, 0, INK_SOFT if i and rec else (PEN["red"] if i else INK))
                im.blit(txt, (108 - txt.get_width() // 2, 4 + 13 * i))
            self._keep(key, im)
        self.lay(self.cache[key], 210, 48 - top)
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

    def farewell(self, t):
        """The end of the game, t seconds after Quit: all stand up, then the camera rises to the stars and everybody sinks out of sight."""
        if self.phase != "leave":
            self.before, self.show_plan = self.s.copy(), None      # the last picture with its papers melts away
            self.phase = "leave"
            self.ground = pygame.Surface((640, 360))
            self.sky = self.op.pic("scene_campfire/sky_up")
            with open(os.path.join(OPENING_DIR, "data", "sky_up_stars.json"), encoding="utf-8") as f:
                self.high_stars = json.load(f)["stars"]
        self.leave_t = max(0.0, t)
        since = t + CALL_TIME
        (t0, t1), fade = CAMERA_UP, max(0.0, min(1.0, (t - LEAVE_FADE) / (LEAVE_END - LEAVE_FADE)))
        q = max(0.0, min(1.0, (t - t0) / (t1 - t0)))
        up = round(CAMERA_HIGH * q * q * q * (q * (6 * q - 15) + 10))      # starts and stops softly
        if up < 360:
            self.trip.camp(self.ground, time.time() - self.t0)
            self.s.blit(self.ground, (0, up))
        self.s.blit(self.sky, (0, up - 440))
        dot = self.op.dot
        for i, (x, y, size) in enumerate(self.high_stars):
            y += up - 440
            if 0 <= y < 360:
                light = 0.5 + 0.5 * math.sin(t * (1.3 + i % 5 * 0.55) + i * 1.7)
                self.op.put(self.s, dot("#ffffff" if size == 2 else "#0a1450"), x, y, light * (0.9 if size == 2 else 0.6))
                if size == 2:
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        self.op.put(self.s, dot("#d6e4ff"), x + dx, y + dy, light * 0.8)
        q = (t - SHOOTING_STAR) / 0.55                   # one shooting star
        if 0 <= q < 1:
            for i in range(26):
                x, y = 392 + 116 * q - 2 * i, 58 + 46 * q - round(0.8 * i)
                self.op.put(self.s, dot("#ffffff" if i < 3 else "#a9c4ff"), round(x), y, (1 - i / 26) * min(1, 4 * (1 - q)) * min(1, 6 * q))
        if since < 0.35:
            self.op.put(self.s, self.before, 0, 0, 1 - since / 0.35)
        if since >= 0.1 and t < 1.9:                     # it comes from the dark on the left, where nobody is seen
            if "call" not in self.cache:
                words = self.pen(CALL_WORDS, 1)
                w = words.get_width() + 16
                im = pygame.Surface((w + 7, 25), pygame.SRCALPHA)
                im.blit(self.paper(w, 25, 93, False), (7, 0))
                pygame.draw.polygon(im, self.face.get_at((100, 50)), [(9, 9), (9, 15), (1, 12)])
                pygame.draw.lines(im, INK, False, [(8, 8), (0, 12), (8, 16)])
                im.blit(words, (15, 7))
                self._keep("call", im)
            im = self.cache["call"]
            self.lay(im, 2 - round((im.get_width() + 4) * ((1 - ease_out((since - 0.1) / 0.3)) + max(0.0, (t - 1.6) / 0.3))), 78)
        if fade:
            self.op.put(self.s, self.op.solid((640, 360), self.op.NAVY), 0, 0, fade)

    def answer(self, t, late=False):
        """The player wants another match: what they say, and when (seconds of the result screen)."""
        self.reply = (LATE_REPLY if late else self.dice.choice(RESTART_WORDS), t)

    def confirm(self, yes, no):
        """Ask whether to leave the match.  The match waits behind the question, but the fire goes on."""
        self.show_from = (self.show_from[0], time.time())     # nobody's action moves on meanwhile
        self.again()
        self.op.put(self.s, self.op.solid((640, 360), self.op.NAVY), 0, 0, 0.5)
        self.lay(self.paper(214, 92, 71), 213, 128)
        for txt, y, mode, col in (("End the sample game?" if self.sample else "End this match?", 139, 1, INK),
                                  ("You go back to the campfire." if self.sample else "You go back to Game Setup.", 156, 0, INK_SOFT)):
            im = self.pen(txt, mode, col)
            self.s.blit(im, (320 - im.get_width() // 2, y))
        mouse = pygame.mouse.get_pos()
        for r, txt, col in ((yes, "Leave (Y)", PEN["red"]), (no, "Stay (N)", PEN["green"])):
            up = 2 if r.collidepoint(mouse) else 0
            self.lay(self.label(txt, r.w // 2, r.h // 2, 80 + len(txt), 1, col), r.x // 2, r.y // 2 - up)

    def show(self, screen):
        """Double the picture onto the window."""
        dark = (self.clear_at - time.time()) / SAMPLE_FADE
        if dark > 0:
            self.op.put(self.s, self.op.solid((640, 360), self.op.NAVY), 0, 0, min(1.0, dark))
        pygame.transform.scale(self.s, screen.get_size(), screen)
        pygame.display.flip()


MENU_CAMP = pygame.Rect(1156, 56, 112, 36) if pygame else None       # MENU and SHOW P on the campfire screens
PROB_CAMP = pygame.Rect(1032, 56, 112, 36) if pygame else None


# ---------------------------------------------------------------------------
#  OPENING - the campfire opening (the folder opening/ next to this file)
# ---------------------------------------------------------------------------
# The opening is a separate package: opening/opening_preview.py and its assets.  It shows the forest path,
# the hand-written rules on a scrap of paper, Game Setup on the back of the paper, the walk to the campfire
# and the friends sitting down.  It hands back the choices made on the paper and the match starts at once;
# the old setup screen is not shown.  Without the folder (or with --skip-opening) the old tutorial and
# setup screen are used.
OPENING_DIR = os.path.join(SCRIPT_DIR, "opening")
OPENING_HOLD = 1.2              # --hotseat: seconds the seated scene keeps playing before it fades into the match
GREET_WORDS = ("Hello!", "Hi!", "Come on!")      # what one or two friends say when the player has sat down
GREET_TIME, GREET_LONG = 2.3, 1.4      # seconds before the question comes, and how long each word stays
FIRE_VOLUME, CRICKET_VOLUME, MUSIC_VOLUME = 0.13, 0.06, 0.30      # background sounds: 0 = silent, 1 = as loud as the files
MUSIC = 0                       # 0 = no piano; 1 to 10 = opening/assets/sounds/music/01_... to 10_... (or start with --music 5)
ACTION_WORDS, BUBBLE_WORDS = False, False      # small words with the actions and bubbles; True = on
VOICE_VOLUME, VOICES_AT_ONCE = 0.55, 2      # the small words; more than two at once would be a mess
COUNT_WORDS = False             # True = the friends say "zero, zero, seven"; False = only the claps are heard
COUNT_VOLUME, SEVEN_AT = 1.2, 0.08      # "zero" with each clap, "seven" with the choices (seconds after they are shown)
COUNT_VOICE = "ONE"             # one neutral voice says it; None = all the friends together, each with an own voice
# action: (chance that something is said, how loud, seconds after the action begins)
VOICES = {"reload": (0.6, 0.8, 0.7), "defense": (0.7, 0.8, 0.7), "reflect": (0.8, 0.9, 0.7), "shoot": (0.9, 0.9, 0.7), "bomb": (1.0, 1.0, 0.7),
          "mg": (1.0, 1.0, 0.7), "relief": (0.8, 0.8, 0.4), "shock": (0.9, 0.9, 0.1), "proud": (0.8, 0.9, 0.2), "oops": (0.9, 0.8, 0.3),
          "laugh": (0.9, 0.9, 0.2), "shrug": (0.8, 0.8, 0.2), "shoulders": (0.8, 0.8, 0.2), "scratch": (0.5, 0.6, 0.3), "around": (0.2, 0.5, 0.5),
          "duck": (0.9, 0.8, 0.2), "hit": (1.0, 1.0, 0.0), "pout": (1.0, 0.9, 0.3), "okay": (1.0, 0.9, 0.3), "happy": (0.5, 0.6, 0.4),
          "stars": (0.5, 0.5, 1.2), "marshmallow": (0.7, 0.6, 4.6), "twig": (0.4, 0.5, 1.5), "cheer": (1.0, 0.9, 0.1)}
# the shots: (file in opening/assets/sounds/, volume); "" = silent (made by sounds/make_shots.py)
SHOT_SOUNDS = {"bomb": ("bomb.wav", 1.0), "block": ("block.wav", 0.9), "out": ("out.wav", 0.9), "mg": ("mg.wav", 0.8),
               "shoot": ("shoot.wav", 0.8), "reflect": ("reflect.wav", 0.8)}      # reflect is shoot backwards
CALL_WORDS, CALL_TIME = "Time to go home!", 1.4      # after Quit a parent calls from far away on the left, then everybody stands up
LATE_GAMES = 8                  # after every 8 matches one of the friends asks whether to go home
LATE_BUTTONS = 1.0              # seconds from that question to its buttons, so that nobody clicks it away
LATE_ASK, LATE_REPLY, LATE_SURE = "It's getting late, dude.\nMaybe it's time to go?", "Let's play a few more rounds!", "Sure!"
LATE_TIMES = 1.7, 3.0          # Continue: when the friend answers, and when the next match begins
# the end of the game, in seconds after everybody begins to stand up
STAND_UP = ((0.0, 0), (0.35, 1), (0.6, 2), (0.78, 3), (0.95, 4), (1.7, 5), (1.95, 6))      # friends: (from, picture of ID_leave.png)
YOU_STAND_UP = ((0.0, 5), (0.6, 2), (0.76, 1), (0.92, 0))      # the player: pictures of YOU_walk_sit.png
YOU_WALK, YOU_STEPS = (1.0, 1.85), 8      # then the player walks away from the stump: from, to, number of pictures
YOU_PLACES = (318, 302, 104), (259, 297, 103)      # from where to where (x, y of the feet, height; at most 104); the fire stays in sight
LEAVE_UP = 24                   # these pictures are that much higher than the others
CAMERA_UP, CAMERA_HIGH = (2.2, 5.4), 430      # when the camera rises, and how many rows
SHOOTING_STAR, LEAVE_FADE, LEAVE_END = 5.9, 7.2, 8.1      # then it gets dark and the program closes
SAT_DOWN = 13.9                 # the opening's clock when the player sits
WALK_FASTER, ARRIVE_FASTER = 1.6, 1.3      # how much faster than drawn the forest path and the last steps to the stump are
READY_WAIT = 0.25               # a click or Space this soon after the question was meant for the walk, not for the question
READY_ANSWER = 0.5              # seconds from "YES!" to the start of the match, and from the answer after a match to the next one
RESTART_WORDS = ("Yes!", "Sure", "Why not?", "Let's go")      # one of them answers "Shall we restart?"
NEW_FRIENDS = True              # the friends drawn from the 2D pictures; False = the Blender friends
OPENING_FADE = 0.5              # --hotseat: seconds of the fade to the opening's deep indigo
OPENING_VEIL = (11, 14, 42)
_OPENING = {"module": None, "error": None}


_SOUNDS = {}


def play_sound(name, volume=0.8, background=False):
    """Play a sound of opening/assets/sounds/ (background: only load it); a computer without sound just stays silent."""
    if OPTS.no_sound:
        return None
    if name not in _SOUNDS:
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            if pygame.mixer.get_num_channels() < 24:     # four friends speak together, over the claps and the background
                pygame.mixer.set_num_channels(24)
            _SOUNDS[name] = pygame.mixer.Sound(os.path.join(OPENING_DIR, "assets", "sounds", name))
        except (pygame.error, OSError, NotImplementedError) as err:
            print(f"[007] no sound ({err})", file=sys.stderr)
            _SOUNDS[name] = None
    if _SOUNDS[name]:
        _SOUNDS[name].set_volume(volume)
        if volume and not background:
            _SOUNDS[name].play()
    return _SOUNDS[name]


def piano(volume):
    """Let the chosen piano piece play in a loop, or fade it out (volume 0)."""
    number = MUSIC if OPTS.music is None else OPTS.music
    folder = os.path.join(OPENING_DIR, "assets", "sounds", "music")
    names = [f for f in (os.listdir(folder) if os.path.isdir(folder) else ()) if f.startswith(f"{number:02d}_")]
    if names:
        background(2, "music/" + names[0], volume)


def background(number, name, volume):
    """Let a background sound run in a loop (volume 0: fade it out).  number = its own channel, 0 to 2."""
    sound = play_sound(name, volume or 1.0, True)
    if not sound:
        return
    pygame.mixer.set_reserved(3)                         # short sounds never take these channels
    channel = pygame.mixer.Channel(number)
    if volume and not channel.get_busy():
        channel.play(sound, loops=-1, fade_ms=1500)
    elif not volume and channel.get_busy():
        channel.fadeout(1500)


def load_opening():
    """Import opening/opening_preview.py once and return it, or None when it cannot be used."""
    if _OPENING["module"] is None and _OPENING["error"] is None:
        if not os.path.isfile(os.path.join(OPENING_DIR, "opening_preview.py")):
            _OPENING["error"] = f"no opening folder at {OPENING_DIR}"
        else:
            try:
                if OPENING_DIR not in sys.path:
                    sys.path.insert(0, OPENING_DIR)
                import opening_preview                  # the opening imports its own helper modules
                import demos
                if "paper_v21" not in demos.PAGES:      # the instruction page with the keys 1 to 6
                    demos.PAGES.insert(0, "paper_v21")
                casting = opening_preview.casting
                if (NEW_FRIENDS and casting.STYLE is None and casting.style() == "blender"
                        and os.path.isfile(os.path.join(OPENING_DIR, "data", "cast_friends.json"))):
                    casting.STYLE = "friends"           # instead of the style in cast_style.json
                _OPENING["module"] = opening_preview
            except Exception as err:                    # a broken or partial opening must not stop the game
                _OPENING["error"] = f"{type(err).__name__}: {err}"
        if _OPENING["error"]:
            print(f"[007] opening not used ({_OPENING['error']}); using the setup screen", file=sys.stderr)
    return _OPENING["module"]


def _opening_autopilot(op, g, cfg, done):
    """Scripted clicks for --autoplay: Start, Next, the number of players, Next.  The walk plays out."""
    def click(pos):
        g.mouse = pos
        g.action()
    if g.state == "TITLE" and g.age >= 4.2:
        click(op.START.center)
    elif g.state == "PAPER_FRONT" and g.age >= 0.4:
        click(op.NEXT.center)
    elif g.state == "PAPER_BACK" and g.age >= 0.4:
        if "players" not in done:
            done.add("players")
            click(op.OPTIONS["players", cfg["opponents"] + 1][0].center)
        elif g.age >= 0.9:
            click(op.NEXT.center)


def ask_ready(ctx):
    """Everybody sits: one of the friends asks "Are you ready?" and the match starts after the player's "YES!".

    The match starts with a click on the paper at the top or with Space.  The paper beside the player starts the
    sample game; afterwards both papers are here again.
    """
    view = ctx.view
    dice = random.Random(OPTS.seed)
    # first one or two friends say hello, from different sides of the fire; a press goes on to the question
    left = [pid for pid in view.slot if pid and view.trip.seats[view.slot[pid]]["base"][0] <= 319]
    right = [pid for pid in view.slot if pid and pid not in left]
    sides = [side for side in (left, right) if side]
    dice.shuffle(sides)
    words = dice.sample(GREET_WORDS, len(GREET_WORDS))
    lines = [[dice.choice(side), words[i], 0.1 + 0.7 * i, False] for i, side in enumerate(sides)][:dice.choice((1, 2, 2))]
    view.phase, t0, t = "greet", time.time(), 0.0
    while t < GREET_TIME / speed():
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                raise QuitGame
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 or e.type == pygame.KEYDOWN and key_of(e) in (pygame.K_SPACE, pygame.K_RETURN):
                t0 = -1e9
        t = time.time() - t0
        if t < GREET_TIME / speed():
            view.greet(lines, t * speed())
            view.show(ctx.screen)
            if t * speed() >= 1.1:
                snap(ctx, "00_greeting")
        ctx.clock.tick(60)
    view.phase = "ready"
    asker = dice.choice([pid for pid in view.slot if pid])
    t0, answer = time.time(), None
    while answer is None or time.time() - t0 - answer < READY_ANSWER / speed():
        t = time.time() - t0
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                raise QuitGame
            click = e.type == pygame.MOUSEBUTTONDOWN and e.button == 1
            if click and answer is None and t >= READY_WAIT and view.sample_rect().collidepoint(e.pos):
                sample_game(ctx)                       # as often as the player likes; then the question comes again
                view.phase, asker = "ready", dice.choice([pid for pid in view.slot if pid])
                t0 = time.time()
                t = 0.0
                break
            pressed = (click and view.start_rect().collidepoint(e.pos)
                       or e.type == pygame.KEYDOWN and key_of(e) in (pygame.K_SPACE, pygame.K_RETURN))
            if pressed and answer is None and t >= READY_WAIT:
                answer = t
        if OPTS.autoplay and answer is None and t >= 0.6 / speed():
            answer = t
        view.ready(asker, t, None if answer is None else t - answer)
        view.show(ctx.screen)
        if t - (answer or 0) >= 0.25 / speed():
            snap(ctx, "00_ready" if answer is None else "00_yes")
        ctx.clock.tick(60)
    view.born = time.time()                             # now the papers of the match slide in


def play_farewell(ctx):
    """After Quit: everybody stands up and the camera looks up to the stars, then the program closes.  A key or a click ends it at once."""
    t0, quiet = time.time() + CALL_TIME / speed(), 0      # t < 0: only the call from home
    try:
        while (t := (time.time() - t0) * speed()) < LEAVE_END:
            for e in pygame.event.get():
                if e.type == pygame.QUIT or t > 0.4 - CALL_TIME and (e.type == pygame.KEYDOWN or e.type == pygame.MOUSEBUTTONDOWN and e.button == 1):
                    return
            if quiet == 0 and t >= CAMERA_UP[0] + 0.6:
                quiet = 1
                background(1, "fire.wav", 0)             # the fire stays behind
            elif quiet == 1 and t >= LEAVE_END - 1.5:
                quiet = 2
                background(0, "crickets.wav", 0)
                piano(0)
            ctx.view.farewell(t)
            ctx.view.show(ctx.screen)
            snap(ctx, "07_farewell_up" if t > CAMERA_UP[1] else "07_farewell") if t > 1.2 else None
            ctx.clock.tick(60)
    except (OSError, ValueError, KeyError, pygame.error) as err:      # a missing picture must not keep the program open
        print(f"[007] farewell not shown ({err})", file=sys.stderr)


def play_opening(ctx, cfg, start="title"):
    """Play the campfire opening and return cfg with the choices made on the back of the paper.

    start is 'title' when the game starts, or 'paper_back' after a match (the paper comes out again on
    Game Setup).  The friends who sat down are kept in ctx.friends ({seat: friend id}).  Returns None when
    the opening cannot be used, so the caller falls back to the setup screen.
    """
    ctx.view = None
    op = load_opening()
    if op is None:
        return None
    get_nn()
    get_nn2()
    setup = {"difficulty": cfg["difficulty"], "timer": cfg["timer"], "fast": FAST_TIMER, "quit": True,
             "unavailable": {"neural": nn_status(), "neural2": nn2_status()}}
    try:
        g = op.Opening(start, False, seed=OPTS.seed, setup=setup)
    except Exception as err:
        print(f"[007] opening failed to start ({type(err).__name__}: {err}); using the setup screen", file=sys.stderr)
        _OPENING["module"], _OPENING["error"] = None, f"{type(err).__name__}: {err}"
        return None
    scale = max(1, ctx.screen.get_width() // 640)
    veil = pygame.Surface((W, H))
    veil.fill(OPENING_VEIL)
    seated, cursor, done, last_state = 0.0, None, set(), None
    background(0, "crickets.wav", CRICKET_VOLUME)
    piano(MUSIC_VOLUME)
    background(1, "fire.wav", 0)                        # back from the camp to the paper
    ctx.clock.tick()
    while True:
        dt = (1 / 60 if OPTS.autoplay else min(ctx.clock.tick(60) / 1000, 0.05)) * speed()
        mouse = g.mouse if OPTS.autoplay else tuple(v // scale for v in pygame.mouse.get_pos())
        if g.u is not None and 1.4 <= g.u < 13.0:       # the walk to the fire
            dt *= WALK_FASTER if g.u < 10.8 else ARRIVE_FASTER
        g.step(dt, mouse)
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                raise QuitGame
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE and g.state == "TITLE":
                    raise QuitGame                      # Esc on the title page leaves the game
                g.action(e.key)
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                g.mouse = tuple(v // scale for v in e.pos)
                g.action()
        if g.leave:                                     # "Quit game" on Game Setup
            raise QuitGame
        if OPTS.autoplay:
            _opening_autopilot(op, g, cfg, done)
        hand = g.hit() is not None
        if hand != cursor:
            cursor = hand
            try:
                pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_HAND if hand else pygame.SYSTEM_CURSOR_ARROW)
            except pygame.error:
                pass
        if g.u is not None and g.u >= 10.8:             # the camp comes into sight
            background(1, "fire.wav", FIRE_VOLUME)
        if g.u is not None and g.u >= SAT_DOWN and not cfg["hotseat"]:
            break
        pygame.transform.scale(g.render(), ctx.screen.get_size(), ctx.screen)
        if g.state == "SEATED_HOLD":                    # let the friends' idle play, then fade into the match
            seated += dt
            f = (seated - OPENING_HOLD) / OPENING_FADE
            if f > 0 and cfg["hotseat"]:
                veil.set_alpha(int(255 * min(1.0, f)))
                ctx.screen.blit(veil, (0, 0))
        if g.state != last_state:
            snap(ctx, "00_opening_" + g.state.lower())
            last_state = g.state
        pygame.display.flip()
        if g.state == "SEATED_HOLD" and seated >= OPENING_HOLD + OPENING_FADE:      # --hotseat only
            break
    try:
        pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_ARROW)
    except pygame.error:
        pass
    res = g.settings.result()
    ctx.friends = {slot: m["id"] for slot, m in g.trip.cast.members.items()}
    if not cfg["hotseat"]:
        ctx.view = CampView(op, g)
        ask_ready(ctx)
    new = dict(cfg)
    new.update(opponents=res["opponents"], difficulty=res["difficulty"], timer=res["timer"])
    return new


# ---------------------------------------------------------------------------
#  Entry points
# ---------------------------------------------------------------------------
def parse_args(argv):
    """Read the command-line options."""
    ap = argparse.ArgumentParser(description="007 - only one shall stand")
    ap.add_argument("--solve", action="store_true")
    ap.add_argument("--autoplay", action="store_true", help="scripted random 'human' (for testing)")
    ap.add_argument("--headless", action="store_true", help="use SDL's dummy video driver")
    ap.add_argument("--shots", metavar="DIR", help="save screenshots of key screens")
    ap.add_argument("--games", type=int, default=0, help="exit after this many games (testing)")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--mode", type=int, choices=(1, 2, 4), default=4, help="number of opponents")
    ap.add_argument("--difficulty", choices=("easy", "normal", "hard", "neural", "neural2"), default="normal")
    ap.add_argument("--timer", type=int, choices=(FAST_TIMER, 3, 5, 10), default=10, help=f"seconds for a choice; {FAST_TIMER} = Fast mode")
    ap.add_argument("--hotseat", action="store_true")
    ap.add_argument("--skip-tutorial", action="store_true", help="open the paper straight on Game Setup")
    ap.add_argument("--skip-opening", action="store_true", help="old tutorial and setup screen, no campfire opening")
    ap.add_argument("--music", type=int, default=None, metavar="N", help="piano piece 1 to 10, 0 = none")
    ap.add_argument("--no-sound", action="store_true", help="no crickets, no fire, no clapping")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--data-dir", metavar="DIR", help="where bot memory + game records live (default: my_games/old_bot)")
    ap.add_argument("--nn-data-dir", metavar="DIR", help="where Neural-mode game records go (default: my_games/neural_v1)")
    ap.add_argument("--nn2-data-dir", metavar="DIR", help="where Neural v2 game records go (default: my_games/neural_v2)")
    return ap.parse_args(argv)


def mode_stats(ctx, cfg):
    """Return the record summary of the chosen bot type: the network's games or the old bots' games."""
    d = cfg.get("difficulty")
    return ctx.stats_nn if d == "neural" else (ctx.stats_nn2 if d == "neural2" else ctx.stats_old)


DIFF_LABEL = {"easy": "Easy", "normal": "Normal", "hard": "Hard", "neural": "Neural v1", "neural2": "Neural v2"}


# The options in force.  Until main() reads the real command line these are the defaults, taken from
# parse_args() itself so that there is only one list of options and default values.
OPTS = parse_args([])


def retune_after_game(store):
    """Re-fit the tuned variables on all recorded games with 007-train-bot.py.

    That file is not in this repository, so here the values stay as they are; play.py re-fits them itself.

    Each call moves the values by at most one small step, so a single unusual game cannot throw them
    around.
    """
    path = os.path.join(SCRIPT_DIR, "007-train-bot.py")
    if not os.path.exists(path):
        return
    import importlib.util
    spec = importlib.util.spec_from_file_location("train007", path)
    tb = importlib.util.module_from_spec(spec)
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(tb)
    finally:
        sys.dont_write_bytecode = old
    tb.update_params(sys.modules[__name__], store, store.records(), max_step=1)


_RETUNE = {"thread": None, "done": False}


def retune_in_background(store_dir):
    """Start the after-game re-tuning in a background thread.

    The re-tuning re-scores every recorded game and takes several seconds, which would otherwise delay
    the game-over screen.  The thread works on a separate copy of this module, because the tuning
    temporarily changes module variables and a game started meanwhile must not be disturbed.  The new
    values are applied when the next game starts.  It is not a daemon thread, so quitting waits until
    the result is saved.
    """
    import importlib.util
    import threading
    old = _RETUNE["thread"]
    if old is not None and old.is_alive():
        old.join()

    def work():
        """Do the re-tuning on a separate copy of this module."""
        try:
            name = "game007_retune"
            spec = importlib.util.spec_from_file_location(name, os.path.abspath(__file__))
            g = importlib.util.module_from_spec(spec)
            sys.modules[name] = g
            spec.loader.exec_module(g)
            g.retune_after_game(g.BotStore(store_dir))
            _RETUNE["done"] = True
        except Exception as err:                         # tuning must never break the game
            print(f"[007] parameter update skipped: {err}", file=sys.stderr)

    _RETUNE["thread"] = threading.Thread(target=work, name="retune", daemon=False)
    _RETUNE["thread"].start()


def main(argv=None):
    """Start the game, or solve the 2-player table again (--solve)."""
    global OPTS
    args = parse_args(argv if argv is not None else sys.argv[1:])
    OPTS = args
    if args.seed is not None:
        random.seed(args.seed)
    if args.solve:
        return run_solve()
    if pygame is None:
        print("pygame is required to play:  pip install pygame")
        return 1
    if args.headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("007 - Only one shall stand")
    try:
        pygame.key.stop_text_input()                # keep a Chinese / other input method from swallowing the hotkeys
    except Exception:
        pass
    ctx = Ctx(screen, load_fonts(), pygame.time.Clock())
    ctx.store = BotStore(args.data_dir)
    ctx.nn_store = NeuralStore(args.nn_data_dir)       # Neural mode: records only, in my_games/neural_v1
    ctx.nn2_store = NeuralStore(args.nn2_data_dir or NN2_DATA_DIR)   # Neural v2: records only, my_games/neural_v2
    apply_params(ctx.store.load_params())              # tuned variables from the last training / game
    ctx.stats_old = BotStore.summary(ctx.store.records())
    ctx.stats_nn = BotStore.summary(ctx.nn_store.records())
    ctx.stats_nn2 = BotStore.summary(ctx.nn2_store.records())
    ctx.stats = ctx.stats_old
    cfg = {"opponents": args.mode, "difficulty": args.difficulty, "timer": args.timer,
           "hotseat": args.hotseat}
    games = 0
    try:
        get_v2p()                                   # make sure the solved table is ready
        use_opening = not args.skip_opening and load_opening() is not None
        opening_start = "paper_back" if args.skip_tutorial else "title"
        if not use_opening and not args.skip_tutorial:
            tutorial(ctx)
        while True:
            new = play_opening(ctx, cfg, opening_start) if use_opening else None
            if new is None:                             # no opening (or it failed): the old setup screen
                use_opening = False
                cfg = menu(ctx, cfg)
            else:
                cfg = new
            opening_start = "paper_back"                # after a match the paper comes out on Game Setup
            while True:
                neural2 = cfg["difficulty"] == "neural2"
                neural = cfg["difficulty"] == "neural" or neural2
                store = (ctx.nn2_store if neural2 else ctx.nn_store) if neural else ctx.store
                ctx.stats = mode_stats(ctx, cfg)               # the game-over screen shows this mode's record
                ctx.cfg = dict(cfg)
                ctx.cfg["label"] = (f"{'Testing mode' if cfg['hotseat'] else '1 vs ' + str(cfg['opponents']) + ' Bot' + ('s' if cfg['opponents'] > 1 else '')}"
                                    f"  |  {DIFF_LABEL[cfg['difficulty']]}  |  {cfg['timer']}s"
                                    + ("" if cfg["hotseat"] else f"  |  game #{ctx.stats['games'] + 1}")
                                    + "  |  Space = skip")
                if _RETUNE["done"]:                          # new values from the background retune
                    _RETUNE["done"] = False
                    apply_params(ctx.store.load_params())
                try:
                    players, rounds, history = run_match(ctx)
                except ReturnToMenu:
                    ctx.in_match = False
                    ctx.bot_names = {}
                    break
                games += 1
                rec = None
                if not cfg["hotseat"]:                       # record it and let every bot that played learn from it
                    live = alive_players(players)
                    rcfg = dict(cfg, difficulty=NN2_RECORD_DIFFICULTY if neural2 else NN_RECORD_DIFFICULTY) if neural else cfg
                    rec = make_record(store.next_id(), rcfg, len(players), history, live[0]["id"] if len(live) == 1 else None)
                    if ctx.last_mixes:
                        rec["mixes"] = ctx.last_mixes           # every bot's probabilities of every round (REPLAY)
                    try:
                        store.add_game(rec)
                    except OSError as err:
                        print(f"[007] could not save the game record / bot memory: {err}", file=sys.stderr)
                        rec = None
                    if neural2:                              # the network does not learn: record only
                        ctx.stats_nn2 = BotStore.summary(store.records())
                    elif neural:
                        ctx.stats_nn = BotStore.summary(store.records())
                    else:
                        retune_in_background(ctx.store.dir)  # takes seconds: runs in the background
                        ctx.stats_old = BotStore.summary(store.records())
                    ctx.stats = mode_stats(ctx, cfg)
                if args.games and games >= args.games:
                    return 0
                res = game_over(ctx, players, rounds, rec, late=bool(ctx.view) and games % LATE_GAMES == 0)
                while res == "replay":
                    replay_game(ctx, rec)
                    res = game_over(ctx, players, rounds, rec)
                if res == "quit":
                    if ctx.view:
                        play_farewell(ctx)
                    return 0
                if res == "menu":
                    break
    except QuitGame:
        return 0
    finally:
        pygame.quit()


if __name__ == "__main__":
    sys.exit(main())
