"""
THE OLD BOT (Easy, Normal, Hard)
================================
It calculates its moves and learns from your games.  The design in plain words: Bot description.md.

How the bot decides (class ThinkingBot)
    Layer 1  Two players: the game is solved.  Value iteration over all 676 positions (bullets 0-12 each,
             Reflect yes / no each); each position's round is a zero-sum matrix game, solved by linear
             programming (solve_matrix_game).  The resulting values are embedded at the end of this file
             (_V2P_B64); duel_solution() turns them into the equilibrium mix of actions for the position.
    Layer 2  Opponent model (class OppMemory): how often each opponent does what, by bullets, by last
             move and by Defense streak (starting guess: a human defends again 50 / 33 / 15 / 5 % of
             the time after 1 / 2 / 3 / 4+ Defenses in a row).  In a duel the bot exploits this model
             but never gives up more than `tol` of the equilibrium value.
    Layer 3  Three or more players: Monte-Carlo look-ahead.  Sample the other players' moves from
             their models, try every own action with the real rules engine, score the positions with
             eval_state() and pick with a softmax.
    Difficulty (ThinkingBot.LEVELS): Easy = equilibrium + 35 % random mistakes, no exploiting;
             Normal = 3 % mistakes, medium exploiting; Hard = no mistakes, strong exploiting.

Learning between games (folder my_games/old_bot/)
    game_records.jsonl   every finished game, one per line (also used by REPLAY)
    botN_memory.json     one per bot seat: long-term model of the human + win / loss lessons
                         (apply_record).  Seat 1 plays in 2-, 3- and 5-player games, seat 2 in 3 and 5,
                         seats 3 and 4 only in 5-player games.
    tuned_params.json    two model parameters, re-fitted by update_params() after every game

Sections of this file
    LAYER 1 - TWO-PLAYER GAME              the solved game
    LAYER 2 - OPPONENT MODEL               what the bot knows about your habits
    LEARNING FROM RESULTS                  moves that lost become less likely
    LAYER 1+2+3 - THE BOT                  class ThinkingBot
    PERMANENT BOT MEMORY + GAME RECORDS    what is saved between games
    TUNING AFTER EVERY GAME                the two numbers that are set again
    SOLVED TABLE                           the 676 values
"""

import base64
import json
import math
import os
import random
import time
import zlib
from array import array
from collections import defaultdict

from ..rules import MG_COST, legal_actions, make_player, resolve_round


# ============================================================================
#  LAYER 1 - TWO-PLAYER GAME: MATRIX-GAME SOLVER AND THE SOLVED VALUES
# ============================================================================
# The values come from training/train_old_bot.py (value iteration); this file only looks them up.
def solve_matrix_game(A):
    """Solve a zero-sum matrix game by linear programming and return both optimal mixes and its value.

    A[i][j] is the payoff to the row player, who maximises.  The function uses a pure-Python simplex
    method with Bland's rule and returns (row mix, column mix, value of the game).
    """
    m, n = len(A), len(A[0])
    lo = min(min(r) for r in A)
    shift = 1.0 - lo  # make every entry >= 1
    T = [[A[i][j] + shift for j in range(n)] + [1.0 if k == i else 0.0 for k in range(m)] + [1.0] for i in range(m)]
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


CAP = 12  # bullets above this are treated as CAP inside the solved table
GAMMA = 0.985  # tiny discount: prefer winning sooner, makes cycles converge
# Bullet bonus, used only during play: for every round the bot has just defended in a row (at most
# STREAK_K_CAP rounds), a round in which nobody dies is worth an extra
#     STREAK_K * (my bullet change - their bullet change)        (zero-sum, so the game stays solvable)
# The longer the bot hides without hurting anybody, the more it needs ammunition.  The solved table
# itself has no bullet bonus: tests with 400-game matches showed that any bonus there makes the bot
# waste its Reflect early, so the table stays the true-game equilibrium.
STREAK_K = 0.04
STREAK_K_CAP = 3
V2P_SCALE = 2.0  # packed-table scale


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
    shape = (q[0]["bullets"] - b1) - (q[1]["bullets"] - b2)  # bullet swing this round
    return ("S", s2idx(q[0]["bullets"], q[1]["bullets"], q[0]["has_reflect"], q[1]["has_reflect"]), shape)


def unpack_table(b64):
    """Turn the embedded text back into the value table."""
    arr = array("h")
    arr.frombytes(zlib.decompress(base64.b64decode(b64)))
    return [v / 30000.0 * V2P_SCALE for v in arr]


_V2P = None
_DUEL_CACHE = {}


def get_v2p():
    """Return the solved 2-player value table, loading it on first use.

    It was calculated once by training/train_old_bot.py and is stored in _V2P_B64.
    """
    global _V2P
    if _V2P is None:
        _V2P = unpack_table(_V2P_B64)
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
# What each opponent did so far, counted by situation.  Older moves count less.
def bucket(b):
    """Group a bullet count into one of 6 bands so that habits can be counted with little data.

    The bands are 0, 1-2, 3-5, 6-8, 9 and 10+.
    """
    return 0 if b == 0 else 1 if b <= 2 else 2 if b <= 5 else 3 if b <= 8 else 4 if b == 9 else 5


STREAK_PRIOR = {
    1: 0.50,
    2: 0.33,
    3: 0.15,
    4: 0.05,
}  # P(opponent defends AGAIN | it has defended d rounds in a row; 4 = "4 or more")
STREAK_PRIOR_WEIGHT = 6.0  # the prior is worth this many observations; real data takes over as it accumulates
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
        return {
            "decay": self.DECAY,
            "c0": r4(self.c0),
            "c1": {str(k): r4(v) for k, v in self.c1.items()},
            "c2": {f"{k[0]}|{k[1]}": r4(v) for k, v in self.c2.items()},
            "cs": {str(k): r4(v) for k, v in self.cs.items()},
            "tgt": {str(k): round(v, 4) for k, v in self.tgt.items()},
        }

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
    if "mg" in names:  # 10+ bullets: it will fire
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
# After a loss the bot's late moves become a little less likely in the same situation, after a win a little more.
LEARN_BETA = 0.35  # a learned factor never moves an action's probability by more than +-35 %
LEARN_K = 6.0  # shrinkage: a situation needs real evidence before it counts
LEARN_RECENCY = 0.85  # the last decisions of a game get the blame / credit (weight 0.85 ** rounds-from-the-end)
LEARN_GAME_DECAY = 0.98  # old games fade slowly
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
        self.t = {}  # key -> action -> [sum of advantage x weight, sum of weight]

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
# One opponent left: the solved game, leaning towards your habits.  More opponents: look one round ahead.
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
        "easy": dict(tau=0.45, mistake=0.35, exploit=0.0, tol=0.0, samples=60),
        "normal": dict(tau=0.12, mistake=0.03, exploit=0.5, tol=0.12, samples=100),
        "hard": dict(tau=0.05, mistake=0.0, exploit=0.85, tol=0.30, samples=160),
    }
    PATTERN_ROUNDS = 8.0  # the 50/33/15/5 streak prior counts as this many observations when exploiting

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
        self.last_mix = []  # [(action, target id or None, probability)] of the last choice (REPLAY)
        self.my_streak = 0  # how many rounds in a row THIS bot has defended
        self.state = state
        if state is not None:  # earlier games = a frozen base; the new game is analysed on top of it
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
        fac = self._learn_factors(me, [opp], la)  # lessons from won / lost games (bounded +-35 %)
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
        prior["reload"] /= 1.0 + 0.6 * crowd
        prior["defense"] *= 1.0 + 0.3 * crowd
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
            prior, _ = apply_streak(prior, mem.streak, mem, human_rest(names, e2, n2))  # defense streak 50/33/15/5 %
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
            for a, t, p in dist:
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
        for a, t in cands:
            tot = 0.0
            for prof in profiles:
                acts = dict(prof)
                acts[me["id"]] = {"action": a, "target": t}
                tot += eval_state(resolve_round(players, acts)["players"], me["id"])
            ev.append(tot / len(profiles))
        probs = softmax(ev, cfg["tau"])
        fac = self._learn_factors(me, opps, {a for a, _ in cands})  # lessons from won / lost games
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
# Every finished game is saved, and every bot seat that played learns from it.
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
    return {
        "slot": slot,
        "modes": list(SLOT_MODES[slot]),
        "games": 0,
        "wins": 0,
        "losses": 0,
        "draws": 0,
        "human": OppMemory(decay=1.0),
        "learn": DecisionStats(),
    }


def bot_state_to_json(st):
    """Convert a bot seat's memory to JSON."""
    return {
        "version": 1,
        "slot": st["slot"],
        "modes_players": st["modes"],
        "games": st["games"],
        "bot_wins": st["wins"],
        "bot_losses": st["losses"],
        "draws": st["draws"],
        "human_model": st["human"].to_json(),
        "decision_stats": st["learn"].to_json(),
    }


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
    used after every game and by training/train_old_bot.py, so both give identical results.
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
    hs = 0  # the human's defense streak (for the situation key)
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
        w = weight * (LEARN_RECENCY**j)
        ls.add(key, action, adv * w, w)
    if not sim:
        st["games"] += 1
        st["wins"] += res > 0
        st["losses"] += res < 0
        st["draws"] += res == 0
    return True


def make_record(rec_id, cfg, n, history, winner):
    """Build the record of a finished game that is saved and can be replayed."""
    return {
        "v": 1,
        "id": rec_id,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n": n,
        "mode": n - 1,
        "difficulty": cfg.get("difficulty", "normal"),
        "timer": cfg.get("timer", 10),
        "winner": winner,
        "rounds": [
            {str(pid): {"action": a["action"], "target": a.get("target")} for pid, a in r.items()} for r in history
        ],
    }


class BotStore:
    """Read and write the bots' memory files and the game records.

    The folder holds bot1_memory.json ... bot4_memory.json, game_records.jsonl (one game per line)
    and tuned_params.json.
    """

    def __init__(self, folder):
        """Use the given folder."""
        self.dir = folder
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
                            pass  # skip a damaged line, keep the rest
        except OSError:
            pass
        return out

    def next_id(self):
        """Return the number of the next game record."""
        return len(self.records()) + 1

    # ---- tuned variables (written by update_params after every game) ------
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
#  TUNING AFTER EVERY GAME
# ============================================================================
# Two numbers are fitted again on YOUR recorded games only (no simulated games):
#    STREAK_PRIOR_WEIGHT : how many observations the 50/33/15/5 % prior is worth
#                          -> picked by how well the model predicts your next move
#    PATTERN_ROUNDS      : how strongly the bot exploits the streak pattern
#                          -> picked by the bot's expected payoff against your real 1-v-1 moves
# Both scores are "prequential": game k is judged with a model built from games 1..k-1 only
# (plus the rounds already played in game k), exactly as the game uses its memory.
GRID_W = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0]
GRID_R = [0.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0]
MIN_MOVES = 100  # your moves needed before the prediction score may change STREAK_PRIOR_WEIGHT
MIN_DUELS = 50  # 1-v-1 decisions needed before the payoff score may change PATTERN_ROUNDS
MIN_GAIN_LOSS = 0.0005  # log-loss improvement needed to move away from the current value
MIN_GAIN_PAYOFF = 0.002  # payoff improvement needed to move away from the current value


def predict_human(mem, bullets, legal):
    """What the bot's model of you says about your next move (the clone in training/train_old_bot.py uses it too)."""
    emp, n = mem.dist(bullets, legal, merge_bomb=False)
    p = dict(emp) if emp else {a: 1.0 for a in legal}
    s = sum(p.values())
    p = {a: w / s for a, w in p.items()}
    p, _ = apply_streak(p, mem.streak, mem, human_rest(legal, emp, n))
    return p


def score_prediction(records, w):
    """Mean log-loss (lower = better) of the predicted next move of the human; also the uniform guess for reference."""
    global STREAK_PRIOR_WEIGHT
    old = STREAK_PRIOR_WEIGHT
    STREAK_PRIOR_WEIGHT = w
    try:
        st = new_bot_state(1)
        loss = uni = 0.0
        cnt = 0
        for rec in records:
            mem = OppMemory()
            mem.attach_base(st["human"])
            players = [make_player(i, f"P{i}", i == 0) for i in range(rec["n"])]
            for rd in rec["rounds"]:
                acts = {int(k): v for k, v in rd.items()}
                h = players[0]
                if h["alive"] and 0 in acts:
                    legal = legal_actions(h, players)
                    a = acts[0]["action"]
                    p = predict_human(mem, h["bullets"], legal)
                    if a in p:
                        loss -= math.log(max(p[a], 1e-4))
                        uni += math.log(len(legal))
                        cnt += 1
                    mem.update(h["bullets"], a, acts[0].get("target"))
                players = resolve_round(players, acts)["players"]
            apply_record(st, rec)
        return (loss / cnt, uni / cnt, cnt) if cnt else (None, None, 0)
    finally:
        STREAK_PRIOR_WEIGHT = old


def score_payoff(records, pr):
    """Mean payoff (higher = better) of the Hard bot's mix against your REAL move in every 1-v-1 decision."""
    old = ThinkingBot.PATTERN_ROUNDS
    ThinkingBot.PATTERN_ROUNDS = pr
    try:
        states = {s: new_bot_state(s) for s in range(1, MAX_SLOT + 1)}
        tot, cnt = 0.0, 0
        for rec in records:
            n = rec["n"]
            bots = {i: ThinkingBot(i, "hard", random.Random(1), state=states[i]) for i in range(1, n)}
            players = [make_player(i, f"P{i}", i == 0) for i in range(n)]
            for rnd, rd in enumerate(rec["rounds"], 1):
                acts = {int(k): v for k, v in rd.items()}
                pub = [dict(p) for p in players]
                live = [p for p in players if p["alive"]]
                if len(live) == 2 and players[0]["alive"] and 0 in acts:
                    pid = next(p["id"] for p in live if p["id"] != 0)
                    b = bots[pid]
                    b.choose(pub, rnd)
                    mix = dict(b.last_probs)
                    la, lo, _, _, _, A = duel_solution(pub[pid], pub[0], b.my_streak)
                    ha = acts[0]["action"]
                    ha = "shoot" if ha == "bomb" else ha
                    if ha in lo:
                        j = lo.index(ha)
                        tot += sum(mix.get(a, 0.0) * A[i][j] for i, a in enumerate(la))
                        cnt += 1
                out = resolve_round(players, acts)
                for b in bots.values():
                    b.observe(pub, out["actions"])
                players = out["players"]
            for s in range(1, n):
                apply_record(states[s], rec)
        return (tot / cnt, cnt) if cnt else (None, 0)
    finally:
        ThinkingBot.PATTERN_ROUNDS = old


def _move(grid, cur, best, max_step):
    """Jump to `best`, or (max_step given) move at most that many grid steps from `cur` towards it."""
    ic = min(range(len(grid)), key=lambda i: abs(grid[i] - cur))
    ib = grid.index(best)
    if max_step is not None:
        ib = ic + max(-max_step, min(max_step, ib - ic))
    return grid[ib]


def update_params(store, records, max_step=None):
    """
    Re-fit STREAK_PRIOR_WEIGHT and PATTERN_ROUNDS on all recorded games and save them to
    tuned_params.json.  The game calls this after every game with max_step=1 (one grid step
    at most, so a single odd game cannot throw the values around); the trainer calls it with a full jump.
    Too little data (see MIN_MOVES / MIN_DUELS) or no clear gain = the value stays as it is.
    """
    global STREAK_PRIOR_WEIGHT
    params = store.load_params()
    cur_w, cur_r = params["STREAK_PRIOR_WEIGHT"], params["PATTERN_ROUNDS"]
    entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "games": len(records)}
    new_w, new_r = cur_w, cur_r
    gw = sorted(set(GRID_W + [cur_w]))
    sc = {w: score_prediction(records, w) for w in gw}
    moves = sc[cur_w][2]
    entry.update(moves=moves, uniform_loss=sc[cur_w][1])
    if moves >= MIN_MOVES:
        best = min(gw, key=lambda w: sc[w][0])
        if sc[cur_w][0] - sc[best][0] >= MIN_GAIN_LOSS:
            new_w = _move(gw, cur_w, best, max_step)
        entry["pred_loss"] = sc[new_w][0]
    STREAK_PRIOR_WEIGHT = new_w
    try:
        gr = sorted(set(GRID_R + [cur_r]))
        ps = {r: score_payoff(records, r) for r in gr}
        duels = ps[cur_r][1]
        entry["duels"] = duels
        if duels >= MIN_DUELS:
            best = max(gr, key=lambda r: ps[r][0])
            if ps[best][0] - ps[cur_r][0] >= MIN_GAIN_PAYOFF:
                new_r = _move(gr, cur_r, best, max_step)
            entry["payoff"] = ps[new_r][0]
    finally:
        STREAK_PRIOR_WEIGHT = cur_w
    entry.update(STREAK_PRIOR_WEIGHT=new_w, PATTERN_ROUNDS=new_r)
    params.update(STREAK_PRIOR_WEIGHT=new_w, PATTERN_ROUNDS=new_r)
    params["history"] = (params.get("history", []) + [entry])[-50:]
    store.save_params(params)
    return params


# ============================================================================
#  SOLVED TABLE
# ============================================================================
# Solved table: (b1,b2,r1,r2) -> value for player 1, made by training/train_old_bot.py.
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
