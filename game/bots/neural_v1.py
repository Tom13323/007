"""
NEURAL V1 - THE FIRST TRAINED NETWORK
=====================================
Every bot seat is played by the trained network neural_network_bot/neural_v1.npz (PPO self-play, trained
2026-11-13; read only, never changed).  It has ONE strength (no difficulty) and does not learn from your games.
Needs numpy (pip install numpy); without numpy or the model file the button is greyed out and everything else
works as before.

What happens in one choice (class NetBot)
    1. NNTracker    remembers what everybody has done in this game
    2. nn_encode    turns the position into 124 numbers
    3. NNNet        answers with 12 numbers, one per move (Shoot and Machine Gun: one per target)
    4. the illegal moves are removed, the rest becomes probabilities, and one move is drawn

The training (training/train_neural_v1.py) uses the same functions, so the network sees exactly the same inputs.
"""

import json
import os
import random

try:
    import numpy as np
except ImportError:  # only the Neural bots need numpy
    np = None

from ..rules import MG_COST
from ..settings import ROOT
from .old_bot import BotStore

# ============================================================================
#  NETWORK FILE
# ============================================================================
NN_MODEL_PATH = os.path.join(ROOT, "neural_network_bot", "neural_v1.npz")
NN_RECORD_DIFFICULTY = "hard"  # the name of this bot in the game records


# ============================================================================
#  INPUTS: FROM THE POSITION TO 124 NUMBERS
# ============================================================================
NN_KINDS = ["reload", "defense", "shoot", "bomb", "reflect", "mg"]
NN_LAST = ["none"] + NN_KINDS
# flat action space: 0 reload, 1 defense, 2 bomb, 3 reflect, 4-7 shoot opponent slot k, 8-11 MG opponent slot k
NN_ACT_KIND = ["reload", "defense", "bomb", "reflect"] + ["shoot"] * 4 + ["mg"] * 4
NN_PBLOCK = 23
NN_OBS_DIM = 5 * NN_PBLOCK + 9  # 124 inputs


class NNTracker:
    """The public history of one game, as every player can see it."""

    def __init__(self, n):
        """Start an empty history for n players."""
        self.last = ["none"] * n
        self.streak = [0] * n
        self.counts = [[0] * 6 for _ in range(n)]
        self.acted = [0] * n
        self.hit_by = [set() for _ in range(n)]  # who attacked this player last round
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
    f = [
        1.0,
        min(b, 12) / 12.0,
        float(b == 0),
        float(b >= 1),
        float(b >= bc),
        float(b >= MG_COST),
        float(p["has_reflect"]),
        min(tr.streak[pid], 5) / 5.0,
    ]
    oh = [0.0] * 7
    oh[NN_LAST.index(tr.last[pid])] = 1.0
    f += oh
    a = max(1, tr.acted[pid])
    f += [c / a for c in tr.counts[pid]]
    f.append(float(pid == human_pid))
    if pid == me:
        f.append(float(len(tr.hit_by[me]) > 0))  # somebody attacked me last round
    else:
        f.append(float(pid in tr.hit_by[me]))  # this opponent attacked me last round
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


# ============================================================================
#  OUTPUTS: FROM 12 NUMBERS TO ONE LEGAL MOVE
# ============================================================================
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
    """The small numpy network: hidden layers with ReLU, then the 12 action scores."""

    def __init__(self, path):
        """Load the weights saved by the training (training/train_shared.py)."""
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


# ============================================================================
#  THE BOT
# ============================================================================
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
        except Exception as err:  # a damaged file must not break the game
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
        self.last_mix = []  # [(action, target id or None, probability)] of the last choice (REPLAY)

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
        self.last_probs = sorted(agg.items(), key=lambda t: -t[1])  # for the SHOW P panel
        self.last_mix = nn_mix(p, m, order)
        return nn_decode(nn_sample(p, self.rng), order)

    def observe(self, players_before, actions):
        """Add the finished round to the public history."""
        if self.tr is None:
            self.tr = NNTracker(len(players_before))
        self.tr.update(players_before, actions)


class NeuralStore(BotStore):
    """The recorded games against a network.

    Only game_records.jsonl is written: a network does not learn from your games.
    """

    def add_game(self, rec):
        """Append one finished game to the records (nothing else is changed)."""
        os.makedirs(self.dir, exist_ok=True)
        with open(self.records_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
