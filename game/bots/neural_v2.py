"""
NEURAL V2 - THE SECOND TRAINED NETWORK
======================================
Every bot seat is played by the second network neural_network_bot/neural_v2.npz (PPO league training, 600,000
games, trained 2026-12-19; read only).  It sees 154 inputs instead of 124: Defense streak s/(s+5), round r/(r+20),
and each player's recent moves with older rounds fading by 0.93 per round.

What is the same as v1 is imported from neural_v1.py: the opponent order, the legal-move mask, decoding a move,
the network class and the sampling.  Without numpy or the model file only the button Neural v2 is greyed out.
"""

import os
import random

from ..rules import MG_COST
from ..settings import ROOT
from .neural_v1 import (
    NNNet,
    NNTracker,
    NN_ACT_KIND,
    NN_KINDS,
    NN_LAST,
    nn_decode,
    nn_legal_mask,
    nn_masked_probs,
    nn_mix,
    nn_opp_order,
    nn_sample,
    np,
)

# ============================================================================
#  NETWORK FILE AND INPUT SETTINGS
# ============================================================================
NN2_MODEL_PATH = os.path.join(ROOT, "neural_network_bot", "neural_v2.npz")
NN2_RECORD_DIFFICULTY = "neural_v2"  # the name of this bot in the game records
NN2_RECENT_DECAY = 0.93  # recent moves: older rounds fade by this factor per round
NN2_STREAK_K = 5.0  # Defense streak input s / (s + 5)
NN2_ROUND_K = 20.0  # round input r / (r + 20)
NN2_PBLOCK = 29
NN2_OBS_DIM = 5 * NN2_PBLOCK + 9  # 154 inputs


# ============================================================================
#  INPUTS: FROM THE POSITION TO 154 NUMBERS
# ============================================================================
class NN2Tracker(NNTracker):
    """The v1 public history plus each player's recent moves."""

    def __init__(self, n):
        """Start an empty history for n players."""
        super().__init__(n)
        self.recent = [[0.0] * 6 for _ in range(n)]  # fading move counts (0.93 per round)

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
    f = [
        1.0,
        min(b, 12) / 12.0,
        float(b == 0),
        float(b >= 1),
        float(b >= bc),
        float(b >= MG_COST),
        float(p["has_reflect"]),
        s / (s + NN2_STREAK_K),
    ]
    oh = [0.0] * 7
    oh[NN_LAST.index(tr.last[pid])] = 1.0
    f += oh
    a = max(1, tr.acted[pid])
    f += [c / a for c in tr.counts[pid]]  # whole-game move shares
    rs = sum(tr.recent[pid])
    f += [c / rs for c in tr.recent[pid]] if rs > 0 else [0.0] * 6  # recent move shares
    f.append(float(pid == human_pid))
    if pid == me:
        f.append(float(len(tr.hit_by[me]) > 0))  # somebody attacked me last round
    else:
        f.append(float(pid in tr.hit_by[me]))  # this opponent attacked me last round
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


# ============================================================================
#  THE BOT
# ============================================================================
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
        except Exception as err:  # a damaged file must not break the game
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
        self.last_mix = []  # [(action, target id or None, probability)] of the last choice (REPLAY)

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
        self.last_probs = sorted(agg.items(), key=lambda t: -t[1])  # for the SHOW P panel
        self.last_mix = nn_mix(p, m, order)
        return nn_decode(nn_sample(p, self.rng), order)

    def observe(self, players_before, actions):
        """Add the finished round to the public history."""
        if self.tr is None:
            self.tr = NN2Tracker(len(players_before))
        self.tr.update(players_before, actions)
