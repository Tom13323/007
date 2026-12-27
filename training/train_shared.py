"""
TRAINING - WHAT BOTH NETWORKS SHARE
===================================
The rules, the old bot and everything the networks see come from the game itself, so the training plays exactly the game
you play.

    FILES              reading your recorded games, saving results to training/output/ (never to neural_network_bot/)
    PLAYERS            who can sit at the table: a network, the old bot, two copies of you
    ONE GAME           play_game() plays one game and returns what the learning seats recorded
    MODEL A OF YOU     a small network that learns to choose the moves you chose
    PPO                the network that learns, the warm start, and one learning step
"""

import json
import math
import os
import random

import numpy as np
import torch
import torch.nn as nn

from game.bots.neural_v1 import (
    NN_ACT_KIND as ACT_KIND,
    NN_KINDS as KINDS,
    nn_decode as decode,
    nn_legal_mask as legal_mask,
    nn_masked_probs as masked_probs,
    nn_sample as sample,
)
from game.bots.old_bot import ThinkingBot, bot_state_from_json
from game.rules import legal_actions, make_player, resolve_round
from game.settings import GAMES_DIR, ROOT

# ============================================================================
#  FILES
# ============================================================================

OUTPUT = os.path.join(ROOT, "training", "output")


def out_path(version, name):
    """A file of this training: training/output/VERSION/NAME."""
    path = os.path.join(OUTPUT, version, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def games(bot):
    """The games you played against 'old_bot' or 'neural_v1', as the game saves them."""
    with open(os.path.join(GAMES_DIR, bot, "game_records.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_json(data, version, name):
    """Save a result of this training as JSON."""
    with open(out_path(version, name), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)


def load_json(version, name):
    """Load a result of an earlier step."""
    with open(out_path(version, name), encoding="utf-8") as f:
        return json.load(f)


def save_net(params, path):
    """Save the weights as .npz, the format the game reads."""
    flat = {}
    for i, (W, b) in enumerate(params["hidden"]):
        flat[f"h{i}_W"], flat[f"h{i}_b"] = W, b
    flat["pi_W"], flat["pi_b"] = params["pi"]
    if params.get("v"):
        flat["v_W"], flat["v_b"] = params["v"]
    np.savez(path, **flat)


def load_net(path):
    """Load weights saved by save_net()."""
    d = np.load(path)
    hidden, i = [], 0
    while f"h{i}_W" in d:
        hidden.append((d[f"h{i}_W"], d[f"h{i}_b"]))
        i += 1
    return {"hidden": hidden, "pi": (d["pi_W"], d["pi_b"]), "v": (d["v_W"], d["v_b"]) if "v_W" in d else None}


# ============================================================================
#  PLAYERS
# ============================================================================

N_ACT = len(ACT_KIND)  # 12


def label(act, order):
    """The number of a recorded move among the 12 answers of a network."""
    k = act["action"]
    if k in ("shoot", "mg"):
        return (4 if k == "shoot" else 8) + order.index(act["target"])
    return ["reload", "defense", "bomb", "reflect"].index(k)


class NpNet:
    """A network that only plays, without PyTorch: policy (which move) and value (how good is this position)."""

    def __init__(self, params):
        """Take over the weights (see load_net)."""
        self.hidden = [(np.asarray(W, np.float32), np.asarray(b, np.float32)) for W, b in params["hidden"]]
        self.pi = tuple(np.asarray(a, np.float32) for a in params["pi"])
        self.v = tuple(np.asarray(a, np.float32) for a in params["v"]) if params.get("v") else None

    def forward(self, x):
        """Return the 12 answers for one position, and its value."""
        h = np.asarray(x, np.float32)
        for W, b in self.hidden:
            h = np.maximum(h @ W + b, 0.0)
        lg = h @ self.pi[0] + self.pi[1]
        val = float((h @ self.v[0] + self.v[1])[0]) if self.v is not None else 0.0
        return lg, val


class NetPlayer:
    """A seat played by a network.  learn=True keeps (what it saw, legal moves, move, log-probability, value) for PPO.

    encode = nn_encode or nn2_encode: what this network sees.  secured = never Defense or Reflect while every opponent has
    0 bullets.  temp and eps make it play more randomly.
    """

    def __init__(self, net, encode, temp=1.0, secured=True, eps=0.0, learn=False, tag="net"):
        """Create the player; the options are described above."""
        self.net, self.encode, self.temp, self.secured = net, encode, temp, secured
        self.eps, self.learn, self.tag = eps, learn, tag

    def decide(self, players, tr, me, human_pid, rng, rnd):
        """Choose a move, and return what has to be remembered for the learning step."""
        x, order = self.encode(players, me, tr, human_pid)
        m = np.array(legal_mask(players, me, order, self.secured))
        lg, v = self.net.forward(x)
        p = masked_probs(lg, m, self.temp)
        if self.eps > 0:
            p = (1 - self.eps) * p + self.eps * m / m.sum()
        a = sample(p, rng)
        rec = (x, m, a, math.log(max(p[a], 1e-12)), v) if self.learn else None
        return decode(a, order), rec

    def observe(self, players_before, acts):
        """Nothing to remember: the public history is kept by the game."""
        pass


class OldBotPlayer:
    """The old bot on Hard.  memory = what it knows about you (the content of botN_memory.json), or None."""

    tag = "old_bot"

    def __init__(self, pid, seed, memory=None, samples=None):
        """Create the bot for one seat, with or without its memory of you."""
        state = bot_state_from_json(memory, min(max(pid, 1), 4)) if memory else None
        self.bot = ThinkingBot(pid, "hard", rng=random.Random(seed), samples=samples, state=state)

    def decide(self, players, tr, me, human_pid, rng, rnd):
        """Choose a move as in the real game."""
        return self.bot.choose(players, rnd), None

    def observe(self, players_before, acts):
        """Let the bot see the finished round."""
        self.bot.observe(players_before, acts)


def _bb(b):
    """Group a bullet count: 0, 1, 2, 3-4, 5-9, 10+."""
    return 0 if b == 0 else 1 if b == 1 else 2 if b == 2 else 3 if b <= 4 else 4 if b <= 9 else 5


class TableHuman:
    """Model B of you: a table that counts what you did with these bullets, this last move and this Defense streak.

    It is another kind of model than the small network (model A) and is used only for checking, never for training.
    """

    ALPHA = 3.0

    def __init__(self, tables):
        """Take over the counts."""
        self.t = tables  # {"3": {key: [6 counts]}, "2": ..., "1": ..., "0": [6 counts]}
        self.tag = "human_B"

    @staticmethod
    def keys(b, last, streak):
        """The situation at three levels of detail."""
        return (f"{_bb(b)}|{last}|{min(streak, 4)}", f"{_bb(b)}|{last}", f"{_bb(b)}")

    @classmethod
    def fit(cls, examples):
        """Count your real moves."""
        t = {"3": {}, "2": {}, "1": {}, "0": [0.0] * 6}
        for b, last, streak, kind in examples:
            j = KINDS.index(kind)
            t["0"][j] += 1
            for lvl, key in zip(("3", "2", "1"), cls.keys(b, last, streak)):
                t[lvl].setdefault(key, [0.0] * 6)[j] += 1
        return cls(t)

    def kind_probs(self, b, last, streak, legal_kinds):
        """Mix the counts from the roughest to the most detailed level into probabilities of the legal moves."""
        c0 = self.t["0"]
        p = [(c0[j] + 1.0) / (sum(c0) + 6.0) for j in range(6)]
        k3, k2, k1 = self.keys(b, last, streak)
        for lvl, key in (("1", k1), ("2", k2), ("3", k3)):
            c = self.t[lvl].get(key)
            if c:
                s = sum(c)
                p = [(c[j] + self.ALPHA * p[j]) / (s + self.ALPHA) for j in range(6)]
        p = [p[j] if KINDS[j] in legal_kinds else 0.0 for j in range(6)]
        s = sum(p)
        return [q / s for q in p]

    def decide(self, players, tr, me, human_pid, rng, rnd):
        """Draw a move; a target with more bullets, or one that has just attacked, is more likely."""
        p = players[me]
        legal = legal_actions(p, players)
        kp = self.kind_probs(p["bullets"], tr.last[me], tr.streak[me], legal)
        kind = KINDS[sample(kp, rng)]
        if kind in ("shoot", "mg"):
            opps = [q for q in players if q["alive"] and q["id"] != me]
            w = [1.0 + 0.5 * q["bullets"] + (1.0 if q["id"] in tr.hit_by[me] else 0.0) for q in opps]
            s = sum(w)
            t = opps[sample([x / s for x in w], rng)]["id"]
            return {"action": kind, "target": t}, None
        return {"action": kind, "target": None}, None

    def observe(self, players_before, acts):
        """Nothing to remember."""
        pass


# ============================================================================
#  ONE GAME
# ============================================================================

CAP_ROUNDS = 60  # a game still running after 60 rounds is stopped
CAP_REWARD = -1.0  # ... and counts as a loss: with -0.2 the bot learned to stall


def play_game(ctrls, rng, tracker, human_pid=None, max_rounds=CAP_ROUNDS, count_seats=(), start=None):
    """Play one game.  ctrls = the players, one per seat; tracker = NNTracker or NN2Tracker (the public history).

    start(players, rng) may change the starting position.  Returns the winner, the rounds, whether the game was stopped,
    what the learning seats recorded with their reward, how often count_seats chose each action, and what happened to
    the seat of "you" (reloads, deaths while reloading).
    """
    n = len(ctrls)
    kinds = {k: 0 for k in KINDS}
    players = [make_player(i, f"P{i}", human=(i == human_pid)) for i in range(n)]
    setup = start(players, rng) if start else "normal"
    tr = tracker(n)
    recs = {i: [] for i, c in enumerate(ctrls) if getattr(c, "learn", False)}
    death_round = {}
    h = {"reloads": 0, "reload_deaths": 0, "death_round": None, "killed_by_mg": 0}
    rnd = 0
    while rnd < max_rounds:
        alive = [p for p in players if p["alive"]]
        if len(alive) <= 1:
            break
        rnd += 1
        pub = [dict(p) for p in players]
        acts = {}
        for p in alive:
            a, rec = ctrls[p["id"]].decide(pub, tr, p["id"], human_pid, rng, rnd)
            acts[p["id"]] = a
            if p["id"] in count_seats:
                kinds[a["action"]] += 1
            if rec is not None:
                recs[p["id"]].append(rec)
        out = resolve_round(players, acts)
        for c in ctrls:
            c.observe(pub, out["actions"])
        tr.update(pub, out["actions"])
        if human_pid is not None and human_pid in acts:
            hd = human_pid in out["deaths"]
            if acts[human_pid]["action"] == "reload":
                h["reloads"] += 1
                h["reload_deaths"] += int(hd)
            if hd:
                h["death_round"] = rnd
                h["killed_by_mg"] = int(
                    any(a["action"] == "mg" and a.get("target") == human_pid for a in out["actions"].values())
                )
        players = out["players"]
        for d in out["deaths"]:
            death_round[d] = rnd
    live = [p["id"] for p in players if p["alive"]]
    capped = len(live) > 1
    winner = live[0] if len(live) == 1 else None
    episodes = {}
    for pid, r in recs.items():
        if not r:
            continue
        if pid == winner:
            rew = 1.0
        elif pid in live:  # still alive at the cap
            rew = CAP_REWARD
        elif not live and death_round.get(pid) == rnd:
            rew = 0.0  # everybody left died together: draw
        else:
            rew = -1.0
        episodes[pid] = (r, rew)
    return {
        "winner": winner,
        "rounds": rnd,
        "capped": capped,
        "episodes": episodes,
        "n": n,
        "kinds": kinds,
        "human": h,
        "setup": setup,
    }


# ============================================================================
#  MODEL A OF YOU
# ============================================================================


class Clone(nn.Module):
    """Two layers of 64 with dropout: small, because there are only a few thousand of your moves."""

    def __init__(self, d, h=64, p=0.2):
        """Create the layers."""
        super().__init__()
        self.l1, self.l2, self.out = nn.Linear(d, h), nn.Linear(h, h), nn.Linear(h, N_ACT)
        self.drop = nn.Dropout(p)

    def forward(self, x):
        """Return the 12 answers."""
        h = self.drop(torch.relu(self.l1(x)))
        h = self.drop(torch.relu(self.l2(h)))
        return self.out(h)


def masked_nll(logits, mask, y):
    """How badly the real moves were predicted (lower = better)."""
    logits = logits.masked_fill(~mask, -1e9)
    return nn.functional.cross_entropy(logits, y)


def fit_clone(Xtr, Mtr, Ytr, Xva=None, Mva=None, Yva=None, epochs=400):
    """Fit the model.  With held-out moves (Xva ...) it stops when these are not predicted better any more."""
    model = Clone(Xtr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    best, best_ep = 1e9, 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Ytr))
        for i in range(0, len(perm), 128):
            j = perm[i : i + 128]
            loss = masked_nll(model(Xtr[j]), Mtr[j], Ytr[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if Xva is not None:
            model.eval()
            with torch.no_grad():
                vl = masked_nll(model(Xva), Mva, Yva).item()
            if vl < best - 1e-4:
                best, best_ep = vl, ep
            elif ep - best_ep > 40:
                break
    model.eval()
    return model, best, best_ep


def to_params(model):
    """The weights as numpy arrays."""
    lin = [model.l1, model.l2]
    return {
        "hidden": [(l.weight.detach().numpy().T.copy(), l.bias.detach().numpy().copy()) for l in lin],
        "pi": (model.out.weight.detach().numpy().T.copy(), model.out.bias.detach().numpy().copy()),
        "v": None,
    }


def legal_kinds(mask):
    """The kinds of move that are legal, from the 12 legal answers."""
    return {ACT_KIND[i] for i, ok in enumerate(mask) if ok}


# ============================================================================
#  PPO (proximal policy optimization)
# ============================================================================
# Play, then make moves that turned out better than expected more likely, and worse ones less likely.

# GAMMA = 1: no discount.  With 0.99 a loss far in the future looked smaller than a loss now, and the bot learned to stall.
GAMMA, LAM, CLIP, ENT, VF, LR, EPOCHS, MB, KL_STOP = 1.0, 0.95, 0.2, 0.02, 0.5, 3e-4, 4, 1024, 0.03


class Policy(nn.Module):
    """Two hidden layers of 256; answers with 12 numbers (one per move) and the value of the position."""

    def __init__(self, d, h=256):
        """Create the layers."""
        super().__init__()
        self.l1, self.l2 = nn.Linear(d, h), nn.Linear(h, h)
        self.pi, self.v = nn.Linear(h, N_ACT), nn.Linear(h, 1)

    def forward(self, x):
        """Return the 12 answers and the value."""
        h = torch.relu(self.l2(torch.relu(self.l1(x))))
        return self.pi(h), self.v(h).squeeze(-1)


def params_of(m):
    """The weights as numpy arrays."""
    t = lambda l: (l.weight.detach().numpy().T.copy(), l.bias.detach().numpy().copy())
    return {"hidden": [t(m.l1), t(m.l2)], "pi": t(m.pi), "v": t(m.v)}


def masked(logits, mask):
    """Make illegal moves impossible."""
    return logits.masked_fill(~mask, -1e9)


def imitate(model, X, M, Y, train, held_out):
    """Warm start: learn the old bot's real decisions (what it saw X, legal moves M, its move Y).

    Stops when the held-out decisions are not predicted better any more, and keeps the best state.
    """
    Xt, Mt, Yt = (torch.tensor(a[train]) for a in (X, M, Y))
    Xv, Mv, Yv = (torch.tensor(a[held_out]) for a in (X, M, Y))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    best, best_state, best_ep = 1e9, None, 0
    for ep in range(1, 201):
        model.train()
        perm = torch.randperm(len(Yt))
        for i in range(0, len(perm), 256):
            j = perm[i : i + 256]
            loss = nn.functional.cross_entropy(masked(model(Xt[j])[0], Mt[j]), Yt[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            lv = masked(model(Xv)[0], Mv)
            vl = nn.functional.cross_entropy(lv, Yv).item()
            acc = (lv.argmax(-1) == Yv).float().mean().item()
        if vl < best - 1e-4:
            best, best_ep, best_acc = vl, ep, acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif ep - best_ep > 20:
            break
    model.load_state_dict(best_state)
    return {
        "train_decisions": int(train.sum()),
        "heldout_decisions": int(held_out.sum()),
        "heldout_loss": best,
        "heldout_top1": best_acc,
        "epochs": best_ep,
    }


def gae(ep, time_cost):
    """How much better every move of one game was than expected (advantage), and the target for the value."""
    X, M, A, LP, VV, rew = ep
    T = len(A)
    adv = np.zeros(T, np.float32)
    nxt_v, nxt_a = 0.0, 0.0
    for t in range(T - 1, -1, -1):
        r = -time_cost + (rew if t == T - 1 else 0.0)
        delta = r + GAMMA * nxt_v - VV[t]
        nxt_a = delta + GAMMA * LAM * nxt_a
        adv[t] = nxt_a
        nxt_v = VV[t]
    return adv, adv + VV


def ppo_update(model, opt, eps, time_cost, anchor, value_only=False, ref=None):
    """Make moves that turned out better than expected more likely, and worse ones less likely.

    eps = the recorded games; ref = the network after the warm start; anchor = how strongly the bot is held near it.
    value_only: the first time only the value is learned.
    """
    X = torch.tensor(np.concatenate([e[0] for e in eps]))
    M = torch.tensor(np.concatenate([e[1] for e in eps]))
    A = torch.tensor(np.concatenate([e[2] for e in eps]))
    LP = torch.tensor(np.concatenate([e[3] for e in eps]))
    ga = [gae(e, time_cost) for e in eps]
    ADV = torch.tensor(np.concatenate([a for a, _ in ga]))
    RET = torch.tensor(np.concatenate([r for _, r in ga]))
    ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
    N = len(A)
    st = {"samples": N, "kl": 0.0, "clipfrac": 0.0, "entropy": 0.0, "vloss": 0.0, "epochs": 0}
    for epoch in range(EPOCHS if not value_only else 8):
        perm = torch.randperm(N)
        kls = []
        for i in range(0, N, MB):
            j = perm[i : i + MB]
            logits, v = model(X[j])
            dist = torch.distributions.Categorical(logits=masked(logits, M[j]))
            nlp = dist.log_prob(A[j])
            ratio = torch.exp(nlp - LP[j])
            vloss = ((v - RET[j]) ** 2).mean()
            ent = dist.entropy().mean()
            if value_only:
                loss = VF * vloss
            else:
                pg = -torch.min(ratio * ADV[j], ratio.clamp(1 - CLIP, 1 + CLIP) * ADV[j]).mean()
                loss = pg + VF * vloss - ENT * ent
                if ref is not None and anchor > 0:  # stay close to the old bots' style
                    with torch.no_grad():
                        lq = torch.log_softmax(masked(ref(X[j])[0], M[j]), -1)
                    lp = torch.log_softmax(masked(logits, M[j]), -1)
                    kl_ref = (lp.exp() * (lp - lq)).masked_fill(~M[j], 0.0).sum(-1).mean()
                    loss = loss + anchor * kl_ref
                    st["kl_ref"] = kl_ref.item()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            with torch.no_grad():
                kls.append((LP[j] - nlp).mean().item())
                st["clipfrac"] = ((ratio - 1).abs() > CLIP).float().mean().item()
                st["entropy"], st["vloss"] = ent.item(), vloss.item()
        st["kl"], st["epochs"] = float(np.mean(kls)), epoch + 1
        if not value_only and st["kl"] > KL_STOP:
            break
    return st
