"""
TRAINING - NEURAL V2
====================
How and why: game/bots/Bot description.md.  Run the steps one after the other:

    python -m training.train_neural_v2 player_models    step 1: models of you, from your games against the old bot and v1
    python -m training.train_neural_v2 train            step 2: 1200 x 500 = 600,000 games (2.6 hours with 16 processes)
    python -m training.train_neural_v2 retest           step 3: the best four versions again, 1,000 games each
    python -m training.train_neural_v2 train --smoke    a very small run to test the code

New compared with v1: a "you" who defends for a very long time (TurtlePlayer), random starting positions, an old bot
that already knows you, and six checks before a version may be chosen.

Sections of this file
    SETTINGS              command line options and training constants
    STEP 1                models A and B from your normal games, and your real Defense runs (turtle_stats)
    WHO SITS WHERE        the old bot, the turtle and v1 as players; the seats of training and test games
    STEP 2                the six checks, and the training itself
    STEP 3                testing the best versions again
Results go to training/output/neural_v2/ and never replace the network of the game.
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import random
import time
from collections import Counter

import numpy as np
import torch

from game.bots.neural_v1 import NN_MODEL_PATH, NNTracker, nn_encode
from game.bots.neural_v2 import NN2_OBS_DIM as OBS_DIM, NN2Tracker, nn2_encode
from game.bots.old_bot import BotStore, apply_params
from game.rules import legal_actions, make_player, resolve_round
from game.settings import GAMES_DIR

from .train_shared import (
    ACT_KIND,
    CAP_REWARD,
    CAP_ROUNDS,
    ENT,
    GAMMA,
    KINDS,
    LR,
    N_ACT,
    NetPlayer,
    NpNet,
    OldBotPlayer,
    Policy,
    TableHuman,
    decode,
    fit_clone,
    games,
    imitate,
    label,
    legal_kinds,
    legal_mask,
    load_json,
    load_net,
    masked_probs,
    out_path,
    params_of,
    play_game,
    ppo_update,
    sample,
    save_json,
    save_net,
    to_params,
)

# ============================================================================
#  SETTINGS
# ============================================================================

ap = argparse.ArgumentParser(description="training of Neural v2")
ap.add_argument("step", choices=("player_models", "train", "retest"))
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--iters", type=int, default=1200)
ap.add_argument("--games", type=int, default=500)
ap.add_argument("--workers", type=int, default=16)
ap.add_argument("--eval-every", type=int, default=50)
ap.add_argument("--eval-games", type=int, default=200)
ap.add_argument("--final-games", type=int, default=1000)
ap.add_argument("--anchor", type=float, default=0.15, help="KL penalty toward the network after the warm start")
ap.add_argument("--threads", type=int, default=8)
ARGS = ap.parse_args() if __name__ == "__main__" else None


TIME_COST = 0.015  # every round costs 0.015 (v1: 0.01); with 0.15 the games got short and the bot weaker
SNAP_EVERY, POOL_MAX = 20, 20  # every 20 rounds a copy joins the older opponents, at most 20
MODE_W = {2: 0.13, 3: 0.27, 5: 0.60}
# what a version must reach to be chosen (see passes): games stopped, tolerance, long walls killed, Machine Gun at 10 to 0
MAX_STALL, TOL, WALL_KILL_MIN, MG_MIN = 0.10, 0.02, 0.80, 0.95

# ============================================================================
#  STEP 1: MODELS OF YOU
# ============================================================================

TURTLE_RUN = 15  # so many Defenses in a row make it a turtle game


def load_all():
    """All games in the order they were played, each with the bot it was played against."""
    recs = [dict(r, _src=bot) for bot in ("old_bot", "neural_v1") for r in games(bot)]
    recs.sort(key=lambda r: r["time"])
    return recs


def longest_run(rec):
    """The longest Defense run of yours in one game."""
    best = cur = 0
    for rd in rec["rounds"]:
        a = rd.get("0")
        if a is None:
            continue
        cur = cur + 1 if a["action"] == "defense" else 0
        best = max(best, cur)
    return best


def replay(recs):
    """Play the recorded games again: your moves, the old bot's moves, and your long Defense runs."""
    hum, bot, mism = [], [], 0
    runs = []  # (length, mean bullets, exit action) of your runs of 5+
    for gi, rec in enumerate(recs):
        n = rec["n"]
        players = [make_player(i, f"P{i}", human=(i == 0)) for i in range(n)]
        tr = NN2Tracker(n)
        cur, bl = 0, []
        for rd in rec["rounds"]:
            acts = {int(k): {"action": v["action"], "target": v.get("target")} for k, v in rd.items()}
            for pid, a in acts.items():
                if not players[pid]["alive"]:
                    continue
                x, order = nn2_encode(players, pid, tr, 0)
                try:
                    y = label(a, order)
                except (ValueError, IndexError):
                    continue
                if pid == 0:
                    m = legal_mask(players, pid, order, secured=False)
                    if m[y]:
                        hum.append((gi, x, m, y, players[pid]["bullets"], tr.last[pid], tr.streak[pid], a["action"]))
                elif rec["_src"] == "old_bot":  # only the old bot's moves
                    m = legal_mask(players, pid, order, secured=True)
                    if m[y]:
                        bot.append((gi, x, m, y))
            if 0 in acts:
                if acts[0]["action"] == "defense":
                    cur += 1
                    bl.append(players[0]["bullets"])
                else:
                    if cur >= 5:
                        runs.append((cur, sum(bl) / len(bl), acts[0]["action"]))
                    cur, bl = 0, []
            out = resolve_round(players, acts)
            tr.update(players, out["actions"])
            players = out["players"]
        live = [p["id"] for p in players if p["alive"]]
        w = live[0] if len(live) == 1 else None
        mism += int(w != rec["winner"])
    return hum, bot, runs, mism


def fit_player_models():
    """Fit both models, judge them on the newest 20 % of your normal games, and collect your long Defense runs."""
    random.seed(0)
    recs = load_all()
    G = len(recs)
    turtle_games = {gi for gi, r in enumerate(recs) if longest_run(r) >= TURTLE_RUN}
    hum, bot, runs, mism = replay(recs)
    normal = [h for h in hum if h[0] not in turtle_games]
    keep_games = sorted({h[0] for h in normal})
    cut_g = keep_games[int(round(len(keep_games) * 0.8))]  # oldest 80 % of the normal games
    tr = [h for h in normal if h[0] < cut_g]
    va = [h for h in normal if h[0] >= cut_g]
    print(f"games {G} (turtle games left out of the model of you: {len(turtle_games)}), replay mismatches {mism}")
    print(
        f"your decisions: all {len(hum)}, normal play {len(normal)} (fit {len(tr)}, judge {len(va)}); "
        f"old-bot decisions for the warm start {len(bot)}"
    )

    def T(rows):
        return (
            torch.tensor(np.array([r[1] for r in rows]), dtype=torch.float32),
            torch.tensor(np.array([r[2] for r in rows]), dtype=torch.bool),
            torch.tensor([r[3] for r in rows], dtype=torch.long),
        )

    Xtr, Mtr, Ytr = T(tr)
    Xva, Mva, Yva = T(va)
    torch.manual_seed(0)
    _, best, best_ep = fit_clone(Xtr, Mtr, Ytr, Xva, Mva, Yva)
    torch.manual_seed(0)
    probe, _, _ = fit_clone(Xtr, Mtr, Ytr, epochs=best_ep)
    netA = NpNet(to_params(probe))
    tab = TableHuman.fit([(r[4], r[5], r[6], r[7]) for r in tr])
    llA = llB = llU = 0.0
    for r in va:
        p = masked_probs(netA.forward(r[1])[0], np.array(r[2]))
        llA -= math.log(max(sum(p[i] for i in range(N_ACT) if ACT_KIND[i] == r[7]), 1e-12))
        ks = legal_kinds(r[2])
        llB -= math.log(max(tab.kind_probs(r[4], r[5], r[6], ks)[KINDS.index(r[7])], 1e-12))
        llU -= math.log(1.0 / len(ks))
    llA, llB, llU = llA / len(va), llB / len(va), llU / len(va)
    print(
        f"held-out move log-loss (lower = better): model A {llA:.3f} | table B {llB:.3f} | uniform {llU:.3f} "
        f"(best epoch {best_ep})"
    )

    Xall, Mall, Yall = T(normal)
    torch.manual_seed(0)
    final, _, _ = fit_clone(Xall, Mall, Yall, epochs=best_ep)
    save_net(to_params(final), out_path("neural_v2", "player_model_A.npz"))
    tabB = TableHuman.fit([(r[4], r[5], r[6], r[7]) for r in normal])
    save_json(tabB.t, "neural_v2", "player_model_B.json")

    old_games = sorted({b[0] for b in bot})
    cut_b = old_games[int(round(len(old_games) * 0.8))]
    np.savez(
        out_path("neural_v2", "old_bot_decisions.npz"),
        g=np.array([b[0] for b in bot]),
        X=np.array([b[1] for b in bot], np.float32),
        M=np.array([b[2] for b in bot], bool),
        Y=np.array([b[3] for b in bot]),
        cut=cut_b,
    )

    exits = Counter(r[2] for r in runs)
    turtle = {
        "run_lengths": [r[0] for r in runs],
        "bullets_kept": [int(round(r[1])) for r in runs],
        "exit_mix": {k: v / len(runs) for k, v in exits.items()},
        "n_runs": len(runs),
    }
    save_json(turtle, "neural_v2", "turtle_stats.json")
    L = sorted(turtle["run_lengths"])
    summary = {
        "games": G,
        "turtle_games_left_out": len(turtle_games),
        "replay_mismatch": mism,
        "your_decisions_all": len(hum),
        "your_decisions_normal": len(normal),
        "fit_decisions": len(tr),
        "judge_decisions": len(va),
        "old_bot_decisions": len(bot),
        "logloss_A": llA,
        "logloss_B": llB,
        "logloss_uniform": llU,
        "best_epoch": best_ep,
        "turtle_runs": len(runs),
        "run_median": L[len(L) // 2],
        "run_max": L[-1],
        "exit_mix": turtle["exit_mix"],
        "obs_dim": OBS_DIM,
    }
    save_json(summary, "neural_v2", "player_model.json")
    print(json.dumps(summary, indent=1))


# ============================================================================
#  WHO SITS WHERE
# ============================================================================

STORE = BotStore(os.path.join(GAMES_DIR, "old_bot"))
apply_params(STORE.load_params())  # the old bot plays with the numbers it uses in your games
_MEMORY = {}


def old_bot(pid, seed, n):
    """The old bot (Hard) as in the real game: with what it has learned about you, and the same number of samples."""
    slot = min(max(pid, 1), 4)
    if slot not in _MEMORY:  # read once per process
        try:
            with open(STORE.memory_path(slot), encoding="utf-8") as f:
                _MEMORY[slot] = json.load(f)
        except (OSError, ValueError):
            _MEMORY[slot] = None
    return OldBotPlayer(pid, seed, _MEMORY[slot], None if n <= 3 else 120)


class TurtlePlayer:
    """A 'you' who turtles, built from your real Defense runs of 5+ rounds (turtle_stats.json).

    It builds up to `keep` bullets (drawn from the bullets you held during real runs), defends for a run
    length drawn from your real runs (a 'long wall' game: 50-200 rounds), then ends the run the way the
    user did (drawn from the real exit mix: mostly Reload, sometimes Shoot / MG / Bomb / Reflect) and repeats."""

    def __init__(self, stats, rng, long_wall=False):
        """Decide how many bullets this turtle collects first."""
        self.stats, self.long = stats, long_wall
        self.keep = max(1, min(5, rng.choice(stats["bullets_kept"])))
        self.left = 0
        self.tag = "turtle_long" if long_wall else "turtle"

    def _new_run(self, rng):
        """Draw how long it defends this time."""
        self.left = rng.randint(50, 200) if self.long else rng.choice(self.stats["run_lengths"])

    def decide(self, players, tr, me, human_pid, rng, rnd):
        """Collect bullets, defend for the whole run, then end it."""
        p = players[me]
        legal = legal_actions(p, players)
        opps = [q for q in players if q["alive"] and q["id"] != me]
        if self.left > 0:  # inside a Defense run
            self.left -= 1
            if self.left == 0:  # last planned Defense: next round ends the run
                self.left = -1
            return {"action": "defense", "target": None}, None
        if self.left == -1:  # end the run like you did
            self.left = 0
            kinds, w = zip(*self.stats["exit_mix"].items())
            for _ in range(10):
                k = rng.choices(kinds, w)[0]
                if k in legal:
                    break
            else:
                k = "reload"
            if k in ("shoot", "mg"):
                top = max(q["bullets"] for q in opps)
                t = rng.choice([q["id"] for q in opps if q["bullets"] == top])
                return {"action": k, "target": t}, None
            return {"action": k, "target": None}, None
        if p["bullets"] < self.keep:  # build up first
            armed = any(q["bullets"] > 0 for q in opps)
            if not armed or rng.random() < 0.7:
                return {"action": "reload", "target": None}, None
            return {"action": "defense", "target": None}, None
        self._new_run(rng)  # start the next run with this round
        self.left -= 1
        if self.left == 0:
            self.left = -1
        return {"action": "defense", "target": None}, None

    def observe(self, players_before, acts):
        """Nothing to remember."""
        pass


_V1 = {}


class V1Player:
    """Neural v1: only a yardstick in the checks, never an opponent in the training."""

    tag = "v1"

    def __init__(self, n):
        """Load the network once per process."""
        if not _V1:
            _V1["net"] = NpNet(load_net(NN_MODEL_PATH))
        self.net, self.tr = _V1["net"], NNTracker(n)

    def decide(self, players, tr, me, human_pid, rng, rnd):
        """Choose a move as in the real game."""
        x, order = nn_encode(players, me, self.tr, human_pid)
        if not order:
            return {"action": "reload", "target": None}, None
        p = masked_probs(self.net.forward(x)[0], np.array(legal_mask(players, me, order, True)))
        return decode(sample(p, rng), order), None

    def observe(self, players_before, acts):
        """Add the finished round to its own history."""
        self.tr.update(players_before, acts)


START_RANDOM_09 = 0.15  # share of the training games with 0 to 9 bullets for everybody at the start
START_RANDOM_04R = 0.05  # ... with 0 to 4 bullets, and Reflect already used by about half


def random_start(players, rng):
    """Sometimes start with bullets, so that the bot meets positions that are rare in normal games.  Training only."""
    r = rng.random()
    if r < START_RANDOM_09:
        for p in players:
            p["bullets"] = rng.randint(0, 9)
        return "bullets_0_9"
    if r < START_RANDOM_09 + START_RANDOM_04R:
        for p in players:
            p["bullets"] = rng.randint(0, 4)
            p["has_reflect"] = rng.random() < 0.5
        return "bullets_0_4_reflect"
    return "normal"


MODE_P = ([2, 3, 5], [0.13, 0.27, 0.60])  # how often I play with 2, 3 and 5 players
SEAT0_MODEL_A, SEAT0_TURTLE = 0.65, 0.10  # seat 0: model A of you, the turtle, otherwise (25 %) one of the other bots
LONG_WALL_SHARE = 1.0 / 3.0  # a third of the turtle games are long walls: runs of 50 to 200 Defenses


def lineup(n, rng, learner, pool, clone, turtle_stats):
    """Seat 0: model of you (randomised) 65 %, turtle 10 %, league 25 %.  Other seats: learner 45 %,
    old snapshots 30 %, old bot with what it has learned about you 25 %."""
    ctrls, human_pid, types = [], None, []
    r = rng.random()
    if r < SEAT0_MODEL_A:
        temp = rng.uniform(0.8, 1.4)  # randomised: never the exact same 'you'
        eps = 0.1 if rng.random() < 0.2 else 0.0
        ctrls.append(NetPlayer(clone, nn2_encode, temp=temp, secured=False, eps=eps, tag="human_A"))
        human_pid = 0
    elif r < SEAT0_MODEL_A + SEAT0_TURTLE:
        ctrls.append(TurtlePlayer(turtle_stats, rng, long_wall=rng.random() < LONG_WALL_SHARE))
        human_pid = 0
    if ctrls:
        types.append(ctrls[0].tag)
    for i in range(len(ctrls), n):
        x = rng.random()
        if x < 0.45:
            ctrls.append(NetPlayer(learner, nn2_encode, learn=True, tag="learner"))
        elif x < 0.75 and pool:
            ctrls.append(NetPlayer(rng.choice(pool), nn2_encode, tag="snapshot"))
        else:
            ctrls.append(old_bot(i, rng.random(), n))
        types.append(ctrls[-1].tag)
    if "learner" not in types:
        j = rng.randrange(1 if human_pid == 0 else 0, n)
        ctrls[j] = NetPlayer(learner, nn2_encode, learn=True, tag="learner")
        types[j] = "learner"
    return ctrls, human_pid, types


def collect_task(task):
    """Play some training games in one process; returns what the learning seats recorded."""
    rng = random.Random(task["seed"])
    learner = NpNet(task["learner"])
    pool = [NpNet(p) for p in task["pool"]]
    clone = NpNet(task["clone"])
    stats_t = task["turtle"]
    episodes = []
    stats = {
        "games": 0,
        "rounds": 0,
        "capped": 0,
        "learner_seats": 0,
        "learner_wins": 0,
        "human_games": 0,
        "human_wins": 0,
        "turtle_games": 0,
        "turtle_killed": 0,
        "turtle_killed_by_mg": 0,
        "random_starts": 0,
        "learner_deaths_reloading": 0,
        "learner_rounds": 0,
        "learner_mg": 0,
    }
    for _ in range(task["games"]):
        n = rng.choices(*MODE_P)[0]
        ctrls, hp, types = lineup(n, rng, learner, pool, clone, stats_t)
        g = play_game(ctrls, rng, NN2Tracker, human_pid=hp, start=random_start)
        stats["games"] += 1
        stats["rounds"] += g["rounds"]
        stats["capped"] += int(g["capped"])
        stats["random_starts"] += int(g["setup"] != "normal")
        if hp is not None:
            stats["human_games"] += 1
            stats["human_wins"] += int(g["winner"] == 0)
            if types[0].startswith("turtle"):
                stats["turtle_games"] += 1
                stats["turtle_killed"] += int(g["human"]["death_round"] is not None)
                stats["turtle_killed_by_mg"] += g["human"]["killed_by_mg"]
        for pid, (recs, rew) in g["episodes"].items():
            stats["learner_seats"] += 1
            stats["learner_wins"] += int(rew == 1.0)
            stats["learner_rounds"] += len(recs)
            A = np.array([r[2] for r in recs], np.int64)
            stats["learner_mg"] += int(np.sum(A >= 8))
            X = np.array([r[0] for r in recs], np.float32)
            M = np.array([r[1] for r in recs], bool)
            LP = np.array([r[3] for r in recs], np.float32)
            VV = np.array([r[4] for r in recs], np.float32)
            episodes.append((X, M, A, LP, VV, rew))
    return episodes, stats


def _test_player(task, i, n, rng, net):
    """The bot that is being tested, for seat i."""
    t = task["test"]
    if t == "net":
        return NetPlayer(net, nn2_encode, tag="test")
    if t == "v1":
        return V1Player(n)
    return old_bot(i, rng.random(), n)


def eval_task(task):
    """Normal start.  Seat 0 = a 'you' (model A / model B / turtle / long wall), seat 1 = the bot under test,
    other seats = old bot with what it has learned about you.  task['all'] = the tested bot in EVERY bot
    seat.  task['test'] = 'net' (the new network), 'v1' (first network) or 'old_bot' (old bot)."""
    rng = random.Random(task["seed"])
    net = NpNet(task["net"]) if task.get("net") else None
    res = {
        "games": 0,
        "test_wins": 0,
        "human_wins": 0,
        "draws": 0,
        "rounds": 0,
        "capped": 0,
        "h_reloads": 0,
        "h_reload_deaths": 0,
        "h_deaths": 0,
        "h_killed_by_mg": 0,
        "h_death_round_sum": 0,
    }
    res.update({"k_" + k: 0 for k in KINDS})
    for _ in range(task["games"]):
        n = task["n"]
        hk = task["human"]
        if hk == "A":
            human = NetPlayer(NpNet(task["human_A"]), nn2_encode, secured=False, tag="human_A")
        elif hk == "B":
            human = TableHuman(task["human_B"])
        else:
            human = TurtlePlayer(task["turtle"], rng, long_wall=(hk == "wall"))
        ctrls = [human]
        for i in range(1, n):
            if i == 1 or task.get("all"):
                ctrls.append(_test_player(task, i, n, rng, net))
            else:
                ctrls.append(old_bot(i, rng.random(), n))
        seats = tuple(range(1, n)) if task.get("all") else (1,)
        g = play_game(ctrls, rng, NN2Tracker, human_pid=0, count_seats=seats)
        for k, v in g["kinds"].items():
            res["k_" + k] += v
        res["games"] += 1
        res["rounds"] += g["rounds"]
        res["capped"] += int(g["capped"])
        res["human_wins"] += int(g["winner"] == 0)
        res["test_wins"] += int(g["winner"] == 1)
        res["draws"] += int(g["winner"] is None)
        hh = g["human"]
        res["h_reloads"] += hh["reloads"]
        res["h_reload_deaths"] += hh["reload_deaths"]
        if hh["death_round"] is not None:
            res["h_deaths"] += 1
            res["h_death_round_sum"] += hh["death_round"]
            res["h_killed_by_mg"] += hh["killed_by_mg"]
    return res


def duel_task(task):
    """2 players, no human: tested bot vs the old bot (Hard, with what it has learned about you)."""
    rng = random.Random(task["seed"])
    net = NpNet(task["net"]) if task.get("net") else None
    score = 0.0
    for g in range(task["games"]):
        tp = NetPlayer(net, nn2_encode) if task.get("test", "net") == "net" else V1Player(2)
        if g % 2 == 0:
            ctrls, me = [tp, old_bot(1, rng.random(), 2)], 0
        else:
            ctrls, me = [old_bot(0, rng.random(), 2), tp], 1
        w = play_game(ctrls, rng, NN2Tracker)["winner"]
        score += 1.0 if w == me else 0.5 if w is None else 0.0
    return {"games": task["games"], "score": score}


def mg_probe(net):
    """Fixed 1v1 positions, no games: how the network plays at 10 bullets vs 0 and at 9 bullets vs a long defender."""
    out = {}

    def probs(bot_b, hum_b, k):
        ps = [make_player(i, f"P{i}", human=(i == 0)) for i in range(2)]
        tr = NN2Tracker(2)
        for _ in range(k):
            tr.update(ps, {0: {"action": "defense", "target": None}, 1: {"action": "reload", "target": None}})
        ps[0]["bullets"], ps[1]["bullets"] = hum_b, bot_b
        x, order = nn2_encode(ps, 1, tr, 0)
        p = masked_probs(net.forward(x)[0], np.array(legal_mask(ps, 1, order, True)))
        agg = {}
        for i, q in enumerate(p):
            agg[ACT_KIND[i]] = agg.get(ACT_KIND[i], 0.0) + float(q)
        return agg

    out["mg_at_10_vs_0"] = float(np.mean([probs(10, 0, k).get("mg", 0.0) for k in (0, 3, 8)]))
    out["mg_at_10_vs_defender"] = float(np.mean([probs(10, 1, k).get("mg", 0.0) for k in (8, 20)]))
    out["reload_at_9_vs_defender"] = float(np.mean([probs(9, 1, k).get("reload", 0.0) for k in (8, 20)]))
    out["reload_at_5_vs_defender"] = float(np.mean([probs(5, 1, k).get("reload", 0.0) for k in (8, 20)]))
    return out


# ============================================================================
#  STEP 2: WARM START, CHECKS AND TRAINING
# ============================================================================


def warm_start(model, log):
    """Imitate the old bot's decisions; a random 20 % of the games are held out.

    Not the newest 20 % as for v1: the newest games were the long turtle games, where the old bot played differently.
    """
    d = np.load(out_path("neural_v2", "old_bot_decisions.npz"))
    ids = sorted(set(d["g"].tolist()))
    hold = set(random.Random(7).sample(ids, int(round(len(ids) * 0.2))))
    held_out = np.array([x in hold for x in d["g"]])
    log({"phase": "warm_start", **imitate(model, d["X"], d["M"], d["Y"].astype(np.int64), ~held_out, held_out)})


def run_eval(pool, net_params, games, seed, test="net", all_seats=False, modes=(2, 3, 5), humans=("A", "B")):
    """Test one bot against the models of you; returns win rates, kills, length of the games and action shares."""
    tasks, keys = [], []
    per = max(1, games // ARGS.workers)
    for n in modes:
        for h in humans:
            for k in range(ARGS.workers):
                tasks.append(
                    {
                        "seed": seed + 7919 * k + 131 * n + 50000 * "ABwt".index(h[0]),
                        "games": per,
                        "n": n,
                        "human": h,
                        "human_A": HUMAN_A,
                        "human_B": HUMAN_B,
                        "turtle": TURTLE,
                        "net": net_params,
                        "test": test,
                        "all": all_seats,
                    }
                )
                keys.append((n, h))
    out = {}
    for key, r in zip(keys, pool.map(eval_task, tasks)):
        o = out.setdefault(f"{key[0]}p_{key[1]}", {k: 0 for k in r})
        for k in o:
            o[k] += r[k]
    for o in out.values():
        o["test_rate"] = o["test_wins"] / o["games"]
        o["human_rate"] = o["human_wins"] / o["games"]
        o["capped_rate"] = o["capped"] / o["games"]
        o["avg_rounds"] = o["rounds"] / o["games"]
        o["human_killed_rate"] = o["h_deaths"] / o["games"]
        o["reload_punish_rate"] = o["h_reload_deaths"] / max(1, o["h_reloads"])
        tot = sum(o["k_" + k] for k in KINDS) or 1
        o["action_share"] = {k: round(o["k_" + k] / tot, 3) for k in KINDS}
    return out


def weighted(ev, h, key="test_rate"):
    """One number for 2, 3 and 5 players, weighted by how often I play them."""
    return sum(MODE_W[n] * ev[f"{n}p_{h}"][key] for n in (2, 3, 5))


def summarize(pool, params, games, seed, test):
    """All the numbers the selection rule needs, for one bot (test = 'net', 'v1' or 'old_bot')."""
    ev = run_eval(pool, params, games, seed, test=test)
    rs = run_eval(
        pool, params, max(ARGS.workers, games // 2), seed + 1, test=test, all_seats=True, modes=(5,), humans=("B",)
    )["5p_B"]
    wall = run_eval(pool, params, games, seed + 2, test=test, all_seats=True, modes=(2, 5), humans=("wall",))
    turt = run_eval(pool, params, games, seed + 3, test=test, all_seats=True, modes=(2, 5), humans=("turtle",))
    hA = [ev[f"{n}p_A"] for n in (2, 3, 5)]
    s = {
        "weighted_B": weighted(ev, "B"),
        "weighted_A": weighted(ev, "A"),
        "surprise": sum(o["h_reload_deaths"] for o in hA) / max(1, sum(o["h_reloads"] for o in hA)),
        "defense_share": sum(ev[k]["k_defense"] for k in ev) / max(1, sum(ev[k]["k_" + a] for k in ev for a in KINDS)),
        "mg_share": sum(ev[k]["k_mg"] for k in ev) / max(1, sum(ev[k]["k_" + a] for k in ev for a in KINDS)),
        "stall": rs["capped_rate"],
        "wall_kill": float(np.mean([wall[k]["human_killed_rate"] for k in wall])),
        "wall_kill_by_mg": sum(wall[k]["h_killed_by_mg"] for k in wall)
        / max(1, sum(wall[k]["h_deaths"] for k in wall)),
        "turtle_kill": float(np.mean([turt[k]["human_killed_rate"] for k in turt])),
        "turtle_reload_punish": float(np.mean([turt[k]["reload_punish_rate"] for k in turt])),
    }
    return s, {"eval": ev, "real_setup": rs, "wall": wall, "turtle": turt}


def passes(s, base):
    """The six checks.  base = Neural v1 in the same tests."""
    return {
        "stall": s["stall"] <= MAX_STALL,
        "strength_vs_B": s["weighted_B"] >= base["weighted_B"] - TOL,
        "surprise": s["surprise"] >= base["surprise"] - TOL,
        "wall_kill": s["wall_kill"] >= WALL_KILL_MIN,
        "mg_10_vs_0": s.get("mg_at_10_vs_0", 0.0) >= MG_MIN,
        "defense_share": s["defense_share"] <= base["defense_share"] + TOL,
    }


def run_duel(pool, net_params, games, seed, test="net"):
    """Two players: the tested bot against the old bot; 0.5 = even."""
    per = max(2, games // ARGS.workers)
    rs = pool.map(
        duel_task, [{"seed": seed + k, "games": per, "net": net_params, "test": test} for k in range(ARGS.workers)]
    )
    return sum(r["score"] for r in rs) / sum(r["games"] for r in rs)


def train():
    """Warm start, then play and learn in turns, then choose a version that passes every check."""
    global HUMAN_A, HUMAN_B, TURTLE
    torch.manual_seed(1)
    torch.set_num_threads(ARGS.threads)
    pre = "smoke_" if ARGS.smoke else ""
    if ARGS.smoke:
        ARGS.iters, ARGS.games, ARGS.eval_every, ARGS.eval_games, ARGS.final_games = 3, 64, 2, 32, 32
    logf = open(out_path("neural_v2", pre + "train_log.jsonl"), "w", encoding="utf-8")
    T0 = time.time()

    def log(d):
        d["time"] = round(time.time() - T0, 1)
        logf.write(json.dumps(d) + "\n")
        logf.flush()
        print(json.dumps(d), flush=True)

    HUMAN_A = load_net(out_path("neural_v2", "player_model_A.npz"))
    HUMAN_B = load_json("neural_v2", "player_model_B.json")
    TURTLE = load_json("neural_v2", "turtle_stats.json")

    model = Policy(OBS_DIM)
    warm_start(model, log)
    warm = params_of(model)
    save_net(warm, out_path("neural_v2", pre + "warmstart.npz"))
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    league = [warm]
    ref = Policy(OBS_DIM)
    ref.load_state_dict(model.state_dict())
    ref.eval()
    log(
        {
            "phase": "config",
            "gamma": GAMMA,
            "time_cost": TIME_COST,
            "entropy": ENT,
            "anchor": ARGS.anchor,
            "cap_rounds": CAP_ROUNDS,
            "cap_reward": CAP_REWARD,
            "iters": ARGS.iters,
            "games_per_iter": ARGS.games,
            "obs_dim": OBS_DIM,
            "seat0": {"model_A": SEAT0_MODEL_A, "turtle": SEAT0_TURTLE, "long_wall_share_of_turtle": LONG_WALL_SHARE},
            "random_start": {"bullets_0_9": START_RANDOM_09, "bullets_0_4_reflect": START_RANDOM_04R},
            "snap_every": SNAP_EVERY,
            "pool_max": POOL_MAX,
            "workers": ARGS.workers,
        }
    )

    with mp.Pool(ARGS.workers) as pool:
        base = {}
        for name in ("v1", "old_bot"):  # yardsticks, same tests and seeds
            s, detail = summarize(pool, None, ARGS.eval_games, 999, test=name)
            base[name] = s
            log({"phase": "baseline", "bot": name, "summary": s, "detail": detail})
        v1 = base["v1"]
        cands = []

        def check(it, p):
            save_net(p, out_path("neural_v2", f"{pre}checkpoint_{it:04d}.npz"))
            s, detail = summarize(pool, p, ARGS.eval_games, 5000 + it, test="net")
            s.update(mg_probe(NpNet(p)))
            ok = passes(s, v1)
            log(
                {
                    "phase": "eval",
                    "iter": it,
                    "games_trained": it * ARGS.games,
                    "summary": s,
                    "passes": ok,
                    "all_pass": all(ok.values()),
                    "detail": detail,
                }
            )
            cands.append((it, s, ok))

        check(0, warm)
        for it in range(1, ARGS.iters + 1):
            t = time.time()
            cur = params_of(model)
            per = ARGS.games // ARGS.workers
            extra = ARGS.games - per * ARGS.workers
            tasks = [
                {
                    "seed": it * 100003 + k,
                    "games": per + (1 if k < extra else 0),
                    "learner": cur,
                    "pool": league,
                    "clone": HUMAN_A,
                    "turtle": TURTLE,
                }
                for k in range(ARGS.workers)
            ]
            res = pool.map(collect_task, tasks)
            eps = [e for r in res for e in r[0]]
            st = {}
            for r in res:
                for k, v in r[1].items():
                    st[k] = st.get(k, 0) + v
            tc = time.time() - t
            up = ppo_update(model, opt, eps, TIME_COST, ARGS.anchor, value_only=(it == 1), ref=ref)
            log(
                {
                    "phase": "train",
                    "iter": it,
                    "games_trained": it * ARGS.games,
                    "learner_win": st["learner_wins"] / max(1, st["learner_seats"]),
                    "you_win": st["human_wins"] / max(1, st["human_games"]),
                    "avg_rounds": st["rounds"] / st["games"],
                    "capped": st["capped"] / st["games"],
                    "learner_avg_life": st["learner_rounds"] / max(1, st["learner_seats"]),
                    "learner_mg_per_round": st["learner_mg"] / max(1, st["learner_rounds"]),
                    "turtle_games": st["turtle_games"],
                    "turtle_killed": st["turtle_killed"] / max(1, st["turtle_games"]),
                    "turtle_killed_by_mg": st["turtle_killed_by_mg"] / max(1, st["turtle_killed"]),
                    "random_start_share": st["random_starts"] / st["games"],
                    "collect_s": round(tc, 1),
                    "update_s": round(time.time() - t - tc, 1),
                    **up,
                }
            )
            if it % SNAP_EVERY == 0:
                league.append(params_of(model))
                league = league[-POOL_MAX:]
            if it % ARGS.eval_every == 0 or it == ARGS.iters:
                check(it, params_of(model))

        # ---- choose: best strength vs model B among checkpoints passing every check; else most checks passed ----
        full = [c for c in cands if all(c[2].values())]
        if full:
            pick, rule = max(full, key=lambda c: c[1]["weighted_B"]), "passed every check; best strength vs model B"
        else:
            pick = max(cands, key=lambda c: (sum(c[2].values()), c[1]["weighted_B"]))
            rule = "NO checkpoint passed every check: most checks passed, then strength vs model B"
        log(
            {
                "phase": "selection",
                "chosen_iter": pick[0],
                "rule": rule,
                "chosen_passes": pick[2],
                "candidates": [(c[0], round(c[1]["weighted_B"], 4), sum(c[2].values())) for c in cands],
            }
        )
        chosen = load_net(out_path("neural_v2", f"{pre}checkpoint_{pick[0]:04d}.npz"))
        save_net(chosen, out_path("neural_v2", pre + "neural_v2.npz"))
        fin = {}
        for name, params in (("v2", chosen), ("v1", None), ("old_bot", None)):
            s, detail = summarize(pool, params, ARGS.final_games, 777777, test="net" if name == "v2" else name)
            s["duel_vs_old_bot"] = (
                run_duel(pool, params, ARGS.final_games, 424242, test="net" if name == "v2" else "v1")
                if name != "old_bot"
                else None
            )
            if name == "v2":
                s.update(mg_probe(NpNet(chosen)))
            fin[name] = s
            log({"phase": "final_detail", "bot": name, "detail": detail})
        log({"phase": "final", "chosen_iter": pick[0], "rule": rule, "summary": fin})
    logf.close()


# ============================================================================
#  STEP 3: TESTING THE BEST VERSIONS AGAIN
# ============================================================================
# During the training a version is tested with about 200 games per setting, so its score contains about +-0.023 of luck,
# and the highest of many such scores is probably a lucky one.  Here the best four play the same 1,000 games.

TOP_K = 4
GAMES = 1000
SEED = 888888  # not the seeds of the checks during the training, nor of the final test


def retest():
    """Test the best versions again and rank them."""
    global HUMAN_A, HUMAN_B, TURTLE
    rows = [json.loads(l) for l in open(out_path("neural_v2", "train_log.jsonl"), encoding="utf-8") if l.strip()]
    final = [r for r in rows if r.get("phase") == "final"]
    assert final, "training has not finished yet (no 'final' line in train_log.jsonl)"
    v1_final = final[-1]["summary"]["v1"]  # v1 measured with 1,000 games in the final test
    evals = [r for r in rows if r.get("phase") == "eval"]
    most = max(sum(r["passes"].values()) for r in evals)
    cands = sorted(
        [r for r in evals if sum(r["passes"].values()) == most], key=lambda r: r["summary"]["weighted_B"], reverse=True
    )[:TOP_K]

    HUMAN_A = load_net(out_path("neural_v2", "player_model_A.npz"))
    HUMAN_B = load_json("neural_v2", "player_model_B.json")
    TURTLE = load_json("neural_v2", "turtle_stats.json")

    logf = open(out_path("neural_v2", "retest_log.jsonl"), "w", encoding="utf-8")
    t0 = time.time()

    def log(d):
        d["time"] = round(time.time() - t0, 1)
        logf.write(json.dumps(d) + "\n")
        logf.flush()
        print(json.dumps(d), flush=True)

    log(
        {
            "phase": "retest_start",
            "candidates": [(r["iter"], round(r["summary"]["weighted_B"], 4)) for r in cands],
            "checks_passed_by_candidates": most,
            "games": GAMES,
            "seed": SEED,
        }
    )
    out = []
    with mp.Pool(ARGS.workers) as pool:
        for r in cands:
            p = load_net(out_path("neural_v2", f"checkpoint_{r['iter']:04d}.npz"))
            s, detail = summarize(pool, p, GAMES, SEED, test="net")
            s.update(mg_probe(NpNet(p)))
            ok = passes(s, v1_final)
            out.append((r["iter"], s, ok))
            log(
                {
                    "phase": "retest",
                    "iter": r["iter"],
                    "old_weighted_B": r["summary"]["weighted_B"],
                    "summary": s,
                    "passes": ok,
                    "detail": detail,
                }
            )
    pick = max(out, key=lambda c: (sum(c[2].values()), c[1]["weighted_B"]))
    best = load_net(out_path("neural_v2", f"checkpoint_{pick[0]:04d}.npz"))
    save_net(best, out_path("neural_v2", "neural_v2_retest.npz"))
    log(
        {
            "phase": "retest_pick",
            "chosen_iter": pick[0],
            "training_pick": final[-1]["chosen_iter"],
            "rule": "most checks passed (vs v1 from the 1,000-game final test), then strength vs model B",
            "ranking": [(c[0], round(c[1]["weighted_B"], 4), sum(c[2].values())) for c in out],
        }
    )
    logf.close()


if __name__ == "__main__":
    {"player_models": fit_player_models, "train": train, "retest": retest}[ARGS.step]()
