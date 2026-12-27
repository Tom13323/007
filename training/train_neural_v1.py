"""
TRAINING - NEURAL V1
====================
How and why: game/bots/Bot description.md.  Run the steps one after the other:

    python -m training.train_neural_v1 player_models    step 1: two models of you, from your games against the old bot
    python -m training.train_neural_v1 train            step 2: warm start, 100 x 500 = 50,000 games with PPO, checks
    python -m training.train_neural_v1 train --smoke    a very small run to test the code

Sections of this file
    SETTINGS              command line options and training constants
    STEP 1                model A (a small network, the "you" to practise against) and model B (a table that counts what
                          you did, only for checking); the old bot's real decisions are saved for the warm start
    WHO SITS WHERE        the seats of a training game and of a test game
    STEP 2                the checks, and the training itself
Results go to training/output/neural_v1/ and never replace the network of the game.
"""

import argparse
import json
import math
import multiprocessing as mp
import random
import time

import numpy as np
import torch

from game.bots.neural_v1 import NN_OBS_DIM as OBS_DIM, NNTracker, nn_encode
from game.rules import make_player, resolve_round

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
    save_json,
    save_net,
    to_params,
)

# ============================================================================
#  SETTINGS
# ============================================================================

ap = argparse.ArgumentParser(description="training of Neural v1")
ap.add_argument("step", choices=("player_models", "train"))
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--iters", type=int, default=100)
ap.add_argument("--games", type=int, default=500)
ap.add_argument("--workers", type=int, default=14)
ap.add_argument("--eval-every", type=int, default=10)
ap.add_argument("--eval-games", type=int, default=200)
ap.add_argument("--final-games", type=int, default=1000)
ap.add_argument(
    "--anchor",
    type=float,
    default=0.2,
    help="KL penalty toward the network after the warm start (the old bot's style); 0 = off",
)
ap.add_argument("--tag", default="", help="prefix for every output file (lets two runs share the folder)")
ap.add_argument("--threads", type=int, default=8, help="torch threads for the PPO update")
ARGS = ap.parse_args() if __name__ == "__main__" else None


# Every round costs 0.01.  Without it the bot defended 78 % of the time and let the others kill each other: with four
# such bots at the table 61 % of the games were stopped after 60 rounds.
TIME_COST = 0.01
MAX_STALL = 0.10  # a version may only be chosen if at most 10 % of "you + 4 trained bots" games were stopped
SNAP_EVERY, POOL_MAX = 5, 20  # every 5 rounds a copy joins the older opponents, at most 20
MODE_W = {2: 0.13, 3: 0.27, 5: 0.60}

# ============================================================================
#  STEP 1: TWO MODELS OF YOU
# ============================================================================


def replay_examples():
    """Play the recorded games again; for every move note what the player saw, what was legal and what they chose."""
    recs = games("old_bot")
    hum, bot = [], []  # (game_index, x, mask, label) ; table examples kept with hum
    mismatched = 0
    for gi, rec in enumerate(recs):
        n = rec["n"]
        players = [make_player(i, f"P{i}", human=(i == 0)) for i in range(n)]
        tr = NNTracker(n)
        for rd in rec["rounds"]:
            acts = {int(k): {"action": v["action"], "target": v.get("target")} for k, v in rd.items()}
            for pid, a in acts.items():
                if not players[pid]["alive"]:
                    continue
                x, order = nn_encode(players, pid, tr, 0)
                try:
                    y = label(a, order)
                except (ValueError, IndexError):
                    continue
                if pid == 0:
                    m = legal_mask(players, pid, order, secured=False)
                    if m[y]:
                        hum.append((gi, x, m, y, players[pid]["bullets"], tr.last[pid], tr.streak[pid], a["action"]))
                else:
                    m = legal_mask(players, pid, order, secured=True)
                    if m[y]:
                        bot.append((gi, x, m, y))
            out = resolve_round(players, acts)
            tr.update(players, out["actions"])
            players = out["players"]
        live = [p["id"] for p in players if p["alive"]]
        w = live[0] if len(live) == 1 else None
        if w != rec["winner"]:
            mismatched += 1
    return recs, hum, bot, mismatched


def kind_logloss_net(net, X, M, kinds):
    """How badly a network predicts the kind of move (lower = better)."""
    tot = 0.0
    for x, m, k in zip(X, M, kinds):
        lg, _ = net.forward(x)
        p = masked_probs(lg, np.array(m))
        pk = sum(p[i] for i in range(N_ACT) if ACT_KIND[i] == k)
        tot -= math.log(max(pk, 1e-12))
    return tot / len(kinds)


def fit_player_models():
    """Fit both models on the oldest 80 % of your games, judge them on the newest 20 %, then fit them again on all games."""
    torch.manual_seed(0)
    random.seed(0)
    recs, hum, bot, mism = replay_examples()
    G = len(recs)
    cut = int(round(G * 0.8))
    print(f"games {G}, replay winner mismatches {mism}, your decisions {len(hum)}, bot decisions {len(bot)}")
    tr = [h for h in hum if h[0] < cut]
    va = [h for h in hum if h[0] >= cut]

    def T(rows):
        return (
            torch.tensor(np.array([r[1] for r in rows]), dtype=torch.float32),
            torch.tensor(np.array([r[2] for r in rows]), dtype=torch.bool),
            torch.tensor([r[3] for r in rows], dtype=torch.long),
        )

    Xtr, Mtr, Ytr = T(tr)
    Xva, Mva, Yva = T(va)
    _, best, best_ep = fit_clone(Xtr, Mtr, Ytr, Xva, Mva, Yva)

    # --- compare on the newest 20 % of games (never seen while fitting) ---
    probe, _, _ = fit_clone(Xtr, Mtr, Ytr, epochs=best_ep)
    netA_probe = NpNet(to_params(probe))
    va_kinds = [r[7] for r in va]
    ll_A = kind_logloss_net(netA_probe, [r[1] for r in va], [r[2] for r in va], va_kinds)
    tab = TableHuman.fit([(r[4], r[5], r[6], r[7]) for r in tr])
    ll_B, ll_U = 0.0, 0.0
    for r in va:
        p = legal_kinds(r[2])
        kp = tab.kind_probs(r[4], r[5], r[6], p)
        ll_B -= math.log(max(kp[KINDS.index(r[7])], 1e-12))
        ll_U -= math.log(1.0 / len(p))
    ll_B /= len(va)
    ll_U /= len(va)
    acc_def = sum(1 for k in va_kinds if k == "defense") / len(va_kinds)
    print(f"held-out move log-loss (lower = better): network A {ll_A:.3f} | table B {ll_B:.3f} | uniform {ll_U:.3f}")
    print(f"best epoch {best_ep}, held-out 12-way loss {best:.3f}")

    # --- final models: same recipe, all games ---
    Xall, Mall, Yall = T(hum)
    final, _, _ = fit_clone(Xall, Mall, Yall, epochs=best_ep)
    save_net(to_params(final), out_path("neural_v1", "player_model_A.npz"))
    tabB = TableHuman.fit([(r[4], r[5], r[6], r[7]) for r in hum])
    save_json(tabB.t, "neural_v1", "player_model_B.json")

    # --- datasets for the warm start of the bot (the old bots' real decisions in your games) ---
    np.savez(
        out_path("neural_v1", "old_bot_decisions.npz"),
        g=np.array([b[0] for b in bot]),
        X=np.array([b[1] for b in bot], np.float32),
        M=np.array([b[2] for b in bot], bool),
        Y=np.array([b[3] for b in bot]),
        cut=cut,
    )
    summary = {
        "games": G,
        "replay_mismatch": mism,
        "human_decisions": len(hum),
        "bot_decisions": len(bot),
        "train_games": cut,
        "heldout_games": G - cut,
        "heldout_human_decisions": len(va),
        "logloss_netA": ll_A,
        "logloss_tableB": ll_B,
        "logloss_uniform": ll_U,
        "best_epoch": best_ep,
        "heldout_defense_share": acc_def,
    }
    save_json(summary, "neural_v1", "player_model.json")
    print(json.dumps(summary, indent=1))


# ============================================================================
#  WHO SITS WHERE
# ============================================================================

MODE_P = ([2, 3, 5], [0.13, 0.27, 0.60])  # how often I play with 2, 3 and 5 players


def lineup(n, rng, learner, pool, clone):
    """Seat 0 is 'you' (the network clone, randomised) 75 % of the time; the rest is a league."""
    ctrls, human_pid, types = [], None, []
    if rng.random() < 0.75:
        temp = rng.uniform(0.8, 1.4)  # randomised: never the exact same 'you'
        eps = 0.1 if rng.random() < 0.2 else 0.0
        ctrls.append(NetPlayer(clone, nn_encode, temp=temp, secured=False, eps=eps, tag="human_A"))
        human_pid = 0
        types.append("human_A")
    for i in range(len(ctrls), n):
        r = rng.random()
        if r < 0.45:
            ctrls.append(NetPlayer(learner, nn_encode, learn=True, tag="learner"))
        elif r < 0.75 and pool:
            ctrls.append(NetPlayer(rng.choice(pool), nn_encode, tag="snapshot"))
        else:
            ctrls.append(OldBotPlayer(i, rng.random()))
        types.append(ctrls[-1].tag)
    if "learner" not in types:
        j = rng.randrange(1 if human_pid == 0 else 0, n)
        ctrls[j] = NetPlayer(learner, nn_encode, learn=True, tag="learner")
        types[j] = "learner"
    return ctrls, human_pid, types


def collect_task(task):
    """Play some training games in one process; returns what the learning seats recorded."""
    rng = random.Random(task["seed"])
    learner = NpNet(task["learner"])
    pool = [NpNet(p) for p in task["pool"]]
    clone = NpNet(task["clone"])
    episodes, stats = [], {
        "games": 0,
        "rounds": 0,
        "capped": 0,
        "learner_seats": 0,
        "learner_wins": 0,
        "human_games": 0,
        "human_wins": 0,
    }
    for _ in range(task["games"]):
        n = rng.choices(*MODE_P)[0]
        ctrls, hp, types = lineup(n, rng, learner, pool, clone)
        g = play_game(ctrls, rng, NNTracker, human_pid=hp)
        stats["games"] += 1
        stats["rounds"] += g["rounds"]
        stats["capped"] += int(g["capped"])
        if hp is not None:
            stats["human_games"] += 1
            stats["human_wins"] += int(g["winner"] == 0)
        for pid, (recs, rew) in g["episodes"].items():
            stats["learner_seats"] += 1
            stats["learner_wins"] += int(rew == 1.0)
            X = np.array([r[0] for r in recs], np.float32)
            M = np.array([r[1] for r in recs], bool)
            A = np.array([r[2] for r in recs], np.int64)
            LP = np.array([r[3] for r in recs], np.float32)
            VV = np.array([r[4] for r in recs], np.float32)
            episodes.append((X, M, A, LP, VV, rew))
    return episodes, stats


def eval_task(task):
    """Seat 0 = a human model, seat 1 = the bot under test, the other seats = the old bot on Hard (empty memory).
    task["test"] = 'net' or 'old_bot'; task["all"] = True puts the tested bot in EVERY bot seat."""
    rng = random.Random(task["seed"])
    net = NpNet(task["net"]) if task.get("net") else None
    human = NpNet(task["human_A"]) if task["human"] == "A" else TableHuman(task["human_B"])
    res = {"games": 0, "test_wins": 0, "human_wins": 0, "draws": 0, "rounds": 0}
    res.update({"k_" + k: 0 for k in KINDS})
    for _ in range(task["games"]):
        n = task["n"]
        ctrls = [NetPlayer(human, nn_encode, secured=False, tag="human_A") if task["human"] == "A" else human]
        for i in range(1, n):
            if i == 1 or task.get("all"):
                ctrls.append(
                    NetPlayer(net, nn_encode, tag="test") if task["test"] == "net" else OldBotPlayer(i, rng.random())
                )
            else:
                ctrls.append(OldBotPlayer(i, rng.random()))
        seats = tuple(range(1, n)) if task.get("all") else (1,)
        g = play_game(ctrls, rng, NNTracker, human_pid=0, count_seats=seats)
        for k, v in g["kinds"].items():
            res["k_" + k] += v
        res["games"] += 1
        res["rounds"] += g["rounds"]
        res["human_wins"] += int(g["winner"] == 0)
        res["test_wins"] += int(g["winner"] == 1)
        res["draws"] += int(g["winner"] is None)
    return res


def duel_task(task):
    """2 players, no human: net vs the old bot on Hard (the solved-equilibrium bot). Seats alternate."""
    rng = random.Random(task["seed"])
    net = NpNet(task["net"])
    score = 0.0
    for g in range(task["games"]):
        if g % 2 == 0:
            ctrls, me = [NetPlayer(net, nn_encode), OldBotPlayer(1, rng.random())], 0
        else:
            ctrls, me = [OldBotPlayer(0, rng.random()), NetPlayer(net, nn_encode)], 1
        w = play_game(ctrls, rng, NNTracker)["winner"]
        score += 1.0 if w == me else 0.5 if w is None else 0.0
    return {"games": task["games"], "score": score}


# ============================================================================
#  STEP 2: WARM START, CHECKS AND TRAINING
# ============================================================================


def warm_start(model, log):
    """Imitate the old bot's decisions; the newest 20 % of the games are held out."""
    d = np.load(out_path("neural_v1", "old_bot_decisions.npz"))
    old = d["g"] < int(d["cut"])
    log({"phase": "warm_start", **imitate(model, d["X"], d["M"], d["Y"].astype(np.int64), old, ~old)})


def run_eval(
    pool, net_params, human_A, human_B, games, seed, test="net", all_seats=False, modes=(2, 3, 5), humans=("A", "B")
):
    """Test one bot against both models of you; returns win rates, length of the games and action shares."""
    tasks, keys = [], []
    per = max(1, games // ARGS.workers)
    for n in modes:
        for h in humans:
            for k in range(ARGS.workers):
                tasks.append(
                    {
                        "seed": seed + 7919 * k + 131 * n + (0 if h == "A" else 50000),
                        "games": per,
                        "n": n,
                        "human": h,
                        "human_A": human_A,
                        "human_B": human_B,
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
        o["draw_rate"] = o["draws"] / o["games"]
        o["avg_rounds"] = o["rounds"] / o["games"]
        tot = sum(o["k_" + k] for k in KINDS) or 1
        o["action_share"] = {k: round(o["k_" + k] / tot, 3) for k in KINDS}
    return out


def real_setup(pool, params, games, seed, test="net"):
    """'You' (model B) and 4 bots of one kind, 5 players: how often it stalls, how long, how much Defense."""
    return run_eval(pool, params, None, HUMAN_B, games, seed, test=test, all_seats=True, modes=(5,), humans=("B",))[
        "5p_B"
    ]


def weighted(ev, h, key="test_rate"):
    """One number for 2, 3 and 5 players, weighted by how often I play them."""
    return sum(MODE_W[n] * ev[f"{n}p_{h}"][key] for n in (2, 3, 5))


def run_duel(pool, net_params, games, seed):
    """Two players: the network against the old bot; 0.5 = even."""
    per = max(2, games // ARGS.workers)
    rs = pool.map(duel_task, [{"seed": seed + k, "games": per, "net": net_params} for k in range(ARGS.workers)])
    return sum(r["score"] for r in rs) / sum(r["games"] for r in rs)


def train():
    """Warm start, then play and learn in turns, then choose the best version."""
    T0 = time.time()
    torch.manual_seed(1)
    torch.set_num_threads(ARGS.threads)
    pre = "smoke_" if ARGS.smoke else (ARGS.tag + "_" if ARGS.tag else "")
    if ARGS.smoke:
        ARGS.iters, ARGS.games, ARGS.eval_every, ARGS.eval_games, ARGS.final_games = 3, 60, 2, 28, 28
    logf = open(out_path("neural_v1", pre + "train_log.jsonl"), "w", encoding="utf-8")

    def log(d):
        d["time"] = round(time.time() - T0, 1)
        logf.write(json.dumps(d) + "\n")
        logf.flush()
        print(json.dumps(d), flush=True)

    global HUMAN_B
    human_A = load_net(out_path("neural_v1", "player_model_A.npz"))
    human_B = load_json("neural_v1", "player_model_B.json")
    HUMAN_B = human_B

    model = Policy(OBS_DIM)
    warm_start(model, log)
    warm = params_of(model)
    save_net(warm, out_path("neural_v1", pre + "warmstart.npz"))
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
        }
    )

    with mp.Pool(ARGS.workers) as pool:
        base = run_eval(pool, None, human_A, human_B, ARGS.final_games, 999, test="old_bot")
        log(
            {
                "phase": "baseline_old_bot",
                "eval": base,
                "weighted_B": weighted(base, "B"),
                "weighted_A": weighted(base, "A"),
            }
        )
        rs_base = real_setup(pool, None, ARGS.final_games // 2, 999, test="old_bot")
        log({"phase": "baseline_real_setup", "real_setup": rs_base})
        cands = []

        def check(it, p):
            save_net(p, out_path("neural_v1", f"{pre}checkpoint_{it:04d}.npz"))
            ev = run_eval(pool, p, human_A, human_B, ARGS.eval_games, 5000 + it)
            rs = real_setup(pool, p, max(ARGS.workers, ARGS.eval_games // 2), 6000 + it)
            wB = weighted(ev, "B")
            log(
                {
                    "phase": "eval",
                    "iter": it,
                    "games_trained": it * ARGS.games,
                    "eval": ev,
                    "weighted_B": wB,
                    "weighted_A": weighted(ev, "A"),
                    "real_setup": rs,
                }
            )
            cands.append((it, wB, rs["draw_rate"]))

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
                    "clone": human_A,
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
                    "you_A_win": st["human_wins"] / max(1, st["human_games"]),
                    "avg_rounds": st["rounds"] / st["games"],
                    "capped": st["capped"] / st["games"],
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

        # ---- choose: best held-out score among checkpoints that do not stall; then re-check with NEW seeds ----
        ok = [c for c in cands if c[2] <= MAX_STALL]
        pick = max(ok, key=lambda c: c[1]) if ok else min(cands, key=lambda c: c[2])
        best = (pick[1], pick[0])
        log(
            {
                "phase": "selection",
                "candidates": cands,
                "max_stall": MAX_STALL,
                "chosen_iter": pick[0],
                "rule": (
                    "best weighted_B with stall <= max_stall"
                    if ok
                    else "NO checkpoint met the stall rule: least stalling"
                ),
            }
        )
        chosen = load_net(out_path("neural_v1", f"{pre}checkpoint_{best[1]:04d}.npz"))
        save_net(chosen, out_path("neural_v1", pre + "neural_v1.npz"))
        fin = run_eval(pool, chosen, human_A, human_B, ARGS.final_games, 777777)
        allnet = run_eval(
            pool, chosen, human_A, human_B, ARGS.final_games, 888888, all_seats=True, modes=(3, 5), humans=("B",)
        )
        allold = run_eval(
            pool,
            None,
            human_A,
            human_B,
            ARGS.final_games,
            888888,
            test="old_bot",
            all_seats=True,
            modes=(3, 5),
            humans=("B",),
        )
        duel = run_duel(pool, chosen, ARGS.final_games, 424242)
        allnet["5p_B_real_setup_long"] = real_setup(pool, chosen, ARGS.final_games, 999999)
        log(
            {
                "phase": "final",
                "chosen_iter": best[1],
                "chosen_heldout_weighted_B": best[0],
                "eval": fin,
                "weighted_B": weighted(fin, "B"),
                "weighted_A": weighted(fin, "A"),
                "all_bot_seats_net": allnet,
                "all_bot_seats_old_bot": allold,
                "duel_vs_equilibrium_score": duel,
            }
        )
    logf.close()


if __name__ == "__main__":
    {"player_models": fit_player_models, "train": train}[ARGS.step]()
