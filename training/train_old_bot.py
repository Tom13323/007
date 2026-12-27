"""
TRAINING - THE OLD BOT
======================
The old bot has no network: its 2-player values are calculated once, and it learns from your games after every match.

    python -m training.train_old_bot solve                      solve the 2-player game again (about a minute)
    python -m training.train_old_bot practice                   rebuild the four memory files from your recorded games
    python -m training.train_old_bot practice --status          show what the bots know, and how you defend
    python -m training.train_old_bot practice --selfplay 200    then practise 200 games per table size against a copy of you
    python -m training.train_old_bot practice --eval 100        compare bots with and without memory against that copy

The game already updates the memory after every match; "practice" does the same for all games at once.  Practice games
against the copy count 30 % of a real game: they show nothing about you that your real games have not shown.
"""

import argparse
import base64
import os
import random
import time
import zlib
from array import array

from game.bots import old_bot
from game.bots.old_bot import (
    CAP,
    GAMMA,
    MAX_SLOT,
    V2P_SCALE,
    BotStore,
    ThinkingBot,
    apply_params,
    apply_record,
    apply_streak,
    human_rest,
    legal2,
    make_record,
    new_bot_state,
    s2idx,
    sample_index,
    solve_matrix_game,
    trans2,
    update_params,
)
from game.rules import alive_players, legal_actions, make_player, resolve_round
from game.settings import GAMES_DIR

# ============================================================================
#  SOLVING THE 2-PLAYER GAME
# ============================================================================
# The printed text is stored as _V2P_B64 at the end of game/bots/old_bot.py.


def compute_value_table(max_iter=200, tol=2e-4, verbose=False):
    """Solve the whole 2-player game by value iteration.

    V[s] is the value of position s for player 1, from +1 (certain win) to -1 (certain loss).  All values
    start at 0.  For every position the function builds the payoff table of my action against your
    action: +1, -1 or 0 when the round ends the game, otherwise GAMMA times the value of the next
    position.  V[s] becomes the value of that matrix game.  This repeats until no value changes by
    more than `tol`.
    """
    states = [(b1, b2, r1, r2) for b1 in range(CAP + 1) for b2 in range(CAP + 1) for r1 in (0, 1) for r2 in (0, 1)]
    plan = []
    for b1, b2, r1, r2 in states:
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


def solve_duel():
    """Solve the game and print the result."""
    t0 = time.time()
    V = compute_value_table(verbose=True)
    s = pack_table(V)
    print(f"solved {len(V)} positions in {time.time() - t0:.1f}s, text of {len(s)} letters")
    print(s)


# ============================================================================
#  MEMORY AND PRACTICE
# ============================================================================

SIM_WEIGHT = 0.3
MAX_ROUNDS = 120


class CloneBot:
    """A copy of you, for the practice games.

    It draws its moves from what a bot knows about you.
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


def rebuild(store, records):
    """Build the memory of all four seats again from the recorded games."""
    states = {s: new_bot_state(s) for s in range(1, MAX_SLOT + 1)}
    for rec in records:
        for st in states.values():
            apply_record(st, rec)
    for st in states.values():
        store.save(st)
    return states


def status(store, records):
    """Print how many games were played, how you defend, and the tuned numbers."""
    sm = BotStore.summary(records)
    print(f"data dir : {store.dir}")
    print(f"games    : {sm['games']} recorded  (you won {sm['wins']}, bots won {sm['losses']}, draws {sm['draws']})")
    for n, (w, l, d) in sorted(sm["by_mode"].items()):
        print(f"           {n}-player: you {w} - bots {l} - draws {d}")
    for slot in range(1, MAX_SLOT + 1):
        st = store.load(slot)
        obs = sum(st["human"].c0.values())
        print(
            f"bot {slot}    : {st['games']:>3} games ({'/'.join(map(str, st['modes']))}-player)   "
            f"bot won {st['wins']}, lost {st['losses']}, drew {st['draws']}   "
            f"observed {obs:.0f} of your moves, {sum(len(a) for a in st['learn'].t.values())} learned (situation, move) cells"
        )
    hm = store.load(1)["human"]
    print("\nHow you defend (bot 1's model of you)  -  P(you defend AGAIN | defended d rounds in a row):")
    print("   d    prior   observed   rounds seen")
    for d in range(1, 5):
        p, n = hm.streak_def_prob(d)
        print(f"   {d}{'+' if d == 4 else ' '}   {old_bot.STREAK_PRIOR[d]:>5.0%}   {p:>7.0%}   {n:>8.0f}")
    print(
        "   (observed = prior blended with your real moves, prior worth " f"{old_bot.STREAK_PRIOR_WEIGHT:.0f} rounds)"
    )
    p = store.load_params()
    print(
        f"\nTuned variables in use: STREAK_PRIOR_WEIGHT = {p['STREAK_PRIOR_WEIGHT']:.0f}, "
        f"PATTERN_ROUNDS = {p['PATTERN_ROUNDS']:.0f}   ({len(p.get('history', []))} updates; file {store.params_path})"
    )
    if p.get("history"):
        h = p["history"][-1]
        print(f"   last update {h['time']} on {h['games']} games: {h.get('moves', 0)} of your moves scored")


def play_one(states, n, difficulty, rng, samples, use_memory=True):
    """One simulated game: seat 0 = clone of the human, seats 1.. = trained bots.  Returns (record, winner, stalled)."""
    model = states[1]["human"]
    players = [make_player(i, "You" if i == 0 else f"Bot {i}", i == 0) for i in range(n)]
    bots = {0: CloneBot(0, model, random.Random(rng.random()))}
    for i in range(1, n):
        bots[i] = ThinkingBot(
            i, difficulty, random.Random(rng.random()), samples=samples, state=states[i] if use_memory else None
        )
    history = []
    for rnd in range(1, MAX_ROUNDS + 1):
        if len(alive_players(players)) <= 1:
            break
        pub = [dict(p) for p in players]
        acts = {p["id"]: bots[p["id"]].choose(pub, rnd) for p in players if p["alive"]}
        out = resolve_round(players, acts)
        for b in bots.values():
            b.observe(pub, out["actions"])
        history.append(out["actions"])
        players = out["players"]
    live = alive_players(players)
    stalled = len(live) > 1
    winner = live[0]["id"] if len(live) == 1 else None
    rec = make_record(0, {"difficulty": difficulty}, n, history, winner)
    return rec, winner, stalled


def selfplay(store, states, games, modes, difficulty, rng, samples):
    """Let the bots practise against the copy of you; only their lessons are learned."""
    for n in modes:
        t0, done, stalled, bot_wins = time.time(), 0, 0, 0
        for _ in range(games):
            rec, winner, st = play_one(states, n, difficulty, rng, samples)
            if st:
                stalled += 1  # nobody could finish: nothing to learn from
                continue
            for slot in range(1, n):
                apply_record(states[slot], rec, weight=SIM_WEIGHT, sim=True)
            done += 1
            bot_wins += winner not in (None, 0)
        print(
            f"  {n}-player self-play: {done} games used ({stalled} stalled and skipped), bots won {bot_wins}/{max(done, 1)}"
            f"   ({time.time() - t0:.0f}s)"
        )
    for st in states.values():
        store.save(st)


def evaluate(states, modes, difficulty, games, rng, samples):
    """Print how often the bots win against the copy, without and with their memory."""
    print(f"\nEvaluation against the clone of you ({games} games per line, difficulty {difficulty})")
    print("  mode      bots WITHOUT memory        bots WITH stored memory")
    for n in modes:
        row = []
        for use in (False, True):
            bw = hw = dr = sl = 0
            for _ in range(games):
                _, winner, stalled = play_one(states, n, difficulty, rng, samples, use_memory=use)
                if stalled:
                    sl += 1
                elif winner is None:
                    dr += 1
                elif winner == 0:
                    hw += 1
                else:
                    bw += 1
            row.append(f"bots {bw:>3} | clone {hw:>3} | draw {dr:>2} | stall {sl:>2}")
        print(f"  {n}-player   {row[0]}     {row[1]}")


def practice():
    """Rebuild the memory from your games, then do what the options ask for."""
    ap = argparse.ArgumentParser(description="solve the 2-player game, or rebuild and test the old bot's memory")
    ap.add_argument("step", choices=("solve", "practice"))
    ap.add_argument("--games-folder", default=GAMES_DIR)
    ap.add_argument("--status", action="store_true", help="only show what the bots know")
    ap.add_argument(
        "--selfplay", type=int, default=0, metavar="GAMES", help="practice games per mode against the clone"
    )
    ap.add_argument("--eval", type=int, default=0, metavar="GAMES", help="evaluation games per mode and per brain")
    ap.add_argument("--difficulty", choices=("easy", "normal", "hard"), default="hard")
    ap.add_argument("--modes", default="2,3", help="player counts to simulate, e.g. 2,3,5 (5 is slow)")
    ap.add_argument("--samples", type=int, default=40, help="look-ahead samples for 3+ player simulation (speed)")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    if args.step == "solve":
        solve_duel()
        return
    store = BotStore(os.path.join(args.games_folder, "old_bot"))
    apply_params(store.load_params())
    records = store.records()
    rng = random.Random(args.seed)
    modes = [int(m) for m in args.modes.split(",") if m.strip()]
    if args.status:
        status(store, records)
        return
    print(f"Rebuilding the 4 bot files from {len(records)} recorded game(s) ...")
    states = rebuild(store, records)
    if records:
        print("Tuning on your recorded games (nothing simulated):")
        apply_params(update_params(store, records))
    if args.selfplay:
        print("Self-play against a clone of you:")
        selfplay(store, states, args.selfplay, modes, args.difficulty, rng, args.samples)
    print("Saved:")
    for slot in range(1, MAX_SLOT + 1):
        print(f"  {store.memory_path(slot)}")
    if args.eval:
        evaluate(states, modes, args.difficulty, args.eval, rng, args.samples)
    print()
    status(store, records)


if __name__ == "__main__":
    practice()
