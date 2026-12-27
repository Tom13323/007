"""
LAYER 0 - RULES ENGINE
======================
resolve_round() resolves one round for any number of players.  The bots use the same function to look ahead, so they
can never disagree with the real rules.  Nothing here draws or chooses anything.

Actions
    Reload            +1 bullet; defenseless this round
    Shoot             -1 bullet; kills the target unless it defends, reflects or shoots back at you
    Defense           free; blocks Shoot and Bomb
    Bomb              -(living players - 1) bullets; a Shoot at every other player at once
    Reflect           once per game; survives Shoot / Bomb and kills those attackers
    Machine Gun       -10 bullets; kills through Defense and Reflect
    Two players shooting each other cancel.  MG against MG: both die.  MG against Shoot: both die
    (the game's hidden rule).

Rule details
    * bullets and the Reflect charge are spent the moment an action is chosen
    * a Reflect user still kills every Shoot / Bomb attacker even if a Machine Gun kills it in the
      same round (all effects are simultaneous)
    * two Machine Guns at each other: both die; if nobody else is left, the game is a draw
"""

MG_COST = 10


def make_player(pid, name, human=False):
    """Create a new player with 0 bullets, an unused Reflect and alive status."""
    return {"id": pid, "name": name, "bullets": 0, "has_reflect": True, "alive": True, "human": human}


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

    for pid, a in acts.items():  # spend resources immediately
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
    for a, t in sorted(mg_hits):
        if (t, a) in mg_set:
            if a < t:
                events.append(("mg_clash", a, t))
            deaths.update((a, t))
        else:
            events.append(("mg", a, t))
            deaths.add(t)

    seen_cancel = set()
    for a, t in sorted(attacks):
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
