"""
CAMPFIRE - WHAT EVERYBODY DOES
==============================
Everybody shows their choice with their hands, looks around and reacts; who is out falls, sits up again and stays on
their stump.  While you choose, the friends pass the time (a part of CampView).

    the animations after a round    who does what, and when (plan)
    passing the time                what the friends do between the rounds
    sounds of the round             claps, shots and applause at the right moment
    people                          drawing the friends and the player

Which reaction fits which situation is written in assets/data/friends_show.json, the order and speed of the pictures in
assets/data/friends.json: change those two, not this file.
"""

import math
import os
import random
import time
from collections import defaultdict

import pygame

from ..screens.table import ACT_COLOR, lerp
from ..settings import ASSETS
from .scenery import pic, put
from .shots_and_sounds import SHOT_SOUNDS, play_sound

# ============================================================================
#  THE END OF THE GAME: STANDING UP
# ============================================================================
# the end of the game, in seconds after everybody begins to stand up
STAND_UP = (
    (0.0, 0),
    (0.35, 1),
    (0.6, 2),
    (0.78, 3),
    (0.95, 4),
    (1.7, 5),
    (1.95, 6),
)  # friends: (from, picture of ID_leave.png)
YOU_STAND_UP = ((0.0, 5), (0.6, 2), (0.76, 1), (0.92, 0))  # the player: pictures of YOU_walk_sit.png
YOU_WALK, YOU_STEPS = (1.0, 1.85), 8  # then the player walks away from the stump: from, to, number of pictures
YOU_PLACES = (318, 302, 104), (
    259,
    297,
    103,
)  # from where to where (x, y of the feet, height; at most 104); the fire stays in sight
LEAVE_UP = 24  # these pictures are that much higher than the others


# ============================================================================
#  ACTING
# ============================================================================
class Acting:
    """The part of CampView that moves the people."""

    # ---- the animations after a round
    def clip(self, pid, name):
        """The frames of one action as [(picture, warm light)], or None when the library has no such picture."""
        key = (pid, name)
        if key not in self.clips:
            who = "YOU" if pid == 0 else self.cast.members[self.slot[pid]]["id"]
            path = f"{self.lib['folder']}/{who}_{name}"
            w = self.lib["you_wide" if pid == 0 else "wide"].get(name, self.frame[0])
            frames = None
            if os.path.isfile(os.path.join(ASSETS, path + ".png")):
                strip, frames = pic(path), []
                for k in range(strip.get_width() // w):
                    im = strip.subsurface((w * k, 0, w, strip.get_height()))
                    if pid and self._right(pid):
                        im = pygame.transform.flip(im, True, False)
                    warm = im.copy()
                    warm.fill((78, 33, 5, 0), special_flags=pygame.BLEND_RGBA_ADD)
                    frames.append((im, warm))
            self.clips[key] = frames or None
        return self.clips[key]

    def clip_exists(self, pid, name):
        """True when this friend has the action (the twig belongs to one friend only)."""
        who = "YOU" if pid == 0 else self.cast.members[self.slot[pid]]["id"]
        return os.path.isfile(os.path.join(ASSETS, self.lib["folder"], f"{who}_{name}.png"))

    def _right(self, pid):
        """True for friends on the right of the fire: their pictures are mirrored."""
        return self.trip.seats[self.slot[pid]]["base"][0] > 318

    def _toward(self, pid, name, other):
        """The picture strip in which this action is turned to somebody or the usual one."""
        x, y = self.trip.seats[self.slot[pid]]["base"]
        ox, oy = self.trip.seats[self.slot[other]]["base"]
        if pid == 0:  # seen from behind: five directions from left to right
            angle = math.degrees(math.atan2(y - oy, ox - x))
            way = min(
                (("_r1", 31), ("_r2", 60), ("_mid", 90), ("_l2", 120), ("_l1", 149)), key=lambda w: abs(w[1] - angle)
            )[0]
        else:
            dx = (x - ox) if self._right(pid) else (ox - x)  # towards the fire
            angle = math.degrees(math.atan2(y - oy, max(dx, 1)))
            way = (
                "_back"
                if dx < -20
                else "_up" if angle > 12 else "" if angle > -14 else "_low" if angle > -50 else "_down"
            )
        return name + way if self.clip_exists(pid, name + way) else name

    def _look(self, pid, other):
        """The frame of 'look' that looks at somebody or None = straight on."""
        x, y = self.trip.seats[self.slot[pid]]["base"]
        ox, oy = self.trip.seats[self.slot[other]]["base"]
        if pid == 0:
            return None if abs(ox - x) < 20 else 0 if ox < x - 120 else 1 if ox < x else 2 if ox < x + 120 else 3
        if other == 0:
            return 2
        if (ox > x) == self._right(pid):  # away from the fire
            return 3
        return 1 if oy < y - 12 else 0

    def _mood(self, mood, act, death, events, armed, more, reloads):
        """Finer moods: they look at what they did themselves and at who else is out.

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
        if act == "bomb":  # paid for everybody and hit nobody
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
        self.phase, self.fresh = "reveal", set(death)
        rules, acts, events, plans = self.rules, outcome["actions"], outcome["events"], {}
        pos = self.layout(players)
        sign = {
            pid: self._toward(pid, a["action"], a["target"]) if a["action"] in ("shoot", "mg") else a["action"]
            for pid, a in acts.items()
        }
        if rnd == 1:  # who has attacked whom how often in this match (and in its REPLAY)
            self.grudge = defaultdict(int)
        stare = {}
        for kind, a, t in events:  # attacked twice by the same person and still there: a long look at them
            for pid, by in ((t, a), (a, t)) if kind == "cancel" else ((t, a),) if kind == "blocked" else ():
                self.grudge[pid, by] += 1
                if (
                    not hasty
                    and self.grudge[pid, by] >= 2
                    and pid not in stare
                    and pid not in death
                    and by not in death
                ):
                    stare[pid] = by
                    self.grudge[pid, by] = 0
        landed = [(it["t0"] + it["dur"], it["p0"], it["p1"]) for it in sched if it["k"] in ("bullet", "beam")]
        r = random.Random(
            f"{self.luck} {rnd}"
        )  # new dice in every round, the same ones in its REPLAY; the bots' dice are not touched
        endings = rules["out"][-1][
            0
        ]  # playing dead is as likely as each other ending, but only one of those who are out may do it
        ways = 1 + (len(endings) if isinstance(endings, list) else 1)
        liar = next((pid for pid in r.sample(sorted(death), len(death)) if r.random() < 1 / ways), None)
        for p in players:
            pid = p["id"]
            steps = plans[pid] = []

            def add(name, seconds, frame=None):
                """Put the next action behind the last one."""
                t0 = steps[-1][1]
                steps.append((t0, min(total, t0 + seconds), name, frame))

            self.pastime.pop(pid, None)
            steps.append((-self.lead, 0.0, "clap", None))
            if pid not in acts:  # out since an earlier round: claps with the others, then goes on passing the time
                continue
            if pid in death:
                steps.append((rules["sign_at"], death[pid], sign[pid], None))
                todo = rules["out"]
                if pid == liar:  # plays dead, then sits up again
                    todo = rules["out_lie"]
                pace = min(1.0, (total - death[pid]) / sum(sec for _, sec in todo))
                for name, sec in todo:  # a list of names: one of them by chance
                    add(r.choice(name) if isinstance(name, list) else name, sec * pace)
                continue
            if hasty:
                steps.append((rules["sign_at"], total, sign[pid], None))
                continue
            mine = [e for e in events if pid in e[1:]]
            did = {kind for kind, a, _ in mine if a == pid}
            got = {kind for kind, _, t in mine if t == pid}
            mood = (
                "won"
                if did & {"hit", "mg"}
                else (
                    "reflected"
                    if "reflected" in got
                    else (
                        "blocked"
                        if "blocked" in got
                        else "clash" if "cancel" in did | got else "failed" if did else "saw_out" if death else "quiet"
                    )
                )
            )
            most = max(q["bullets"] for q in players if q["alive"])
            mood = self._mood(
                mood,
                acts[pid]["action"],
                death,
                events,
                most > 0,
                most > p["bullets"],
                any(a["action"] == "reload" for a in acts.values()),
            )
            seen = [t for t, a, b in landed if pos[pid] in (a, b)] or [t for t, _, _ in landed] or [1.5]
            at = max(seen) + r.uniform(0.05, 0.35)
            steps.append((rules["sign_at"], at, sign[pid], None))
            feeling = r.choice(rules["feelings"][mood])
            if pid in stare:
                feeling = "glare"
                add(self._toward(pid, "glare", stare[pid]), rules["longer"].get("glare", 2.0))
            else:
                add(feeling, rules["longer"].get(feeling, rules["feeling_seconds"]))
            if feeling == "around":  # already looks at everybody
                continue
            others = [q["id"] for q in players if q["id"] != pid and q["id"] in acts]
            r.shuffle(others)
            first = {x for e in mine for x in e[1:]} | set(death)  # who mattered in this round comes first
            others.sort(key=lambda q: q not in first)
            for q in others[: rules["looks"]]:
                if steps[-1][1] + rules["look_seconds"] + 1.2 > total:
                    break
                frame = self._look(pid, q)
                add("breathe" if frame is None else "look", rules["look_seconds"], frame)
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
                    play = self.lib["you_play" if pid == 0 else "round_play"].get(name)
                    if play:
                        k = int(dt * play["fps"])
                        if name == "around":  # not everybody the same way at the same moment
                            k = (k + 3 * pid) % len(play["order"])
                        frame = play["order"][k] if k < len(play["order"]) else play["stay"]
                    else:
                        k = int(dt * rules["fps"].get(name, 5))
                        frame = k % len(frames) if name in rules["again_and_again"] else k
                return name, min(frame, len(frames) - 1), dt, dt / (t1 - t0)
        now = time.time() + pid * 0.4
        playing = self.show_plan and self.show_plan.get(pid) and t < self.show_plan[pid][-1][1]
        does = (None, 0, 0.0, 1.0) if playing else self._pass_time(pid)
        return does if does[0] or pid else ("breathe", int(now * rules["fps"]["breathe"]) % 2, 0.0, 1.0)

    # ---- passing the time
    def _pass_time(self, pid):
        """What somebody does between the rounds: applause for the winner, or something from the list 'idle'."""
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
            if pid == self.winner and dt % 4.2 < 2.9:  # proud, then waves
                return picture("proud", dt % 4.2) if dt % 4.2 < 1.5 else picture("wave", dt % 4.2 - 1.5)
            if pid != self.winner and dt < rules["applause_seconds"]:
                play = self._play(pid, "cheer")
                return picture("cheer", (dt + pid * 0.05) % (len(play["order"]) / play["fps"]))
            if pid == self.winner:
                return rest
        out = pid in self.out and self.phase != "over"
        what = (
            rules["idle"].get("out" if out else self.phase) if pid or out else None
        )  # the player only sits while playing
        doing = self.pastime.get(pid)
        if doing and now < doing[2]:
            return picture(doing[0], now - doing[1]) if doing[0] else rest
        if not what or out and pid in self.fresh:
            return rest
        name, last = None, doing[0] if doing else ""
        if doing is None and what.get("first"):  # who has just got up again smiles first
            name = what["first"]
        elif (
            last is None or doing is None and self.phase == "ready"
        ):  # after a rest comes an action, and the other way round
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

    # ---- sounds of the round
    def sounds(self):
        """pa, pa before the choices, and applause for the winner."""
        if self.phase == "over":
            if self.winner is not None and time.time() - self.won_at < self.rules["applause_seconds"]:
                play = self.lib["round_play"]["cheer"]
                k = int((time.time() - self.won_at) * play["fps"])
                if k != self.clapped and play["order"][k % len(play["order"])] == 1:
                    play_sound("pa1.ogg" if k % 2 else "pa2.ogg", 0.45)
                self.clapped = k
            return
        for i, (at, name) in enumerate(self.lib["clap"]["sounds"]):
            if self.show_t + self.lead >= at and self.clapped == i:
                self.clapped = i + 1
                if self.show_t < 0:  # not when the player has skipped the claps
                    play_sound(name)
        while self.shot_sounds and self.show_t >= self.shot_sounds[0][0]:
            at, what = self.shot_sounds.pop(0)
            if self.show_t - at < 0.25:  # not when the player has skipped the shots
                name, volume = SHOT_SOUNDS[what]
                if name:
                    play_sound(name, volume)

    @staticmethod
    def _shot_sounds(sched, death):
        """What is heard in this round: [(time, name in SHOT_SOUNDS), ...].  The same sound only once at the same moment."""
        heard = {(at, "out") for at in death.values()}
        for it in sched:
            what = {
                ("ring", ACT_COLOR["bomb"]): "bomb",
                ("bullet", ACT_COLOR["shoot"]): "shoot",
                ("bullet", ACT_COLOR["reflect"]): "reflect",
                ("shield", ACT_COLOR["defense"]): "block",
                ("beam", ACT_COLOR["mg"]): "mg",
            }.get((it["k"], it["col"]))
            if what:
                heard.add((it["t0"], what))
        return sorted(heard)

    # ---- people
    def _icon(self, s, name, dt, x, y):
        """The small sign beside a head: '!', a drop, stars or a note."""
        if name not in self.rules["icons"]:
            return
        icon, hold = self.rules["icons"][name]
        strip = pic("emotes/" + icon)
        n, k = strip.get_width() // 32, int(dt * 7)
        if hold is None:
            k %= n
        elif k >= n + hold * 7:
            return
        s.blit(strip, (x - 16, y - 20), (32 * min(k, n - 1), 0, 32, 20))

    def _friend(self, s, slot, t, fire):
        """Draw one friend (called by the opening's scene in depth order)."""
        m, pid = self.cast.members[slot], self.pid[slot]
        x, m["x"] = m["x"], m["x"] + self.shake.get(pid, 0)
        name, k, dt, _ = self._doing(pid)
        if self.phase == "leave":  # the end of the game: everybody stands up
            k = [k for at, k in STAND_UP if self.leave_t >= at + 0.012 * pid * (at > 0)][-1]
            pose, warm = self.clip(pid, "leave")[k]
            left, top = m["x"] - pose.get_width() // 2, m["y"] - self.frame[2] - LEAVE_UP
            s.blit(pose, (left, top))
            put(s, warm, left, top, (0.16, 0.08, 0.34, 0.29, 0.06, 0.15, 0.22, 0.18)[fire] * 0.72)
        elif name:
            pose, warm = self.clip(pid, name)[k]
            back = 1 if self._right(pid) else -1  # the side of the back of the head
            left, top = m["x"] - pose.get_width() // 2, m["y"] - self.frame[2]
            s.blit(pose, (left, top))
            put(s, warm, left, top, (0.16, 0.08, 0.34, 0.29, 0.06, 0.15, 0.22, 0.18)[fire] * 0.72)
            self._icon(s, name, dt, x + 30 * back, m["y"] - (86 if name == "dead" else 90))
        else:
            self.base_draw(s, slot, t, fire)
        m["x"] = x

    def _player(self, s, k, x, y):
        """Draw the player, who is seen from behind (called by the scene instead of Journey.sitting)."""
        x += self.shake.get(0, 0)
        if self.phase == "leave":  # sitting down, played backwards
            pw, ph, foot = self.lib["you_big"]["walk"]
            q = (self.leave_t - YOU_WALK[0]) / (YOU_WALK[1] - YOU_WALK[0])
            if q >= 0:  # some steps to the free ground between the stump and the fire
                q = min(1.0, q)
                (x0, y0, h0), (x1, y1, h1) = YOU_PLACES
                px, py, h = round(lerp(x0, x1, q)), round(lerp(y0, y1, q)), round(lerp(h0, h1, q))
                put(s, self.trip.footshades[h], px, py, 0.9, True)
                if q < 1:
                    self.trip.step_sprite(s, px, py, h, int(q * YOU_STEPS) % 8, -1 if q < 0.85 else 0)
                else:
                    im = pic(self.lib["folder"] + "/YOU_stand")
                    s.blit(im, (px - im.get_width() // 2, py - im.get_height() + 1))
                s.blit(pic(self.lib["folder"] + "/YOU_walk_stump"), (round(x) - pw // 2, round(y) - foot))
                return
            k = [k for at, k in YOU_STAND_UP if self.leave_t >= at][-1]
            s.blit(
                pic(self.lib["folder"] + "/YOU_walk_sit"), (round(x) - pw // 2, round(y) - foot), (pw * k, 0, pw, ph)
            )
            return
        act, frame, dt, _ = self._doing(0)
        im = self.clip(0, act)[frame][0]
        s.blit(im, (round(x) - im.get_width() // 2, round(y) - self.frame[2]))
        self._icon(
            s,
            act,
            dt,
            round(x) + (6 if act == "dead" else 34 if act == "lie" else 0),
            round(y) - (96 if act == "dead" else 86 if act == "lie" else 112),
        )
