"""Motor periphery + reward bookkeeping. The DECISIONS live in cortex weights.

This module intentionally contains NO behavioural if-else policy: every
action comes from cortex.choose(). What remains here is body mechanics
(move/arrive), drive metabolism (L0), event plumbing, and reward assignment
(what counts as good/bad for this species — its "glands", not its mind).
"""
import json
import numpy as np
import os
import random
import time

from .play import CENTER
from .state import clamp
from .world import FURNITURE
from .cortex import ACTIONS, GRID, Cortex

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DREAMS_PATH = os.path.join(DATA_DIR, "dreams.jsonl")

SPEED = 0.05          # world units / s
ARRIVE = 0.045
DECIDE_EVERY = 2      # ticks between cortex decisions (0.2 s — never idle-brain)


def is_night(now=None):
    h = time.localtime(now).tm_hour
    return h >= 23 or h < 7


class Agent:
    def __init__(self, state, world, minds, reflex, mono, senses, seed=None):
        self.st = state
        self.w = world
        self.minds = minds
        self.rf = reflex
        self.mono = mono
        self.senses = senses
        self.cortex = Cortex(state, seed=seed)
        self.target = None            # (id, kind, x, y)
        self.best_distance = float("inf")
        self.last_progress = 0.0
        self.eating = False
        self.sleep_accum = 0.0
        self.was_sleeping = False
        self.last_cell = None
        self.recent_scolds = []       # ts list for 分寸感 (propriety) behaviour
        self.last_owner_approach = 0.0
        self._tick_n = 0
        self._decide_in = 1
        self._pend_r = 0.0
        self._action = "WANDER"
        self._last_save = 0.0
        self.sim_t = 0.0
        self.cue_time = -1e9
        self.pause_until = 0.0
        self.play_left = 0
        # Playing must not change the environment's random stream.
        self.play_rng = random.Random()
        self.play_rng.setstate(random.getstate())
        self.play_goal = None
        self.play_ready = 0.0
        self.owner_was_present = False
        self.rf.clock = lambda: self.sim_t     # body feels simulated time

    # ------------------------------------------------------------- events
    def _handle_interactions(self):
        for ev in self.st.pop_events():
            self.play_left = 0
            self.pause_until = 0.0
            act = ev.get("action")
            if act in ("signalA", "signalB"):
                door = FURNITURE["door"]
                self._hear_cue(act, (door["x"], door["y"] + 0.06))
            elif act == "feed":
                self.st.stats["feed_count_today"] += 1
                if self.sim_t - self.cue_time < 6:
                    self.cortex.associate(1.0)
                if self.sim_t - self.cue_time < 6 and self.cortex.stim_xy is not None:
                    # food lands WHERE the call came from (Pavlovian place)
                    self._set_target("foodcue", "bowl", *self.cortex.stim_xy)
                self.cortex.impulsive("FORAGE", 0.4)
                self.rf.on_salient_event("feed", (FURNITURE["bowl"]["x"], FURNITURE["bowl"]["y"]), 0.4, 0.6)
                self.mono.fire("EATEN", force=True)
                self._decide_in = 1
            elif act == "pet":
                if self.sim_t - self.cue_time < 6:
                    self.cortex.associate(0.7)
                self.st.stats["pet_count_today"] += 1
                with self.st.lock:
                    self.st.drives["loneliness"] = clamp(self.st.drives["loneliness"] - 0.35)
                    self.st.drives["vigilance"] = clamp(self.st.drives["vigilance"] - 0.25)
                    self.st.valence = clamp(self.st.valence * 0.7 + 0.35, -1, 1)
                    self.st.pet["anim"] = "purr"
                self.cortex.outcome_bias[ACTIONS.index("SEEK_OWNER")] *= 0.35
                self._reward(0.6)
                self.mono.fire("PETTED", force=True)
            elif act == "talk":
                with self.st.lock:
                    self.st.drives["loneliness"] = clamp(self.st.drives["loneliness"] - 0.12)
                    self.st.drives["curiosity"] = clamp(self.st.drives["curiosity"] + 0.08)
                self.rf.on_salient_event("talk", (FURNITURE["door"]["x"], FURNITURE["door"]["y"]), 0.5, 0.2)
                self._reward(0.05)
                self.mono.fire("IDLE")
            elif act == "scold":
                self.st.stats["scold_count_today"] += 1
                self.eating = False
                self.target = None
                self.recent_scolds = [t for t in self.recent_scolds if self.sim_t - t < 600] + [self.sim_t]
                with self.st.lock:
                    self.st.drives["vigilance"] = clamp(self.st.drives["vigilance"] + 0.5)
                    self.st.valence = clamp(self.st.valence * 0.7 - 0.35, -1, 1)
                src = (FURNITURE["door"]["x"], FURNITURE["door"]["y"])
                self.rf.on_salient_event("scold", src, 0.85, -0.6)
                if self.sim_t - self.cue_time < 6:
                    self.cortex.associate(-1.0)
                self.cortex.outcome_bias[ACTIONS.index("SEEK_OWNER")] = -3
                self.cortex.mark_at(src, -0.6)
                self.cortex.impulsive("AVOID", 1.0)
                self._reward(-0.8)
                self.mono.fire("SCOLDED", force=True)
                self._decide_in = 1
            elif act == "throw_toy":
                t = self.w.spawn_toy()
                with self.st.lock:
                    self.st.drives["curiosity"] = clamp(self.st.drives["curiosity"] + 0.3)
                    self.st.drives["boredom"] = clamp(self.st.drives["boredom"] - 0.4)
                self.rf.on_salient_event("toy", (t.x, t.y), 0.6, 0.4)
                self.cortex.impulsive("PLAY", 0.9)
                self.mono.fire("TOY_THROWN", force=True)
                self._decide_in = 1

    def _hear_cue(self, kind, xy):
        self.play_left = 0
        self.cortex.stimulus(kind, xy)
        self.cue_time = self.sim_t
        self.pause_until = 0.0
        self.target = None
        self.eating = False
        self.st.brain_state = "IDLE"
        self._decide_in = 1

    def _drain_senses(self):
        for ev in self.senses.poll_events():
            kind, xy = ev["kind"], ev["xy"]
            self.rf.on_salient_event(kind, xy, ev["surprise"], ev["valence"])
            if kind in ("signalA", "signalB"):
                self._hear_cue(kind, xy)
            elif ev["valence"] > 0.5:
                self.cortex.impulsive("PLAY", 0.5)
                self.cortex.mark_at(xy, 0.4 * ev["valence"])   # where good things happen
                self._reward(0.25 * ev["valence"])
            elif ev["valence"] < -0.3:
                self.cortex.mark_at(xy, ev["valence"])
                self.cortex.impulsive("AVOID", 0.8)
                self._reward(ev["valence"])
                self.cortex.save()                              # danger writes to disk now

    # -------------------------------------------------------------- drives
    def _tick_drives(self, dt):
        s = self.st
        awake = s.brain_state != "SLEEP"
        night = is_night()
        owner = s.owner_present()
        d = s.drives
        if awake:
            d["energy"] = clamp(d["energy"] - 0.00010 * dt * (1.6 if self.target else 1.0))
            d["sleepiness"] = clamp(d["sleepiness"] + (0.00040 if night else 0.000045) * dt * 10)
        else:
            d["energy"] = clamp(d["energy"] + 0.00050 * dt * 10)
            d["sleepiness"] = clamp(d["sleepiness"] - 0.00075 * dt * 10)
        d["loneliness"] = clamp(d["loneliness"] + (0.0 if owner else 0.00012 * dt * 10))
        max_progress = max([m.progress_ema for m in self.minds.minds.values()] or [0])
        if awake and max_progress <= 0.001:
            d["boredom"] = clamp(d["boredom"] + 0.00008 * dt * 10)
        d["curiosity"] = clamp(d["curiosity"] + 0.00005 * dt * 10)
        home_bonus = 0.03 if self._near(FURNITURE["bed"]["x"], FURNITURE["bed"]["y"], 0.12) else 0.01
        d["vigilance"] = clamp(d["vigilance"] - home_bonus * dt * 10 * (0 if s.brain_state == "STARTLED" else 1))
        if owner:
            h = time.localtime().tm_hour
            s.owner_hours[h] = s.owner_hours.get(h, 0) + dt / 60.0

    # ------------------------------------------------------------- movement
    def _set_target(self, tid, kind, x, y):
        self.target = (tid, kind, x, y)
        self.best_distance = float("inf")
        self.last_progress = self.sim_t

    def _near(self, x, y, r=ARRIVE):
        p = self.st.pet
        return ((p["x"] - x) ** 2 + (p["y"] - y) ** 2) ** 0.5 < r

    def _move_toward(self, dt, x, y):
        p = self.st.pet
        dx, dy = x - p["x"], y - p["y"]
        n = (dx * dx + dy * dy) ** 0.5
        if n < 1e-4:
            return True
        step = SPEED * dt
        p["x"] += dx / n * min(step, n)
        p["y"] += dy / n * min(step, n)
        p["facing"] = 1.0 if abs(dx) > 0.005 else p["facing"]
        p["anim"] = "walk"
        p["speed"] = SPEED
        return n <= ARRIVE

    def _reward(self, r):
        self._pend_r += r

    # -------------------------------------------------- perception for cortex
    def _best_cand(self):
        best, best_score = None, -1.0
        targets = self.w.interactive_targets()
        drives = self.st.drives
        if self.sim_t >= self.play_ready and drives["energy"] >= 0.3 and drives["sleepiness"] <= 0.85:
            memory = self.st.play_memory
            novelty = 1 / (1 + memory.sounds)
            appeal = (0.20 + 0.22 * novelty) * (0.5 + 0.5 * drives["curiosity"])
            targets.append((appeal, "surface", "surface", *CENTER))
        for c in targets:
            appeal, tid, kind, x, y = c
            if appeal <= 0.08:
                continue
            d = ((self.st.pet["x"] - x) ** 2 + (self.st.pet["y"] - y) ** 2) ** 0.5
            cell_x, cell_y = min(11, int(x * 12)), min(11, int(y * 12))
            danger = self.cortex.avert_map[max(0,cell_y-1):cell_y+2, max(0,cell_x-1):cell_x+2].max()
            score = appeal - 0.15 * d - danger
            if score < 0:
                continue
            if score > best_score:
                m = self.minds.get(tid, kind)
                best_score = score
                best = {"dx": (x - self.st.pet["x"]) * 2, "dy": (y - self.st.pet["y"]) * 2,
                        "appeal": appeal, "novelty": max(0.0, 1.0 - m.observations / 40.0),
                        "valence": m.valence, "kind": kind, "tid": tid, "x": x, "y": y}
        # remembered good places (cognitive map, learned + persisted)
        rm = self.cortex.reward_map
        if rm.max() > 0.3:
            cy, cx = np.unravel_index(int(rm.argmax()), rm.shape)
            hx, hy = (cx + 0.5) / 12.0, (cy + 0.5) / 12.0
            amax = self.cortex.avert_map[cy, cx]
            if amax < 0.3:
                d = ((self.st.pet["x"] - hx) ** 2 + (self.st.pet["y"] - hy) ** 2) ** 0.5
                score = float(rm.max()) * 1.2 - 0.15 * d
                if best is None or score > best_score:
                    best = {"dx": (hx - self.st.pet["x"]) * 2, "dy": (hy - self.st.pet["y"]) * 2,
                            "appeal": float(rm.max()), "novelty": 0.0, "valence": 0.5,
                            "kind": "memory", "tid": f"hot{cx}{cy}", "x": hx, "y": hy}
        return best

    # --------------------------------------------------------------- decide
    def _decide(self):
        s = self.st
        cand = self._best_cand()
        bowl = FURNITURE["bowl"]
        bed = FURNITURE["bed"]
        v = self.cortex.state_vector(
            cand,
            bowl_d=((bowl["x"] - s.pet["x"]) * 2, (bowl["y"] - s.pet["y"]) * 2),
            bed_d=((bed["x"] - s.pet["x"]) * 2, (bed["y"] - s.pet["y"]) * 2),
            owner=s.owner_present(), night=is_night())
        if self._pend_r != 0.0:
            self.cortex.reward(self._pend_r, v)
            self._pend_r = 0.0
        a = self.cortex.choose(v)
        self._action = ACTIONS[a]
        behavior = s.behavior
        behavior["decisions"] += 1
        if behavior["action"] != self._action:
            behavior["switches"] += 1
        behavior["action"] = self._action
        if self._tick_n % 250 == 0:
            self.cortex.save()
        if self._action == "FORAGE":
            self._set_target("bowl", "bowl", bowl["x"], bowl["y"])
        elif self._action == "SLEEP":
            self._set_target("bed", "bed", bed["x"], bed["y"])
        elif self._action == "SEEK_OWNER":
            self._set_target("door", "door", FURNITURE["door"]["x"], FURNITURE["door"]["y"] + 0.06)
        elif self._action == "APPROACH":
            if self.cortex.stim_xy is not None:
                self._set_target("stim", "stim", *self.cortex.stim_xy)
            else:
                self._action = "WANDER"
        elif self._action == "AVOID":
            if self.cortex.stim_xy is not None:
                ax, ay = self.cortex.stim_xy
                fx = clamp(s.pet["x"] + (s.pet["x"] - ax) * 2, 0.05, 0.95)
                fy = clamp(s.pet["y"] + (s.pet["y"] - ay) * 2, 0.05, 0.95)
                self._set_target("flee", "flee", fx, fy)
            else:
                self._set_target("bed", "bed", bed["x"] - 0.08, bed["y"] - 0.05)
        elif self._action == "PLAY":
            if cand is not None:
                self._set_target(cand["tid"], cand["kind"], cand["x"], cand["y"])
            else:
                self._action = "WANDER"
        if self._action == "WANDER":
            wx, wy, visits = self.cortex.exploration_target()
            self._set_target("wander", "wander", wx, wy)
            s.behavior["last_exploration"] = {"x": round(wx, 3), "y": round(wy, 3),
                                              "previous_visits": visits}
        STATE_OF = {"WANDER": "IDLE", "FORAGE": "FORAGE", "SLEEP": "IDLE", "PLAY": "SNIFF",
                    "APPROACH": "SNIFF", "AVOID": "HIDE", "SEEK_OWNER": "SEEK_OWNER"}
        s.brain_state = STATE_OF[self._action]

    # --------------------------------------------------------------- L3 sleep
    def _consolidate(self):
        s = self.st
        metrics = self.cortex.consolidate()
        metrics["ts"] = time.time()
        metrics["objects"] = len(self.minds.minds)
        for m in self.minds.minds.values():
            m.boredom = max(0.0, m.boredom - 0.15)   # sleep resets frustration
        if not metrics.get("skipped"):
            s.stats["sleep_sessions_today"] += 1
            s.stats["sleep_tuning_count"] += 1
            s.push_thought("Zzz……白天的事在脑子里又跑了一遍。")
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(DREAMS_PATH, "a") as f:
            f.write(json.dumps(metrics) + "\n")

    # ----------------------------------------------------------------- tick
    def tick(self, dt):
        s = self.st
        self.sim_t += dt
        cell = (min(GRID - 1, int(s.pet["y"] * GRID)), min(GRID - 1, int(s.pet["x"] * GRID)))
        if cell != self.last_cell:
            self.cortex.visits[cell] += 1
            self.last_cell = cell
        # heartbeat: small-animal physiology, modulated by inner state —
        # fear/excitement race it, sleep slows it. Never a constant.
        awake = s.brain_state != "SLEEP"
        if awake:
            excite = (s.drives["vigilance"] * 0.55
                      + (1.0 - s.drives["energy"]) * 0.15
                      + (0.35 if s.brain_state in ("PLAY", "FORAGE", "SEEK_OWNER") else 0.0))
            target_bpm = 95.0 + 115.0 * excite
        else:
            target_bpm = 42.0 + 18.0 * s.drives["sleepiness"]
        hr = s.proprio.get("heart_rate", 120.0)
        s.proprio["heart_rate"] = hr + (target_bpm - hr) * min(1.0, dt * 1.5) \
            + random.uniform(-1.5, 1.5)
        s.roll_day_if_needed()
        owner = s.owner_present()
        if owner and not self.owner_was_present:
            door = FURNITURE["door"]
            self.senses.inject("signalA", (door["x"], door["y"] + 0.06), 0.4, 0)
        self.owner_was_present = owner
        self._drain_senses()
        self._handle_interactions()
        self._tick_drives(dt)
        self.cortex.outcome_bias *= np.exp(-dt / 120)
        if self.cortex.stim and self.sim_t - self.cue_time > 90:
            self.cortex.stim, self.cortex.stim_xy = 0, None
        self._tick_n += 1
        if awake and self._tick_n % 5 == 0:
            self.w.sense_nearby(s.pet["x"], s.pet["y"])

        if self.rf.tick(dt):
            self.play_left = 0          # spinal reflex overrides everything
            self._decide_in = 1
            return

        now = time.time()
        if now - self._last_save > 60.0:
            self.cortex.save()
            self._last_save = now

        # ---- sleeping body routine (metabolism, not policy) ----
        if s.brain_state == "SLEEP":
            self.sleep_accum += dt
            s.pet["anim"] = "sleep"
            self._reward(0.002)
            if self.sleep_accum > 20 and not self.was_sleeping:
                self.was_sleeping = True
                self._consolidate()
            if s.drives["sleepiness"] < 0.30 or s.drives["energy"] < 0.18:
                self.sleep_accum = 0.0
                s.brain_state = "IDLE"
                self._decide_in = 1
            return

        if self.sim_t < self.pause_until:
            return
        if self.play_left:
            if s.drives["energy"] < 0.3 or s.drives["sleepiness"] > 0.85:
                self.play_left = 0
            else:
                self._play_stroke()
                return
        if self.eating and s.drives["energy"] < 0.83:
            self._on_arrive("bowl", "bowl", s.pet["x"], s.pet["y"])
            return
        self.eating = False
        # ---- arrived? ----
        if self.target is not None:
            tid, kind, tx, ty = self.target
            obj = self.w.toys.get(tid) or self.w.bugs.get(tid)
            if obj is not None:
                tx, ty = obj.x, obj.y
            distance = float(np.hypot(s.pet["x"] - tx, s.pet["y"] - ty))
            if distance + 0.015 < self.best_distance:
                self.best_distance = distance
                self.last_progress = self.sim_t
            if self.sim_t - self.last_progress > 4:
                index = ACTIONS.index(self._action)
                self.cortex.outcome_bias[index] = max(-3.0, self.cortex.outcome_bias[index] - 0.7)
                s.record_outcome("no_progress")
                self.target = None
                self._decide_in = 1
                return
            if self._move_toward(dt, tx, ty):
                self._on_arrive(tid, kind, tx, ty)
                self.target = None
            return

        # ---- else decide at cortex cadence ----
        self._decide_in -= 1
        if self._decide_in <= 0:
            self._decide_in = DECIDE_EVERY
            self._decide()

    def _play_stroke(self):
        s = self.st
        with s.lock:
            before = [p.copy() for p in s.surface.pieces]
            motor, goal = s.play_memory.choose(before, self.play_rng, self.play_goal)
            event = s.surface.stroke(motor)
            s.play_memory.observe(motor, before, s.surface.pieces, event, goal)
            s.behavior["play"] = {"motor": motor, "goal": goal, "event": event,
                                  "strokes": s.play_memory.strokes, "sounds": s.play_memory.sounds}
            if event:
                s.record_outcome(event)
            s.brain_state = "PLAY"
            s.pet["anim"] = "pounce"
        self.play_left -= 1
        if event:
            # A repeated expected consequence satisfies interest for longer.
            self.play_left = 0
            self.play_ready = self.sim_t + min(300, 30 + 15 * s.play_memory.visits[event])
        self.pause_until = self.sim_t + 0.45

    def _on_arrive(self, tid, kind, x, y):
        s = self.st
        if kind == "bowl":
            self.eating = s.drives["energy"] < 0.80
            s.pet["anim"] = "sniff"
            s.brain_state = "FORAGE"
            before = s.drives["energy"]
            with s.lock:
                s.drives["energy"] = clamp(s.drives["energy"] + 0.02)
            s.record_outcome("ate")
            self._reward(2.0 * (s.drives["energy"] - before) * (1.0 - before))
            if s.drives["energy"] > 0.95:
                self.eating = False
        elif kind in ("toy", "bug"):
            m = self.minds.get(tid, kind)
            m.observe(m.step_signal())
            s.brain_state = "PLAY" if kind == "bug" else "SNIFF"
            s.pet["anim"] = "pounce" if kind == "bug" else "sniff"
            novelty = max(0.0, 1.0 - m.observations / 40.0)
            s.drives["boredom"] = clamp(s.drives["boredom"] - 0.03 * novelty)
            self._reward(0.5 * novelty + m.progress_ema - 0.05)
            if random.random() < 0.12:
                self.mono.fire("PLAY" if kind == "bug" else "SNIFF")
        elif kind == "surface":
            self.play_goal = s.play_memory.pick_goal(self.play_rng)
            self.play_left = 12
            self.play_ready = self.sim_t + 35
        elif kind == "memory":
            # Searching a remembered place without finding the expected reward
            # weakens the prediction, so it can try another place.
            self.cortex.reward_map[min(11, int(y*12)), min(11, int(x*12))] *= 0.65
        elif kind == "wander":
            s.record_outcome("explored")
        elif kind == "tv":
            m = self.minds.get("tv", "tv")
            m.observe(m.step_signal())
            self._reward(0.1 if m.progress_ema > 0.002 else -0.15)
        elif kind == "bed":
            s.brain_state = "SLEEP"
            s.record_outcome("reached_bed")
            self.was_sleeping = False
            self.sleep_accum = 0.0
        elif kind == "door":
            s.brain_state = "SEEK_OWNER"
            present = s.owner_present()
            result = 0.4 if present else -0.25
            self._reward(result)
            index = ACTIONS.index("SEEK_OWNER")
            self.cortex.outcome_bias[index] = np.clip(self.cortex.outcome_bias[index] + result * 2, -3, 1)
            s.record_outcome("owner_present" if present else "empty_door")
            if present:
                s.drives["loneliness"] = clamp(s.drives["loneliness"] - 0.12)
            if time.time() - self.last_owner_approach > 30:
                self.last_owner_approach = time.time()
                self.mono.fire("SEEK_OWNER")
        elif kind == "stim":
            # A cue alone provides no reward.
            s.pet["anim"] = "sniff"
            self.pause_until = self.sim_t + 2.5
        elif kind == "flee":
            self.pause_until = self.sim_t + 2.5
            self._reward(0.1)                  # relief of distance
