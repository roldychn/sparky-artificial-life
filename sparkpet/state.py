"""L0 brainstem: homeostatic drives, valence, shared state, persistence.

All values live in one SharedState guarded by an RLock. The 10 Hz brainstem
loop (main.py) is the ONLY writer of drive decay/recovery; interactions and
reflexes inject deltas via queued events.
"""
import json
import os
import threading
import time
import uuid

from .play import PlayMemory, PlaySurface

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
PERSIST_PATH = os.path.join(DATA_DIR, "persist.json")

DRIVE_NAMES = ["energy", "curiosity", "loneliness", "boredom", "vigilance", "sleepiness"]

BRAIN_STATES = ["SLEEP", "IDLE", "FORAGE", "PLAY", "SEEK_OWNER", "STARTLED", "HIDE", "SNIFF"]


def clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


class SharedState:
    def __init__(self):
        self.lock = threading.RLock()
        self.t0 = time.time()
        self.drives = {d: 0.5 for d in DRIVE_NAMES}
        self.drives["energy"] = 0.7
        self.valence = 0.3          # long-ish mood, EMA of event valence
        self.brain_state = "IDLE"
        self.pet = {"x": 0.5, "y": 0.6, "facing": 1.0, "anim": "idle", "speed": 0.0}
        self.thoughts = []          # [{ts, text}] last 5 shown
        self.behavior = {"action": None, "decisions": 0, "switches": 0, "last_outcome": None}
        self.surface = PlaySurface()
        self.play_memory = PlayMemory()
        self.experiences = []        # recent distinct outcomes, retained across restarts
        self.events = []            # inbound interaction/reflex events
        self.owner_last_seen = 0.0  # epoch of last dashboard poll
        self.owner_hours = {}       # hour -> present minutes (today)
        self.stats = {
            "sleep_sessions_today": 0,
            "sleep_tuning_count": 0,      # L3 consolidation stubs completed
            "feed_count_today": 0,
            "scold_count_today": 0,
            "pet_count_today": 0,
            "startle_count": 0,
            "last_reflex_ts": 0.0,
        }
        self.proprio = {"body_temp_c": 37.0, "heart_rate": 60.0, "gpu_temp_c": 40.0,
                        "cpu_load": 0.0, "idle_s": 0.0}
        self.day = time.strftime("%Y-%m-%d")
        self.started_at = time.time()
        # per-animal brain file; survives wipe ONLY via save()/load() disk path
        self.brain_file = "brain_" + uuid.uuid4().hex[:8] + ".npz"

    # ------------------------------------------------------------- helpers
    def record_outcome(self, outcome):
        with self.lock:
            self.behavior["last_outcome"] = outcome
            x, y = round(self.pet["x"], 1), round(self.pet["y"], 1)
            episode = {"outcome": outcome, "x": x, "y": y}
            if self.experiences and all(self.experiences[-1][k] == v for k, v in episode.items()):
                return
            self.experiences.append(dict(episode, ts=time.time()))
            self.experiences = self.experiences[-24:]

    def push_thought(self, text):
        text = text[:40]
        with self.lock:
            self.thoughts.append({"ts": time.time(), "text": text})
            self.thoughts = self.thoughts[-8:]

    def push_event(self, ev):
        self._last_ev_kind = ev.get("action") or ev.get("kind") or "nothing"
        with self.lock:
            self.events.append(ev)

    def last_event_kind(self):
        return getattr(self, "_last_ev_kind", "nothing")

    def pop_events(self):
        with self.lock:
            evs, self.events = self.events, []
        return evs

    def owner_present(self):
        return (time.time() - self.owner_last_seen) < 3.0

    def roll_day_if_needed(self):
        d = time.strftime("%Y-%m-%d")
        if d != self.day:
            with self.lock:
                self.day = d
                self.stats["feed_count_today"] = 0
                self.stats["scold_count_today"] = 0
                self.stats["pet_count_today"] = 0
                self.stats["sleep_sessions_today"] = 0
                self.owner_hours = {}

    # --------------------------------------------------------- persistence
    def save(self):
        with self.lock:
            blob = {
                "drives": self.drives,
                "valence": self.valence,
                "stats": {k: self.stats[k] for k in
                          ("sleep_tuning_count", "startle_count")},
                "owner_hours": self.owner_hours,
                "day": self.day,
                "brain_file": self.brain_file,
                "experiences": list(self.experiences),
                "play_surface": [p.copy() for p in self.surface.pieces],
                "play_memory": self.play_memory.snapshot(),
                "pet": {k: self.pet[k] for k in ("x", "y", "facing")},
            }
        os.makedirs(DATA_DIR, exist_ok=True)
        tmp = PERSIST_PATH + ".tmp"
        with open(tmp, "w") as f:
            json.dump(blob, f)
        os.replace(tmp, PERSIST_PATH)

    def load(self):
        if not os.path.exists(PERSIST_PATH):
            return
        try:
            with open(PERSIST_PATH) as f:
                blob = json.load(f)
            with self.lock:
                for k, v in blob.get("drives", {}).items():
                    if k in self.drives:
                        self.drives[k] = clamp(float(v))
                if "play_surface" in blob:
                    self.surface = PlaySurface(blob["play_surface"])
                self.play_memory = PlayMemory(**blob.get("play_memory", {}))
                self.experiences = blob.get("experiences", [])[-24:]
                self.valence = float(blob.get("valence", self.valence))
                for k, v in blob.get("stats", {}).items():
                    self.stats[k] = v
                self.owner_hours = {int(k): v for k, v in blob.get("owner_hours", {}).items()}
                if blob.get("brain_file"):
                    self.brain_file = blob["brain_file"]
                self.pet["x"] = float(blob.get("pet", {}).get("x", self.pet["x"]))
                self.pet["y"] = float(blob.get("pet", {}).get("y", self.pet["y"]))
                if blob.get("day") != time.strftime("%Y-%m-%d"):
                    self.day = time.strftime("%Y-%m-%d")
        except Exception:
            pass  # corrupt persist must never brick the pet
