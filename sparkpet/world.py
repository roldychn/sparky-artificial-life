"""Digital ecosphere (terrarium) — the default sensory world.

A continuous 2-D home (coords 0..1) with: food bowl, bed/nest, a Noisy TV
trap, the owner's door, plus wandering bugs and owner-thrown toys. When real
sensors (/dev/video*, mic) exist, senses.py can inject real events on top;
the world keeps running either way, so behaviour is never sensor-blocked.
"""
import random
import time

from .learning import MindBank

TICK = 0.1  # 10 Hz


class Toy:
    def __init__(self, tid, x, y, label):
        self.id = tid
        self.x, self.y = x, y
        self.label = label
        self.born = time.time()
        self.played = 0


class Bug:
    def __init__(self, bid, x, y):
        self.id = bid
        self.x, self.y = x, y
        self.vx = random.uniform(-0.01, 0.01)
        self.vy = random.uniform(-0.01, 0.01)
        self.alive = True

    def step(self, dt):
        if random.random() < 0.05:
            self.vx += random.uniform(-0.008, 0.008)
            self.vy += random.uniform(-0.008, 0.008)
        self.vx = max(-0.02, min(0.02, self.vx))
        self.vy = max(-0.02, min(0.02, self.vy))
        self.x += self.vx * dt
        self.y += self.vy * dt
        if not (0.03 < self.x < 0.97):
            self.vx *= -1
            self.x = max(0.03, min(0.97, self.x))
        if not (0.08 < self.y < 0.97):
            self.vy *= -1
            self.y = max(0.08, min(0.97, self.y))


FURNITURE = {
    "bowl": {"x": 0.14, "y": 0.84, "label": "饭盆", "emoji": "🍚"},
    "bed":  {"x": 0.86, "y": 0.86, "label": "窝",   "emoji": "🛏️"},
    "tv":   {"x": 0.86, "y": 0.14, "label": "怪电视", "emoji": "📺"},
    "door": {"x": 0.50, "y": 0.04, "label": "门口", "emoji": "🚪"},
}

TOY_LABELS = ["🧸", "🎾", "🧶", "🪀", "🥎", "🎯"]


class World:
    def __init__(self, minds: MindBank):
        self.minds = minds
        self.toys = {}
        self.bugs = {}
        self._toy_n = 0
        self._bug_n = 0
        self.spawn_bug()
        self.spawn_bug()

    # ------------------------------------------------------------ factories
    def spawn_bug(self):
        self._bug_n += 1
        b = Bug(f"bug{self._bug_n}", random.uniform(0.2, 0.8), random.uniform(0.3, 0.9))
        self.bugs[b.id] = b
        self.minds.get(b.id, "bug")
        return b

    def spawn_toy(self, x=None, y=None):
        self._toy_n += 1
        t = Toy(f"toy{self._toy_n}",
                x if x is not None else random.uniform(0.25, 0.75),
                y if y is not None else random.uniform(0.3, 0.8),
                random.choice(TOY_LABELS))
        self.toys[t.id] = t
        self.minds.get(t.id, "toy")
        for oid in [k for k in self.toys if self.toys[k].played > 6]:
            pass  # keep old favourites; unplayed junk pruned elsewhere
        return t

    # ----------------------------------------------------------------- loop
    def step(self, dt):
        for b in self.bugs.values():
            b.step(dt)
            m = self.minds.get(b.id, "bug")
            if random.random() < 0.3:
                m.observe(m.step_signal())
        # occasionally a bug scurries away and a new one appears elsewhere
        if random.random() < 0.0008 and len(self.bugs) < 4:
            dead = [k for k, b in self.bugs.items() if not b.alive]
            if dead:
                self.bugs.pop(dead[0])
                self.minds.drop(dead[0])
            self.spawn_bug()
    def sense_nearby(self, x, y):
        # Objects in reach keep emitting signals between deliberate touches.
        tv = FURNITURE["tv"]
        sources = [("tv", "tv", tv["x"], tv["y"])]
        sources.extend((t.id, "toy", t.x, t.y) for t in self.toys.values())
        for ident, kind, sx, sy in sources:
            if (x - sx) ** 2 + (y - sy) ** 2 < 0.10 ** 2:
                mind = self.minds.get(ident, kind)
                mind.observe(mind.step_signal())

    # ------------------------------------------------------------ snapshots
    def objects(self):
        objs = []
        for fid, f in FURNITURE.items():
            objs.append({"id": fid, "kind": fid, "x": f["x"], "y": f["y"],
                         "emoji": f["emoji"], "label": f["label"]})
        for t in self.toys.values():
            objs.append({"id": t.id, "kind": "toy", "x": t.x, "y": t.y,
                         "emoji": t.label, "label": "玩具"})
        for b in self.bugs.values():
            objs.append({"id": b.id, "kind": "bug", "x": round(b.x, 3), "y": round(b.y, 3),
                         "emoji": "🐛", "label": "虫子"})
        return objs

    def interactive_targets(self):
        """Things the pet may approach: toys+bugs with appeal, plus bowl/bed/tv/door."""
        cands = []
        for t in self.toys.values():
            cands.append((self.minds.get(t.id, "toy").appeal + t.played * 0.0, t.id, "toy", t.x, t.y))
        for b in self.bugs.values():
            cands.append((self.minds.get(b.id, "bug").appeal, b.id, "bug", b.x, b.y))
        cands.append((self.minds.get("tv", "tv").appeal, "tv", "tv",
                      FURNITURE["tv"]["x"], FURNITURE["tv"]["y"]))
        return cands
