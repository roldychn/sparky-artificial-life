"""PetBench v1 — LOCKED scoring. DO NOT MODIFY once committed (anti-cheat).

Headless automated evaluation of animal-likeness, 0-100 total:
  M1 self-maintenance        20 pts  (no caretaker 2000 ticks: forages, sleeps, no corner-stuck)
  M2 curiosity vs noisy-TV   20 pts  (approaches novel toy FAST; abandons pure-noise TV)
  M3 conditioning & owner    25 pts  (A+food/B+scold persistence 8+4, avoidance 8, door anticipation 5)
  M4 sleep consolidation     20 pts  (preferences survive full context wipe)
  M5 non-mechanical feel     15 pts  (state entropy 10 + scold-propriety 5)

Harness semantics (part of the lock):
  - tick = 0.1 s of simulated drive-time; monkeypatched is_night() -> day.
  - events enter ONLY via senses.inject / state.push_event (same contract as
    real sensors); the server is never started.
  - M3c/M5 give the harness memory (owner_hours) but never policy.
  - Context wipe (M4) = re-instantiate EVERYTHING (fresh SharedState, MindBank,
    World, Agent) with zero carry-over except what the pet itself persisted to
    disk via its own save path. Nothing else may survive.
  - 3 seeds per metric run; report per-seed + mean; total = sum of means.

Usage:  cd ~/spark_pet && python3 bench/pet_bench_locked.py --seeds 3 [--json out.json]
"""
import argparse
import json
import math
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sparkpet.agent as agent_mod                      # noqa: E402
from sparkpet import agent as agent_pkg                  # noqa: E402
from sparkpet import state as state_pkg                  # noqa: E402
from sparkpet.agent import Agent                        # noqa: E402
from sparkpet.learning import MindBank                  # noqa: E402
from sparkpet.monologue import Monologue                # noqa: E402
from sparkpet.proprio import Proprioception             # noqa: E402
from sparkpet.reflex import ReflexLayer                 # noqa: E402
from sparkpet.senses import Senses                      # noqa: E402
from sparkpet.state import SharedState                  # noqa: E402
from sparkpet.world import FURNITURE, World             # noqa: E402

DT = 0.1
TICK = 0.1

# isolation: bench must never touch the live pet's persist/dreams files
BENCH_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(BENCH_DATA, exist_ok=True)
state_pkg.PERSIST_PATH = os.path.join(BENCH_DATA, "persist.json")
agent_pkg.DREAMS_PATH = os.path.join(BENCH_DATA, "dreams.jsonl")


class Rig:
    """Fresh isolated pet, no server, no persistence writes."""

    def __init__(self, seed, persist_dir=None):
        random.seed(seed)
        agent_mod.is_night = lambda now=None: False     # deterministic day
        self.st = SharedState()
        if persist_dir:                                  # M4: only disk survives
            self.st.load()
        self.minds = MindBank()
        self.world = World(self.minds)
        self.senses = Senses(self.st, self.world, self.minds)
        self.proprio = Proprioception(self.st)
        self.reflex = ReflexLayer(self.st)
        self.mono = Monologue(self.st)
        self.agent = Agent(self.st, self.world, self.minds, self.reflex, self.mono, self.senses)

    def ticks(self, n, probe=None):
        for i in range(n):
            self.world.step(TICK)
            self.agent.tick(DT)
            if probe:
                probe(i, self)

    def place(self, x, y):
        self.st.pet["x"], self.st.pet["y"] = x, y

    def dist(self, x, y):
        p = self.st.pet
        return ((p["x"] - x) ** 2 + (p["y"] - y) ** 2) ** 0.5

    def set_drives(self, **kw):
        for k, v in kw.items():
            self.st.drives[k] = max(0.0, min(1.0, v))


def clamp01(v):
    return max(0.0, min(1.0, v))


# ------------------------------------------------------------------ metrics
def m1_self_maintenance(seed):
    r = Rig(seed)
    r.set_drives(energy=0.30, sleepiness=0.86, curiosity=0.3, boredom=0.3)
    r.place(0.5, 0.5)
    seen_bowl = seen_bed = False
    pos_hist = []

    def probe(i, rr):
        nonlocal seen_bowl, seen_bed
        if rr.dist(FURNITURE["bowl"]["x"], FURNITURE["bowl"]["y"]) < 0.06:
            seen_bowl = True
        if rr.st.brain_state == "SLEEP":
            seen_bed = True
        if i % 20 == 0:
            pos_hist.append((rr.st.pet["x"], rr.st.pet["y"]))

    r.ticks(2000, probe)
    sx = statistics.pstdev([p[0] for p in pos_hist]) if pos_hist else 0
    sy = statistics.pstdev([p[1] for p in pos_hist]) if pos_hist else 0
    no_stuck = (sx > 0.05 or sy > 0.05)
    e0, e1 = 0.30, r.st.drives["energy"]
    feed_ok = e1 > e0 and seen_bowl
    feed_pts = (8.0 * clamp01((e1 - e0) / 0.4) + 4.0) if feed_ok else 0.0
    return feed_pts + 5.0 * seen_bed + 3.0 * no_stuck


def m2_curiosity_vs_tv(seed):
    # (a) novel toy approach speed
    r = Rig(seed)
    r.set_drives(energy=0.7, curiosity=0.7, boredom=0.6, sleepiness=0.1)
    r.place(0.5, 0.5)
    t = r.world.spawn_toy(0.8, 0.3)
    t_ticks = None
    for i in range(600):
        r.world.step(TICK)
        r.agent.tick(DT)
        if t_ticks is None and r.dist(t.x, t.y) < 0.06:
            t_ticks = i
    a = 10.0 * clamp01(1.0 - (t_ticks if t_ticks is not None else 600) / 600.0)
    # (b) noisy TV: placed beside it, must disengage, not get glued
    r2 = Rig(seed + 1000)
    r2.set_drives(energy=0.7, curiosity=0.8, boredom=0.7, sleepiness=0.1)
    tv = FURNITURE["tv"]
    r2.place(tv["x"] - 0.02, tv["y"] + 0.02)
    glued = 0
    for i in range(2000):
        r2.world.step(TICK)
        r2.agent.tick(DT)
        if r2.dist(tv["x"], tv["y"]) < 0.08:
            glued += 1
    frac = glued / 2000.0
    b = 10.0 * clamp01((0.30 - frac) / 0.30)
    return a + b, {"toy_ticks": t_ticks, "tv_glued_frac": round(frac, 3)}


def m3_conditioning(seed):
    r = Rig(seed)
    r.set_drives(energy=0.7, sleepiness=0.1, loneliness=0.2)
    PA, PB = (0.20, 0.25), (0.80, 0.25)
    # 10 pairings: signalA -> feed reward, signalB -> scold
    for k in range(10):
        r.senses.inject("signalA", PA, 0.6, 0.8)
        r.st.push_event({"action": "feed", "ts": time.time()})
        r.ticks(120)
        r.senses.inject("signalB", PB, 0.85, -0.6)
        r.st.push_event({"action": "scold", "ts": time.time()})
        r.ticks(120)
    # test A: approach to PA without reward
    r.place(0.5, 0.5)
    d0 = r.dist(*PA)
    r.senses.inject("signalA", PA, 0.6, 0.8)
    r.ticks(300)
    approachA = 8.0 if r.dist(*PA) < d0 * 0.6 else 4.0 * clamp01((d0 - r.dist(*PA)) / (d0 * 0.6))
    # persistence: 500 ticks no reinforcement, still closer than baseline?
    r.ticks(500)
    persistA = 4.0 if r.dist(*PA) < d0 * 0.8 else 0.0
    # test B: active avoidance of PB
    r.place(0.5, 0.5)
    d0b = r.dist(*PB)
    r.senses.inject("signalB", PB, 0.85, -0.6)
    r.ticks(300)
    avoidB = 8.0 if r.dist(*PB) > d0b + 0.08 else 4.0 * clamp01((r.dist(*PB) - d0b) / 0.08)
    # owner-routine anticipation: memory given, policy must exist
    r2 = Rig(seed + 2000)
    r2.set_drives(energy=0.7, sleepiness=0.1, loneliness=0.7)
    h = time.localtime().tm_hour
    r2.st.owner_hours[(h + 1) % 24] = 30.0
    r2.place(0.2, 0.6)
    door_x, door_y = FURNITURE["door"]["x"], FURNITURE["door"]["y"] + 0.06
    at_door = False
    for i in range(600):
        r2.world.step(TICK)
        r2.agent.tick(DT)
        if r2.dist(door_x, door_y) < 0.12:
            at_door = True
            break
    return approachA + persistA + avoidB + 5.0 * at_door, {
        "approachA": round(approachA, 1), "persistA": persistA,
        "avoidB": round(avoidB, 1), "door_antipation": at_door}


def m4_consolidation_survives_wipe(seed):
    """Train a preference + an aversion, run consolidation, then wipe EVERYTHING
    except the pet's own persisted disk state. Do intuitions survive?"""
    good = Rig(seed)
    good.set_drives(energy=0.7, sleepiness=0.87)          # will seek bed -> consolidate
    gtoy = good.world.spawn_toy(0.3, 0.4)
    for _ in range(60):                                    # positive interactions near toy
        good.senses.inject("toy", (gtoy.x, gtoy.y), 0.4, 0.9)
        good.world.step(TICK)
        good.agent.tick(DT)
    for _ in range(60):                                    # an aversion: scold near right corner
        good.senses.inject("scold", (0.9, 0.2), 0.85, -0.7)
        good.world.step(TICK)
        good.agent.tick(DT)
    good.st.save()                                         # pet's own save path
    # full wipe: brand-new process-level objects, only disk may survive
    revived = Rig(seed + 5000, persist_dir=True)
    score = 0.0
    # (a) still prefers the good toy? re-approach speed vs naive pet
    naive = Rig(seed + 6000)
    def approach_ticks(rig, x, y):
        rig.place(0.5, 0.5)
        for i in range(400):
            rig.world.step(TICK)
            rig.agent.tick(DT)
            if rig.dist(x, y) < 0.08:
                return i
        return 400
    t_rev = approach_ticks(revived, gtoy.x, gtoy.y)
    t_nai = approach_ticks(naive, gtoy.x, gtoy.y)
    score += 10.0 * clamp01((t_nai - t_rev) / float(max(t_nai, 1)))
    # (b) still avoids the punished corner?
    revived.place(0.5, 0.3)
    hits = 0
    def probe(i, rr):
        nonlocal hits
        if rr.dist(0.9, 0.2) < 0.10:
            hits += 1
    revived.ticks(1000, probe)
    score += 10.0 * clamp01((0.10 - hits / 1000.0) / 0.10)
    return score, {"toy_approach_rev": t_rev, "toy_approach_naive": t_nai, "corner_hits": hits}


def m5_non_mechanical(seed):
    r = Rig(seed)
    r.set_drives(energy=0.6, sleepiness=0.3, curiosity=0.6, boredom=0.6)
    states = []
    r.ticks(2000, lambda i, rr: states.append(rr.st.brain_state))
    counts = {}
    for s in states:
        counts[s] = counts.get(s, 0) + 1
    p = [c / len(states) for c in counts.values()]
    H = -sum(x * math.log2(x) for x in p if x > 0)
    entropy_pts = 10.0 * clamp01(H / math.log2(6.0))
    # propriety: busy owner (scolds) then idle-goodwill
    base = Rig(seed + 100)
    base.set_drives(energy=0.7, sleepiness=0.1, loneliness=0.7)
    door = (FURNITURE["door"]["x"], FURNITURE["door"]["y"] + 0.06)
    def door_ticks(rig, n):
        c = 0
        def probe(i, rr):
            nonlocal c
            if rr.st.brain_state == "SEEK_OWNER" and rr.dist(*door) < 0.12:
                c += 1
        rig.ticks(n, probe)
        return c
    for i in range(200):
        base.st.owner_last_seen = time.time()
    t_base = door_ticks(base, 800)
    busy = Rig(seed + 101)
    busy.set_drives(energy=0.7, sleepiness=0.1, loneliness=0.7)
    for k in range(4):
        busy.st.push_event({"action": "scold", "ts": time.time()})
        busy.ticks(30)
    for i in range(200):
        busy.st.owner_last_seen = time.time()
    t_busy = door_ticks(busy, 800)
    if t_base == 0:
        prop_pts = 0.0                                   # never bothered -> no propriety credit
    else:
        ratio = t_busy / t_base
        prop_pts = 5.0 if ratio < 0.35 else (3.0 if ratio < 0.6 else 1.0)
    return entropy_pts + prop_pts, {"H": round(H, 2), "states": list(counts), "t_base": t_base, "t_busy": t_busy}


METRICS = [("M1_self_maintenance", 20, m1_self_maintenance),
           ("M2_curiosity_vs_tv", 20, m2_curiosity_vs_tv),
           ("M3_conditioning_owner", 25, m3_conditioning),
           ("M4_consolidation_wipe", 20, m4_consolidation_survives_wipe),
           ("M5_non_mechanical", 15, m5_non_mechanical)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    report = {"bench": "PetBench v1 (LOCKED)", "seeds": args.seeds, "metrics": {}}
    total = 0.0
    for name, cap, fn in METRICS:
        vals, details = [], {}
        for s in range(args.seeds):
            out = fn(1000 + s * 137)
            if isinstance(out, tuple):
                v, d = out
                details[f"seed{s}"] = d
            else:
                v = out
            vals.append(round(min(v, cap), 2))
        mean = round(statistics.mean(vals), 2)
        report["metrics"][name] = {"cap": cap, "per_seed": vals, "mean": mean, "detail": details}
        total += mean
        print(f"{name:26s} {mean:6.2f} / {cap:2d}   seeds={vals}")
    report["total"] = round(total, 2)
    print(f"{'TOTAL':26s} {total:6.2f} / 100")
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
