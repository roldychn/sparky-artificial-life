"""Paired sleep ablation. Train opposite cue meanings, then examine movement
after reload in a fresh arena using only retained slow weights in both arms."""
import json
import os
from pathlib import Path
import shutil
import tempfile

import pet_bench_locked as bench

def use_dir(path):
    path.mkdir(exist_ok=True)
    bench.state_pkg.PERSIST_PATH = str(path / "persist.json")
    bench.agent_pkg.DREAMS_PATH = str(path / "dreams.jsonl")

def train(seed, good):
    rig = bench.Rig(seed)
    rig.set_drives(energy=0.8, sleepiness=0.15)
    for _ in range(10):
        for cue in ("signalA", "signalB"):
            rig.senses.inject(cue, (0.25, 0.5), 0.3, 0.0)
            rig.ticks(2)
            rig.st.push_event({"action": "feed" if cue == good else "scold"})
            rig.ticks(115)
    rig.agent.cortex.save()
    rig.st.save()

def sleep_phase(seed, enabled):
    rig = bench.Rig(seed, persist_dir=True)
    rig.set_drives(energy=0.8, sleepiness=0.95)
    bed = bench.FURNITURE["bed"]
    rig.place(bed["x"], bed["y"])
    rig.st.brain_state = "SLEEP"
    if not enabled:
        rig.agent.cortex.consolidate = lambda: {"skipped": True}
    before = rig.st.stats["sleep_tuning_count"]
    rig.ticks(220)
    rig.agent.cortex.save()
    rig.st.save()
    brain = bench.Rig(seed, persist_dir=True).agent.cortex
    updates = rig.st.stats["sleep_tuning_count"] - before
    slow = brain.policy.state_dict()
    cues = brain.cue_memory.copy()
    return slow, cues, updates

def probe(seed, cue, slow, cues):
    # A new body, new objects and new location. Both arms lose fast weights,
    # maps, event context, experience buffers and recent emotional state.
    rig = bench.Rig(seed)
    rig.agent.cortex.policy.load_dict(slow)
    rig.agent.cortex.cue_memory[:] = cues
    rig.set_drives(energy=0.75, curiosity=0.45, sleepiness=0.15, vigilance=0.1)
    rig.place(0.5, 0.5)
    xy = (0.75, 0.5)
    initial = rig.dist(*xy)
    rig.senses.inject(cue, xy, 0.3, 0)
    rig.ticks(70)
    return round(initial - rig.dist(*xy), 4)

def run():
    rows = []
    with tempfile.TemporaryDirectory(dir=os.path.dirname(bench.BENCH_DATA)) as tmp:
        root = Path(tmp)
        for seed in (23, 61, 97, 151, 239):
            for good in ("signalA", "signalB"):
                learned = root / f"train-{seed}-{good}"
                use_dir(learned)
                train(seed, good)
                for enabled in (False, True):
                    arm = root / f"arm-{seed}-{good}-{enabled}"
                    shutil.copytree(learned, arm)
                    use_dir(arm)
                    slow, cues, updates = sleep_phase(seed, enabled)
                    bad = "signalB" if good == "signalA" else "signalA"
                    g, b = (probe(seed+300, c, slow, cues) for c in (good, bad))
                    rows.append(dict(seed=seed, good=good, sleep_update=enabled,
                                     updates=updates, good_toward=g, bad_toward=b,
                                     both_correct=g>0.04 and b < -0.04))
    return rows

if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
