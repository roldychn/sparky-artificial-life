"""Matched unattended runs using a copy of a running pet's checkpoint.

Identical copies of each trained body start in rearranged trays. Compare
intact memory, erasure of the chime relation and erasure of both relations.
Each arm starts with the same motor knowledge, needs and random seed.
"""
import argparse
import json
from pathlib import Path

from copy import deepcopy
import shutil
import tempfile

import pet_bench_locked as bench
from sparkpet.play import PlaySurface

LAYOUTS = (
    ((1, 1), (3, 2)), ((3, 1), (1, 2)),
    ((1, 3), (2, 1)), ((3, 3), (2, 1)),
    ((0, 2), (2, 3)), ((4, 2), (2, 3)),
)
SEEDS = (17, 59, 103, 229, 373, 521, 701, 953)


def use_dir(path):
    bench.state_pkg.PERSIST_PATH = str(path / "persist.json")
    bench.agent_pkg.DREAMS_PATH = str(path / "dreams.jsonl")


def train(backup, dest, seed):
    dest.mkdir()
    meta = json.loads((backup / "persist.json").read_text())
    for name in ("persist.json", meta["brain_file"]):
        shutil.copy2(backup / name, dest / name)
    use_dir(dest)
    rig = bench.Rig(seed, persist_dir=True)
    initial = rig.st.play_memory.strokes
    rig.ticks(36000)
    rig.agent.cortex.save()
    rig.st.save()
    m = rig.st.play_memory
    return dict(seed=seed, strokes=m.strokes-initial, discoveries=m.sounds,
                effects=dict(m.effects), actions_observed=len(m.motions))


def probe(learned, dest, seed, layout, erase):
    shutil.copytree(learned, dest)
    use_dir(dest)
    rig = bench.Rig(seed, persist_dir=True)
    rig.st.surface.pieces = [list(p) for p in layout]
    mem = rig.st.play_memory
    if erase == "all":
        mem.effects.clear()
    elif erase == "chime":
        mem.effects.pop("chime", None)
    start = mem.strokes
    initial = dict(mem.visits)
    for i in range(6000):
        rig.ticks(1)
        if mem.strokes - start >= 6:
            break
    outcomes = {name: mem.visits.get(name, 0) - initial.get(name, 0)
                for name in ("chime", "shadow")}
    return dict(outcomes=outcomes, success=any(outcomes.values()),
                strokes=mem.strokes-start, elapsed=(i+1)/10)



def changed_physics(learned, dest, seed):
    class MutedRing(PlaySurface):
        def stroke(self, motor):
            event = super().stroke(motor)
            return None if event == "chime" else event

    shutil.copytree(learned, dest)
    use_dir(dest)
    rig = bench.Rig(seed, persist_dir=True)
    mem = rig.st.play_memory
    had_sound = "chime" in mem.effects
    rig.st.surface = MutedRing(deepcopy(rig.st.surface.pieces))
    for i in range(36000):
        rig.ticks(1)
        if "chime" not in mem.effects:
            break
    dropped = "chime" not in mem.effects
    other_retained = "shadow" in mem.effects
    rig.st.surface = PlaySurface(deepcopy(rig.st.surface.pieces))
    for j in range(36000):
        rig.ticks(1)
        if "chime" in mem.effects:
            break
    return dict(seed=seed, learned_before=had_sound, dropped=dropped, retained_shadow=other_retained,
                returned="chime" in mem.effects, mute_seconds=(i+1)/10, restore_seconds=(j+1)/10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backup", type=Path)
    args = parser.parse_args()
    rows, trained, changed = [], [], []
    with tempfile.TemporaryDirectory(dir=bench.BENCH_DATA) as tmp:
        for i, seed in enumerate(SEEDS):
            learned = Path(tmp) / f"trained-{seed}"
            trained.append(train(args.backup, learned, seed))
            changed.append(changed_physics(learned, Path(tmp)/f"muted-{seed}", seed+744))
            for j, layout in enumerate(LAYOUTS):
                for erase in ("none", "chime", "all"):
                    with tempfile.TemporaryDirectory(dir=tmp) as arm:
                        result = probe(learned, Path(arm)/"body", 10101+i*97+j, layout, erase)
                    rows.append(dict(seed=seed, arrangement=j, erased=erase, **result))
    print(json.dumps(dict(training=trained, transfer=rows, muted=changed), indent=2))


if __name__ == "__main__":
    main()
