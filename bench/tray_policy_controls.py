"""Run the three tray policies proposed in GitHub issue 1 on fresh individuals."""
import argparse
import hashlib
import json
import platform
import random
import tempfile
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

from free_play_transfer import LAYOUTS, SEEDS, bench, use_dir
from sparkpet.play import MOVES


def reactive(positions, rng, goal):
    """Move the bead toward the ring on the most separated axis. No effect lookup."""
    bead, ring = positions
    dx, dy = ring[0] - bead[0], ring[1] - bead[1]
    if not dx and not dy:
        return rng.randrange(len(MOVES)), None
    if abs(dx) >= abs(dy):
        direction = (1 if dx > 0 else -1, 0)
    else:
        direction = (0, 1 if dy > 0 else -1)
    return MOVES.index(direction), None


def intercept_strokes(rig, record):
    surface = rig.st.surface
    stroke = surface.stroke

    def traced(motor):
        before = deepcopy(surface.pieces)
        effect = stroke(motor)
        record(before, motor, effect)
        return effect

    surface.stroke = traced


class Clock:
    """Make time-dependent sensor and body decisions independent of host speed."""
    def __init__(self, ticks=0):
        self.ticks = ticks

    def now(self):
        return 1733054400 + self.ticks * bench.DT

    def tick(self, rig):
        self.ticks += 1
        rig.ticks(1)


def train(seed, directory):
    use_dir(directory)
    clock = Clock()
    with patch("time.time", clock.now):
        rig = bench.Rig(seed)
        memory = rig.st.play_memory
        assert not memory.motions and not memory.effects and not memory.strokes
        brain_hash = hashlib.sha256(rig.agent.cortex.policy.W1.tobytes()).hexdigest()
        bout, demo = [], []

        def capture(before, motor, effect):
            if rig.agent.play_left == 12:
                bout.clear()
            bout.append(dict(tick=clock.ticks, before=before, motor=motor, effect=effect))
            if not demo and effect:
                # Last <=6 strokes of the first successful bout, fixed before testing.
                demo.extend(bout[-6:])

        intercept_strokes(rig, capture)
        for _ in range(36000):
            clock.tick(rig)
        rig.agent.cortex.save()
        rig.st.save()
        return dict(seed=seed, initial_brain_sha256=brain_hash, demo=demo,
                    training_ticks=clock.ticks, strokes=memory.strokes,
                    effects=memory.effects, visits=memory.visits, motions=memory.motions)


def configure_policy(rig, policy, demo):
    if policy == "retained":
        return
    memory = rig.st.play_memory
    memory.effects.clear()
    memory.pick_goal = lambda rng: None
    # The common body still tracks event counts for satiety and revisit timing.
    observe = memory.observe

    def observe_without_relations(*args):
        observe(*args)
        memory.effects.clear()

    memory.observe = observe_without_relations
    if policy == "reactive":
        memory.choose = reactive
    else:
        motors = [step["motor"] for step in demo]

        def replay(positions, rng, goal):
            index = 12 - rig.agent.play_left  # restart playback at every visit
            return motors[index % len(motors)], None

        memory.choose = replay


def probe(trained, scratch, seed, layout, facing, toy, policy, demo):
    clock = Clock(36000)
    with patch("time.time", clock.now):
        use_dir(trained)
        rig = bench.Rig(seed, persist_dir=True)
        use_dir(scratch)  # any autosaves go here, never into the trained checkpoint
        rig.st.surface.pieces = [list(p) for p in layout]
        rig.st.pet["facing"] = facing
        if toy:
            world_rng = random.getstate()
            rig.world.spawn_toy(0.6, 0.6)
            random.setstate(world_rng)
        configure_policy(rig, policy, demo)
        trace = []

        def capture(before, motor, effect):
            trace.append([clock.ticks - 36000, motor, effect])

        intercept_strokes(rig, capture)
        for tick in range(1, 6001):
            clock.tick(rig)
            if len(trace) == 6:
                break
        return dict(ticks=tick, trace=trace)


def run_individual(item):
    index, seed = item
    with tempfile.TemporaryDirectory() as tmp:
        trained = Path(tmp) / "trained"
        scratch = Path(tmp) / "probe"
        trained.mkdir()
        scratch.mkdir()
        history = train(seed, trained)
        demo = history["demo"]
        if not demo:
            # Keep non-learners visible. They cannot supply a successful replay.
            return dict(history=history, trials=[])
        layouts = [("familiar", demo[0]["before"])]
        layouts.extend((f"layout-{i+1}", layout) for i, layout in enumerate(LAYOUTS))
        probe_seed = 10101 + index * 97
        rows = []
        for name, layout in layouts:
            for facing in (-1, 1):
                for toy in (False, True):
                    for policy in ("replay", "reactive", "retained"):
                        trial = probe(trained, scratch, probe_seed, layout, facing, toy, policy, demo)
                        rows.append(dict(layout=name, pieces=layout, facing=facing, toy=toy,
                                         policy=policy, probe_seed=probe_seed, **trial))
        return dict(history=history, trials=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        individuals = list(pool.map(run_individual, enumerate(SEEDS)))
    result = dict(python=platform.python_version(), numpy=np.__version__,
                  bench_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  trace_columns=["tick", "motor", "physical_effect"], individuals=individuals)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
