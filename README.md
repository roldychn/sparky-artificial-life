# Sparky · An experiment in artificial life

When I open a chat, I bring the question. I decide what deserves attention and when the exchange is over. I started Sparky because I kept wondering what would happen if I never opened the window. **I want to build a digital organism that has a day of its own.**

Imagine coming home to a cat reaching under the sofa for a bottle cap. You can get down on the floor and join in. You could just as easily have missed the whole thing. That is the relationship I want with Sparky. I want to visit because I’m curious what it’s up to. And I want something it happened upon yesterday, while I was away, to help explain a choice that surprises me today.

Sparky lives in a small simulated room on one NVIDIA DGX Spark. Its body ticks ten times a second, and what it learns survives a restart. I put a bead and a ring in that room to give one small part of this idea a fair test. Would it ever try to make a sound again after hearing it by accident?

[中文介绍](README.zh-CN.md) · [Run an experiment](#run-it) · [Contribute an idea or a result](https://github.com/roldychn/sparky-artificial-life/issues)

## The ring experiment

During a 259-second observation on the Spark, the creature first rang the ring with no recorded goal. It later selected that sound as a goal and produced it twice, about 141 and 233 seconds after observation began. All 256 passive samples recorded the owner as absent. Those two later strokes look purposeful, but how much work did memory actually do? [Live trace](experiments/live-observation.json)

I copied one individual's checkpoint and let eight seeded runs play on their own for one simulated hour each. Each trained state was then tested in six rearrangements. Each trial allowed up to ten simulated minutes and counted the first six strokes at most. The three conditions began with identical motor knowledge. The table counts trials in which the physical world produced each effect.

| Memory at start | Rang the ring | Cast a shadow | Either effect |
|---|---:|---:|---:|
| Both relations retained | 33/48 | 34/48 | 42/48 |
| Sound relation erased | 24/48 | 37/48 | 42/48 |
| Both relations erased | 7/48 | 4/48 | 8/48 |

All eight runs also gave up the sound association when the ring went silent and learned it again after sound returned. The tray, two effects, available movements, and three-miss forgetting rule were designed by hand. What each individual learns is which movement changes which object and which relative positions produce an effect. The 48 arrangements are repeated trials from eight runs of the same starting individual. Independent replications with other individuals would be valuable. [Trial data](experiments/final-transfer.json) · [Environment and memory](sparkpet/play.py)

The five-seed PetBench score moved from 84.13 to 88.02. Its conditioning and owner-response component fell from 25.00 to 24.17. On five additional seeds the total moved from 76.45 to 78.35. The score describes performance on five authored tasks. An experiment that exposes a shortcut here is a welcome contribution. [Before](experiments/before.json) · [After](experiments/final.json) · [Additional seeds, before](experiments/before-holdout.json) · [Additional seeds, after](experiments/final-holdout.json)

## Run it

On Linux, from a fresh clone, Python 3.10+ and NumPy are sufficient for the body, dashboard, and behavior benchmarks.

```sh
git clone https://github.com/roldychn/sparky-artificial-life.git
cd sparky-artificial-life
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy
SPARKPET_DMN=0 python -m sparkpet.main
```

Open http://127.0.0.1:8080 for the interactive dashboard. Opening it counts as a visit. To watch unobtrusively, run `curl -s http://127.0.0.1:8080/api/observe`. Ctrl-C saves the individual in `data/`. On a remote Spark, an SSH tunnel to port 8080 lets you use the same address on your workstation.

The optional background language model can propose a short-lived action while the body keeps running. To try it on a GB10, use a compatible CUDA PyTorch and Transformers installation with Qwen/Qwen2.5-3B-Instruct already in the local Hugging Face cache, then set `SPARKPET_DMN=1`. The CPU behavior experiments work with the language model disabled.

```sh
sha256sum -c bench/LOCKED.sha
python bench/pet_bench_locked.py --seeds 5
python bench/holdout.py
python bench/sleep_transfer.py
```

To repeat the tray experiment with your own individual, run it from a fresh clone, let it save, stop it with Ctrl-C, and copy `data/` to a separate checkpoint directory. Pass that directory to `python bench/free_play_transfer.py /path/to/checkpoint-copy`. Starting with a different history can change the result.

## Help decide what counts as progress

* **Build an object whose use I haven't specified.** What could a creature discover if the world supplied contact, light or sound, and we removed the named effects from its policy? A tiny world with a surprising failure would be a good first PR.
* **Design a test we might fail.** Can a replay policy or a shuffled-memory control match the transfer result? An issue with the simplest counterexample, seed and observed actions is enough.
* **Raise a second individual.** Let it run on your own Spark. Send the revision, duration, model setting, and one time-stamped action that a different experience might have changed. Negative results count.

Researchers, hobbyists and people who study animal behavior are welcome. What would you need to see over a week alone before you would take this creature's autonomy seriously? [Open an issue](https://github.com/roldychn/sparky-artificial-life/issues) or send a small pull request with a way to reproduce your observation.
