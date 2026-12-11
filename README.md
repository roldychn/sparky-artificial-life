# Sparky · An experiment in artificial life

I started Sparky because I want to find out whether I can raise something genuinely alive in software. When I think about the intelligence of a cat or a dog, the part that interests me most is how it becomes *this particular animal*. Suppose I visit Sparky every evening. One day I open its window and find it waiting by the door. I could write a timer for that in five minutes. What would make me care is finding it there because of the evenings we’d spent together. Someone else could start with the same code, raise theirs differently, and come home to a creature with quite different habits.

That’s the question I kept running into with chat AI. I can ask it what it wants to do, but even then, the first move is mine. What might it come to care about if I gave it a body and a place to live, then left it alone for the afternoon? That’s why I chose an always-on DGX Spark. I want to be able to close the window, come back tomorrow, and discover that something Sparky experienced in my absence has changed what it chooses to do. I’d love for other people to raise their own and compare what each one learns.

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
---

## Part of the Blackwell Local Agent Stack

This repository is part of a modular stack exploring how to amplify local and frontier agents on NVIDIA Blackwell ([overview](https://github.com/roldychn)):

- **Memory & Anti-Compaction (CPU / DGX Spark)**: [elephas](https://github.com/roldychn/elephas) — calibrated NVFP4 multimodal RAG, revision chains, `context_pack`, and compaction-drift repair over MCP
- **Local Model Serving & Eval**: [qwen-fp4-deployment-bench](https://github.com/roldychn/qwen-fp4-deployment-bench) — paired capability, long-context, vision & throughput measurements on DGX Spark and RTX PRO 6000
- **Observability**: [terminal-monitor](https://github.com/roldychn/terminal-monitor) — read-only terminal telemetry for local/remote GPUs, vLLM, and agent usage
- **Local Agents in Action**: [nightjar](https://github.com/roldychn/nightjar) (bounded local-model home-network watchman) · [sparky-artificial-life](https://github.com/roldychn/sparky-artificial-life) (continuous embodied experiment on DGX Spark)
