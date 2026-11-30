# Three policies on the rearranged tray

The [control proposed by Daareek](https://github.com/roldychn/sparky-artificial-life/issues/1#issuecomment-7277241285) exposed a shortcut in the original tray score. On the six published layouts, across eight independently initialized individuals, fixed replay produced an effect in 7/48 individual–layout pairs. Sparky's usual policy did so in 39/48. A hand-coded policy that always moved the bead toward the ring rang it in all 48 pairs. Its only inputs for choosing a stroke were the current coordinates and a random tie-break when the pieces coincided.

## Design

The body and tray came from public revision `c2644b74d0864a52d8d813d7aaf32f37791ee9c9`. Eight newborns with distinct initial brain weights started from the default room and empty motion and effect memories. Training seeds were 17, 59, 103, 229, 373, 521, 701 and 953. Each ran unattended for 36,000 ticks (one simulated hour) in PetBench daylight. All eight discovered both effects, with 54–166 strokes per individual. We used a simulated clock for elapsed time, including sensor and thought cooldowns.

For each individual we reloaded its trained checkpoint for every probe. The body chose when to visit the tray. Each probe allowed six strokes or 6,000 ticks, whichever came first. The same probe seed was used for every policy and condition within an individual. We counted the effects emitted by the physical tray.

- **Fixed replay** took the last six strokes at most from the first training visit that produced any effect. We retained their order and restarted the same sequence on each visit, cycling it if necessary. Its familiar arrangement was the exact starting position of that recorded clip. Every familiar clip reproduced its recorded effect when played back directly.
- **Reactive** moved the bead one step toward the ring on the axis with the largest gap. A tie favored the horizontal axis. If the pieces coincided it chose a random bead direction. This deliberately strong heuristic has the motor directions built in and never consults an effect name, outcome or remembered goal when choosing a stroke.
- **Retained** used Sparky's ordinary goal selection, learned motor model, effect memory and exploration. For the two controls, effect goals and stored effect relations were disabled. All arms shared the body's normal event counters, which influence when the creature revisits the tray.

The six published arrangements were all different from the corresponding familiar clip start. We crossed each arrangement with the body's initial left/right facing and the presence/absence of an extra toy at (0.6, 0.6). The tray's motor directions are world-relative; changing the body's facing does not rotate those controls. This tests one room distraction and one initial pose, with the same tray physics throughout.

## Results

Each cell below counts distinct individual–layout pairs. All four pose/toy variants agreed on whether each effect occurred for every pair and policy, although elapsed ticks sometimes differed. There were 672 probe runs in total across eight individuals. Neither the repeated conditions nor the six layouts represent additional independent individuals.

| Policy | Familiar, either effect (8) | Rearranged, either (48) | Rearranged, chime (48) | Rearranged, shadow (48) |
|---|---:|---:|---:|---:|
| Fixed replay | 8 | 7 | 2 | 5 |
| Reactive | 8 | 48 | 48 | 12 |
| Retained | 8 | 39 | 29 | 29 |

Chime and shadow counts overlap when both occurred within the same probe.

| Published layout, bead / ring | Fixed replay, either (8) | Reactive, either (8) | Retained, either (8) |
|---|---:|---:|---:|
| (1,1) / (3,2) | 2 | 8 | 8 |
| (3,1) / (1,2) | 0 | 8 | 6 |
| (1,3) / (2,1) | 3 | 8 | 5 |
| (3,3) / (2,1) | 0 | 8 | 5 |
| (0,2) / (2,3) | 2 | 8 | 8 |
| (4,2) / (2,3) | 0 | 8 | 7 |

Replay's drop supports the specific prediction for this fixed sequence selection rule. The reactive result establishes that the published success criterion can be solved without retaining the learned effect relations. Sparky produced shadows more often, but that comparison gives Sparky a policy that sometimes seeks a shadow while the reactive rule always seeks contact. Measuring goal-specific behavior would require a separate test in which the same starting geometry calls for different effects across trials. These results concern eight newly raised simulated individuals and this apparatus.

## Reproduce

From the repository root with Python 3.12.3 and NumPy 2.5.5:

```sh
OPENBLAS_NUM_THREADS=1 python bench/tray_policy_controls.py --workers 4 /tmp/tray-policy-controls.json
cmp experiments/tray-policy-controls.json /tmp/tray-policy-controls.json
```

The [trial data](tray-policy-controls.json) include the initial brain-weight digest, training effects, motor model, source replay clip, probe seeds, arrangements, elapsed ticks and every emitted motor/effect. The [runner](../bench/tray_policy_controls.py) uses the existing PetBench body, agent and tray directly.
