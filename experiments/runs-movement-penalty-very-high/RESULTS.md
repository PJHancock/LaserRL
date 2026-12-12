# Very-high movement-penalty result

This follow-up trained only the requested condition: translation cost 5.0 and
rotation cost 1.0. It used the same randomized-position/randomized-angle training
condition, 262,144 PPO environment steps, five seeds, checkpoint selection rule,
and held-out banks as the previous movement-penalty sweep. Checkpoints were
selected on validation; test banks did not select checkpoints.

| Held-out bank | Solved | Solve rate across 5 seeds | Mean total translation when solved | Mean total rotation when solved |
| --- | ---: | ---: | ---: | ---: |
| Condition test bank | 580/640 | 90.6% ± 1.9 pp | 0.439 board units | 1.342 rad |
| Shared random-start test bank | 572/640 | 89.4% ± 4.8 pp | 0.437 board units | 1.431 rad |

The shared test bank is the paired comparison with the existing penalty levels.
At the previous highest setting (translation 2.0, rotation 0.4), it produced
588/640 solves (91.9% ± 2.6 pp), with mean solved-episode translation 0.510
board units and rotation 1.628 radians. The very-high setting therefore reduced
movement and rotation among successful episodes, while lowering solve rate by
2.5 percentage points on the shared bank. This is a small exploratory comparison
across five seeds, not evidence that the difference is statistically decisive.

Per-seed and per-episode results are in `summary.csv` and the condition's
`seed-*` directories; exact settings and bank hashes are in `manifest.json`.
