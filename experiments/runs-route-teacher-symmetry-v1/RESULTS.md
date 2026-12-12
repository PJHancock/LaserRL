# Symmetry augmentation and canonicalization results

This evaluation applies the same eight square rotations/reflections to 32 held-out base layouts and their legal mirror starts. It retains the route-teacher puzzle family: the original source and goal are fixed, and the top-attached barrier varies only within its existing position ranges. The transforms move the source and goal into different board regions and the barrier to each wall. Results average three PPO seeds.

## Results

| Input handling | Seed 0 | Seed 1 | Seed 2 | Mean ± SD | Mean invalid actions |
|---|---:|---:|---:|---:|---:|
| Raw coordinates | 7.8% | 9.0% | 9.4% | 8.7% ± 0.7 pp | 86.3 |
| Canonicalize puzzle, start, and action | 62.5% | 71.9% | 75.0% | 69.8% ± 5.3 pp | 30.2 |

| Transform | Raw solve rate | Canonicalized solve rate |
|---|---:|---:|
| identity | 69.8% | 69.8% |
| rotate 90° | 0.0% | 69.8% |
| rotate 180° | 0.0% | 69.8% |
| rotate 270° | 0.0% | 69.8% |
| reflect x | 0.0% | 69.8% |
| reflect x + rotate 90° | 0.0% | 69.8% |
| reflect x + rotate 180° | 0.0% | 69.8% |
| reflect x + rotate 270° | 0.0% | 69.8% |

The raw DAgger policy solved 8.7% overall: it performed well on the identity orientation (69.8% mean) and solved none of the other seven orientations. Canonicalizing each transformed puzzle and start back to the original coordinate frame raised solve rate to 69.8% across all eight variants, with the same result for every transform. This is a geometry-preserving test-time wrapper; it required no additional policy training. The action must be transformed back to world coordinates before applying it.

A separate symmetry-augmented DAgger training attempt used three correction rounds and over 500k additional PPO steps per seed. Its validation-selected checkpoint remained the original DAgger policy; the augmented training did not outperform that checkpoint. This suggests canonical coordinates are a more effective next step than feeding all orientations directly to the current policy.

## Limits and next step

The 256 transformed test scenes are eight symmetry copies of 32 base layout/start pairs, not 256 independent layouts. Canonicalization was tested only on this fixed source/goal family and its transformed variants; it does not yet cover arbitrary source/goal positions or barrier dimensions. The next experiment should implement the wrapper in the live policy environment, then progressively randomize canonical source/goal positions and barrier geometry while keeping the symmetry mapping in place.

See `symmetry-transfer.png`, `raw-vs-canonicalized-summary.csv`, `canonicalization-map.json`, and `canonicalized-test-episodes.csv`.
