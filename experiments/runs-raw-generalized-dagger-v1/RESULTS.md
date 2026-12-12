# Raw coordinates versus canonicalization

## Matched setup

Both conditions start from the same narrow-family DAgger checkpoint per seed. They use the same saved generalized DAgger correction states, the same validation and held-out banks, the same generalized scene generator, rewards, PPO settings, and training-step budgets. For the raw arm, each saved canonical correction state and action is transformed into one balanced random D4 world orientation. The canonical arm receives the canonical labels directly. During PPO, both sample fresh randomized certified layouts, legal unsolved mirror starts, and random board orientations; only the raw arm sees those orientations directly.

The held-out bank has 64 independent base layouts, each evaluated under all eight rotations/reflections (512 scenes per seed). The same bank and starts are used by both arms. Symmetry copies are paired scenes, not independent layouts. The raw arm received 524,288 PPO steps in each of its first two phases for all seeds, plus a third 524,288-step phase for seed 2, matching the canonical run.

PPO training used the same randomized generator and seed per arm, but the realized reset sequences are not necessarily identical step-for-step: the policies end episodes at different times. The held-out scenes and saved teacher-correction states/actions are paired exactly.

## Held-out results

| Seed | Raw solve rate | Canonicalized solve rate | Raw invalid actions | Canonical invalid actions |
|---:|---:|---:|---:|---:|
| 0 | 0.6% (3/512) | 76.6% (392/512) | 75.5 | 25.8 |
| 1 | 0.0% (0/512) | 89.1% (456/512) | 77.8 | 11.2 |
| 2 | 0.0% (0/512) | 85.9% (440/512) | 83.6 | 15.4 |
| Mean ± SD | 0.2% ± 0.3 pp | 83.9% ± 6.5 pp | 79.0 | 17.4 |

Canonicalization improved the mean held-out solve rate by 83.7 percentage points under this matched training budget. Raw-coordinate solve rate remained near zero in all three seeds, and the raw policies made far more invalid moves. The result suggests that simply showing the MLP diverse orientations was not enough for it to learn a reliable coordinate transformation. The canonicalizer supplies that transformation directly, leaving the policy to learn mirror placement in one frame.

The raw validation-best rates were 0.5%, 0.0%, 0.0% for seeds 0–2. The raw arm did not show a late upward validation trend; seed 2 received the full 1.57 million-step matched schedule. This is evidence against simple short-run underfitting at these settings, though it does not rule out a raw architecture that is specifically equivariant or much longer training. All three raw successes occurred on the identity orientation for seed 0; its other seven orientations and every orientation for seeds 1 and 2 scored zero.

## Interpretation and limits

This isolates the value of the representation for the current certified layout family; it does not prove that canonicalization alone solves arbitrary puzzles. The source/goal relationships and barrier geometry remain generator-constrained. Only three training seeds and 64 independent test layouts were used.

## Artifacts

- `raw-vs-canonicalized.png`: matched held-out solve rates.
- `paired-test-summary.csv`: per-seed results.
- `per-symmetry-summary.csv`: solve rate and invalid actions by transform.
- `paired-test-episodes.csv`: all per-scene outcomes for both conditions.
- `progress.csv`: raw arm validation curve and phase budgets.

The canonical policies and report are in `experiments/runs-canonical-generalized-dagger-v1`.
