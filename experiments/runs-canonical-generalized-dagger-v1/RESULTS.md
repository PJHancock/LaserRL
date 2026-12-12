# Canonicalized generalized DAgger results

## Experiment

The policy starts from the narrow-family route-teacher DAgger checkpoint. A geometric canonicalizer maps the source to the left edge pointing east and the single barrier to the top wall; actions are mapped back before the environment applies them. The canonical scene generator varies source height, target position, and certified barrier position and dimensions. Training also samples legal unsolved mirror starts. Each layout is randomly rotated or reflected in D4, while held-out evaluation includes all eight orientations for each base layout.

The barrier certificate excludes direct and one-reflection solutions; each accepted puzzle has an environment-validated two-mirror witness. This is a broad certified family, not every conceivable two-mirror board. The canonical source and target ranges remain constrained by the generator.

## Held-out test

Each seed is evaluated on 64 independently sampled layouts, each repeated under eight symmetries (512 episodes per seed). The symmetry copies are paired views of the same layout/start, not 512 independent puzzles. Checkpoints were selected on a separate 24-layout validation bank.

| Policy | Seed 0 | Seed 1 | Seed 2 | Mean ± SD | Mean invalid actions |
|---|---:|---:|---:|---:|---:|
| Narrow-family DAgger | 21.9% | 31.2% | 21.9% | 25.0% ± 5.4 pp | 18.9 |
| Canonicalized generalized DAgger | 76.6% | 89.1% | 85.9% | 83.9% ± 6.5 pp | 17.4 |

The mean gain is 58.9 percentage points. The selected policy reached the same solve rate in all eight symmetry groups for each seed, as expected when the wrapper applies the exact inverse geometric transform.

## Validation progression

The PPO budget after the narrow-family checkpoint was 524,288 steps per seed, followed by a 524,288-step continuation for all seeds. Seed 2 received one additional 524,288-step continuation because its best validation score was still rising at the end of the prior block. Results below are the maximum validation rates observed in each block; the plot shows the noisy per-evaluation curves.

| Seed | Before generalized PPO | First 524k | Continuation 1 best | Continuation 2 best |
|---:|---:|---:|---:|---:|
| 0 | 29.2% | 75.0% | 79.2% | — |
| 1 | 37.5% | 87.5% | 95.8% | — |
| 2 | 45.8% | 62.5% | 83.3% | 95.8% |

The generalized DAgger rounds added 449 learner-state labels across three seeds, with 0 planner failures. The validation curves are non-monotonic; the best-validation checkpoint rule materially affects results. Seed 2 reached 95.8% on validation during the extra continuation, but its held-out test rate remained 85.9%, so that validation peak should not be read as near-perfect generalization.

## Artifacts

- `validation-progression.png`: validation curves across the training blocks.
- `heldout-comparison.png`: baseline and generalized test performance.
- `progress.csv`, `extension-progress.csv`: per-evaluation validation metrics.
- `selected-test-episodes.csv`: per-scene baseline and selected-policy outcomes.
- `banks.json`: validation/test scenes and symmetry mappings.
- `canonical_dagger_ppo/seed-*`: selected, final, and continuation checkpoints.

To view a rollout, run `uv run python src/policy_viewer.py`, choose `experiments/runs-canonical-generalized-dagger-v1`, then choose `canonical_generalized_dagger` or `initial_dagger` and select a test scene.
