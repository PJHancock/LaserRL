# Switched mirror identity: learned policy test

## Design

This test builds on the route-teacher-v2 behavior-cloning + PPO experiment. It deterministically rebuilt the fixed-order 256-route demonstration corpus and confirmed that its observations and actions exactly match the saved source archive. The flexible planner then generated routes to either witness permutation from the exact same 256 puzzle/start pairs.

Both policies use seeds 0, 1, 2, 262,144 PPO environment steps per seed, the same PPO configuration, validation bank, checkpoint-selection rule, 64-scene held-out test bank, and matched evaluation action seeds. Behavior cloning used 60 epochs and the same 8,940 sample slots per epoch and batch size for both conditions. Flexible route transitions were resampled to match the fixed baseline BC update budget.

## Held-out test

| Policy | Seed 0 | Seed 1 | Seed 2 | Mean solve rate | Mean invalid actions / episode |
|---|---:|---:|---:|---:|---:|
| Fixed witness order · saved baseline | 62.5% | 50.0% | 59.4% | 57.3% ± 5.3% | 41.7 |
| Either witness order · new policy | 57.8% | 53.1% | 46.9% | 52.6% ± 4.5% | 46.3 |

Paired-seed mean solve-rate change was -4.7 percentage points. Mean invalid actions changed by +4.6 per episode. The evaluation is exploratory (three seeds) and tests this fixed certified barrier family only.

## Demonstration data

The fixed corpus has 8,940 transitions; the flexible planner corpus has 5,241. The flexible planner selected the original witness order in 132 demonstrations and the switched order in 124. BC minibatch updates and PPO steps were matched to the fixed baseline.

This tests the learned policy resulting from flexible planner demonstrations. It does not add explicit mirror permutation augmentation, so any remaining label preference is left for a separate ablation.

## Files

- `summary.csv` and `summary.json`: held-out results by condition and seed.
- `test-episodes.csv`: paired per-scene outcomes.
- `paired-training-routes.json`: same training puzzles/starts and the two teacher routes.
- `flexible-demonstrations.npz`: observation/action corpus used for BC.
- `manifest.json`: source hashes, matched settings, and planner configuration.
