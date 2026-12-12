# Mirror permutation augmentation policy test

## Design

This follow-up takes the flexible-planner demonstrations from switched-mirror-policy-v1 and appends a mirror-slot-swapped copy of every state-action pair for behavior cloning. The two mirror observation blocks (features 7–10 and 11–14) and action triplets (0–2 and 3–5) are exchanged together. Shared puzzle fields, obstacle fields, PPO training environment, and evaluation remain unchanged.

The three conditions use seeds 0, 1, 2, 60 BC epochs, 8,940 sample slots per epoch, 262,144 PPO environment steps, the same validation/checkpoint rule, and the same 64 held-out puzzle/start pairs with matched action seeds. Because the augmented corpus is larger than the fixed BC slot budget, each epoch samples a shuffled subset without replacement.

## Held-out test

| Policy | Seed 0 | Seed 1 | Seed 2 | Mean solve rate | Mean invalid actions / episode |
|---|---:|---:|---:|---:|---:|
| Fixed assignment · reference | 62.5% | 50.0% | 59.4% | 57.3% ± 5.3% | 41.7 |
| Flexible planner · no augmentation | 57.8% | 53.1% | 46.9% | 52.6% ± 4.5% | 46.3 |
| Flexible planner · permutation augmentation | 70.3% | 68.8% | 42.2% | 60.4% ± 12.9% | 38.2 |

Permutation augmentation changed mean solve rate by +7.8 percentage points relative to flexible planning without augmentation, and by +3.1 points relative to the fixed-assignment reference. It changed mean invalid actions by -8.1 per episode relative to flexible planning without augmentation.

Across the 192 paired seed-scene outcomes, the no-augmentation and augmented policies both solved 77; no-augmentation alone solved 24, augmentation alone solved 39, and neither solved 52. This is exploratory with three seeds and does not establish a general performance effect.

## Files

- `summary.csv` and `summary.json`: test metrics by condition and seed.
- `test-episodes.csv`: per-scene results for paired comparisons.
- `paired-solve-pattern.json`: solve overlap across paired outcomes.
- `augmented-demonstrations.npz`: BC data after mirror-slot augmentation.
- `manifest.json` and `augmentation.json`: exact settings and feature/action mapping.
