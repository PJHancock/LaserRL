# Canonicalization plus mirror permutation augmentation

## Design

Both fine-tuning arms start from each seed’s same selected canonicalized generalized DAgger checkpoint. They use the same three rounds of saved canonical-frame DAgger corrections, 15 behavior-cloning epochs, matched BC example and optimizer-update counts, 524,288 PPO steps, validation bank, checkpoint rule, and held-out bank. The repeat control uses each original correction twice per epoch; the augmented arm uses each original correction once and its mirror-slot-swapped copy once. PPO then continues in the canonicalized environment.

The held-out set contains 64 layouts under eight symmetries (512 episodes per seed). These symmetry views are related cases, not 512 independent layouts. The original checkpoint provides the previously reported canonicalized score for context; the repeat control is the matched comparison for the added fine-tuning budget.

After correction-only BC and the PPO continuation, neither arm exceeded the starting checkpoint’s validation solve rate for any seed. The original checkpoint was therefore retained for held-out evaluation in all six arm/seed runs. The post-BC candidates are not test-scored because checkpoint selection uses validation only.

## Held-out results

| Condition | Seed 0 | Seed 1 | Seed 2 | Mean ± SD | Invalid actions / episode |
|---|---:|---:|---:|---:|---:|
| Canonicalized checkpoint (83.9% reference) | 76.6% | 89.1% | 85.9% | 83.9% ± 6.5% | 17.4 |
| Canonicalized + repeat control | 76.6% | 89.1% | 85.9% | 83.9% ± 6.5% | 17.4 |
| Canonicalized + mirror augmentation | 76.6% | 89.1% | 85.9% | 83.9% ± 6.5% | 17.4 |

Mirror augmentation changed mean solve rate by +0.0 percentage points versus the matched repeat control and +0.0 points versus the 83.9% canonicalized checkpoint reference.

## Files

- `summary.csv`: solve metrics by seed and condition.
- `test-episodes.csv`: paired held-out outcomes.
- Each condition/seed directory contains BC losses, validation history, selected checkpoint, and test episodes.
