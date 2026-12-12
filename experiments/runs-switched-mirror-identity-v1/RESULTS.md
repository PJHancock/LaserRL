# Switched mirror identity: paired RRT test

## Design

This planner-only test reuses all 64 held-out random-start scenes from route-teacher-v2. Each exact puzzle and starting mirror pose is planned twice: once to the saved witness in its original mirror order, and once to those same two witness poses in reversed order. Each pair uses the same environment configuration, bidirectional RRT-Connect implementation, iteration limit, shortcut rule, and random seed. No policy was trained.

Both terminal assignments were ray-traced before planning and required to solve using both distinct mirrors. Every found route was replayed through the environment; routes longer than the 100-step episode horizon are reported separately.

| Metric | Fixed assignment | Switched assignment |
|---|---:|---:|
| Direct legal routes | 3/64 | 3/64 |
| Routes found | 64/64 | 64/64 |
| Routes within 100-step horizon | 64/64 | 64/64 |
| Successful route replays | 64/64 | 64/64 |
| Mean route length (moves) | 35.27 | 38.67 |
| Median route length (moves) | 30.50 | 39.50 |

Among 64 pairs where both planners found a route, the switched assignment was shorter in 27, equal in 1, and longer in 36. Mean switched-minus-fixed route length was 3.41 moves.

This isolates goal identity assignment for the route planner on the existing narrow barrier family. It does not test whether a learned policy becomes identity-invariant; that requires a separate policy-training ablation with mirror-permutation augmentation.

## Files

- `paired-results.csv`: one row per episode and assignment, including route and replay outcomes.
- `summary.json`: paired aggregate metrics.
- `manifest.json`: source bank hashes and exact planner settings.
