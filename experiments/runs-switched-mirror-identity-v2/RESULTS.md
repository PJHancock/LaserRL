# Switched mirror identity: paired multi-goal RRT test

## Design

This planner-only test reuses all 64 held-out random-start scenes from route-teacher-v2. Each exact puzzle and start is planned three ways: fixed witness order, forced-switched witness order, and one multi-root goal tree containing both permutations. The same environment settings, 2,500 RRT iteration limit, 200 shortcut attempts, and per-scene random seed are used in each condition. No policy was trained.

Both witness permutations were ray-traced before planning and required to solve using both mirrors. Every found route was replayed through the environment.

| Metric | Fixed | Switched | Either assignment |
|---|---:|---:|---:|
| Direct legal routes | 3/64 | 3/64 | 6/64 |
| Routes found | 64/64 | 64/64 | 64/64 |
| Routes within 100-step horizon | 64/64 | 64/64 | 64/64 |
| Successful route replays | 64/64 | 64/64 | 64/64 |
| Mean route length (moves) | 35.27 | 38.67 | 19.12 |
| Median route length (moves) | 30.50 | 39.50 | 18.00 |

Forcing the swapped assignment alone was shorter in 27 paired scenes and longer in 36. The flexible multi-goal planner chose the swapped witness in 28 scenes and the original witness in 36. Against fixed order, flexible was shorter in 41, equal in 13, and longer in 10; mean paired change was -16.14 moves.

The multi-goal condition uses one goal tree with both witness assignments as roots and the same RRT iteration budget; it does not run two full searches and pick the better result. This isolates the planner-level benefit of an unordered witness. It does not test whether a learned policy becomes invariant to mirror identity.

## Files

- `paired-results.csv`: one row per scene and condition.
- `summary.json`: aggregate and paired metrics.
- `manifest.json`: source bank hashes and planner settings.
