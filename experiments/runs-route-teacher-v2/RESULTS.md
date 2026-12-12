# Route teacher experiment

The teacher uses bidirectional RRT in the six-dimensional joint mirror-pose space. Its goal is the verified, ray-traced witness for each certified barrier layout. Every planner edge is expanded into environment-sized actions and checked against the environment’s exact pose-clearance rules. The resulting 256 random-start routes were behavior-cloned for 60 epochs, then PPO fine-tuned for the same 262,144 environment steps as the from-scratch baseline.

The planner uses the witness as privileged teacher information. The deployed PPO policy receives only the normal environment observation; it does not receive the witness or planner state.

## Held-out test results

| Condition | Seed 0 | Seed 1 | Seed 2 | Mean across seeds |
|---|---:|---:|---:|---:|
| PPO from scratch | 0.0% | 0.0% | 0.0% | 0.0% ± 0.0% |
| Route BC + PPO | 62.5% | 50.0% | 59.4% | 57.3% ± 5.3% |

The scratch models solved 0/64 random-start test scenes for each seed. Route BC + PPO solved 40/64, 32/64, and 38/64 scenes respectively: 110/192 overall (57.3%). The test layouts were shared across conditions and were not used for checkpoint selection.

## Route-planner coverage

The planner found routes for 64/64 held-out random starts, and replayed all 64 successfully with 0 rejected actions. Mean route length was 35.2 steps, maximum 86. The training demonstration set contained 8,940 state-action pairs from 256 accepted routes; one attempted start was dropped and resampled.

## What remains rough

Route BC + PPO averaged 41.7 rejected actions per test episode because some unsolved episodes repeatedly proposed illegal joint moves. 83/192 episodes had at least 50 rejected actions. Among solved episodes, the mean was 1.7 rejected actions. This points to a distribution-shift problem: imitation transfers useful route segments, but the learned policy does not reliably stay on the teacher’s legal path.

This is a strong proof of concept, not a robust final policy. The next improvement should use DAgger-style corrections: roll out the cloned policy, ask the planner to replan from states it actually visits, add those corrective state-action pairs, and repeat. A feasibility filter for proposed joint actions may also reduce invalid moves.

## Artifacts

- `validation-curves.png`: validation solve rate over PPO fine-tuning, mean and seed range.
- `summary.csv`: best-validation checkpoint test results per seed.
- `route-teacher-coverage.csv` and `route-teacher-replay.json`: planner coverage and replay verification.
- `teacher-example.html`: one complete route-teacher rollout from a random held-out start.
- `route-demonstrations.json`: 16 route sequences available in the policy viewer.
- `demonstrations.npz`: observation-action demonstrations used for behavior cloning.
- `banks.json`, `manifest.json`, and per-run `validation.csv`: exact scenes and training configuration.

Reproduce with `uv run python experiments/scripts/route_teacher_experiment.py --output experiments/runs-route-teacher-v2 --seeds 0,1,2 --timesteps 262144 --demonstrations 256 --bc-epochs 60 --validation-count 32 --test-count 64 --eval-interval 32768`. Regenerate the report with `uv run python experiments/scripts/route_teacher_report.py --root experiments/runs-route-teacher-v2`.
