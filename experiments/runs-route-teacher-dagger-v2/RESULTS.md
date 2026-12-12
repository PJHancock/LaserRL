# Route-teacher DAgger results

This matched follow-up uses the same narrow certified barrier family, validation bank, and historical test bank as `runs-route-teacher-v2`. It initializes from the original route demonstrations, collects three rounds of learner-visited states, asks the RRT teacher for a legal next action every 16 policy steps and after invalid actions, behavior-clones the accumulated labels, then fine-tunes with PPO. Each seed received 524,288 PPO steps followed by a continuation to 1,048,576 total steps. The best checkpoint was selected using the matched validation bank.

The route-BC reference is the prior `route_bc_ppo` policy. The fresh confirmation bank contains 64 new layouts and starts from the same narrow puzzle generator; it was evaluated once and did not select checkpoints.

## Held-out results


### Matched historical test bank

| Method | Seed 0 | Seed 1 | Seed 2 | Mean ± SD | Solved | Mean invalid actions |
|---|---:|---:|---:|---:|---:|---:|
| DAgger + PPO | 75.0% | 85.9% | 76.6% | 79.2% ± 4.8% | 152/192 | 23.6 |
| PPO from scratch | 0.0% | 0.0% | 0.0% | 0.0% ± 0.0% | 0/192 | 6.9 |
| Route BC + PPO | 62.5% | 50.0% | 59.4% | 57.3% ± 5.3% | 110/192 | 41.7 |

### Fresh confirmation bank

| Method | Seed 0 | Seed 1 | Seed 2 | Mean ± SD | Solved | Mean invalid actions |
|---|---:|---:|---:|---:|---:|---:|
| DAgger + PPO | 71.9% | 75.0% | 62.5% | 69.8% ± 5.3% | 134/192 | 32.3 |
| PPO from scratch | 0.0% | 0.0% | 0.0% | 0.0% ± 0.0% | 0/192 | 8.8 |
| Route BC + PPO | 54.7% | 48.4% | 50.0% | 51.0% ± 2.7% | 98/192 | 50.4 |

## Longer-training check

Best validation checkpoints were:
- Seed 0: 81.2% at 655,360 total PPO steps.
- Seed 1: 75.0% at 688,128 total PPO steps.
- Seed 2: 75.0% at 884,736 total PPO steps.

The matched DAgger solve rate rose from 63.5% after the initial 524,288-step run to 79.2% after continuing training to 1,048,576 steps, a 15.7 percentage-point gain from the longer training. The final DAgger rate was 21.9 points above the prior route-BC policy on the matched bank. On the fresh confirmation bank, DAgger scored 69.8% versus 51.0% for route BC, an 18.8-point gain. Mean invalid actions also fell from 41.7 to 23.6 on the matched bank and from 50.4 to 32.3 on the fresh bank. These three-seed results are exploratory, not a statistical significance claim. The validation curves remain non-monotonic; the best-checkpoint rule matters, and the last checkpoint should not be substituted for the selected one.

## Teacher corrections and limitations

The three rounds produced 878 correction labels across the three seeds, with no RRT planning failures. DAgger improved solve rate and reduced invalid actions relative to the route-BC reference on both banks. However, this experiment retains the original fixed source/goal regions and top-attached barrier family. It does not yet test all barrier walls, source edges, or goal quadrants. The result is evidence for learner-state correction on this family, not a general two-mirror solver.

## Artifacts

- `validation-curves.png`: validation rate through 1,048,576 total steps.
- `summary.csv`: DAgger held-out matched-test results by seed.
- `confirmation-summary.csv`: fresh-bank results for DAgger and both references.
- `pre-extension-summary.json`: test results captured before the 524k-to-1,048k continuation.
- `test-episodes.csv` and `confirmation-episodes.csv`: per-scene outcomes.
- `dagger-corrections.csv`: replans, labels, failures, and learner solve counts.
- Per-seed `extension.json`: validation during the longer PPO continuation.
