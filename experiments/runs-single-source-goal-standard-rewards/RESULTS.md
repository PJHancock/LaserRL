# Source/goal randomization with baseline reward costs

This rerun holds the task distribution, banks, PPO settings, five seeds, and
262,144-step budget fixed relative to `runs-single-source-goal`. The bank hash is
identical. It changes the reward costs to the common baseline values: step cost
0.01, translation cost 0, and rotation cost 0. Invalid-action cost remains 0.1.
Each rate below is the mean over five seeds on that condition's held-out 128-scene
test bank; the parenthesized value is the across-seed standard deviation.

| Training/evaluation condition | Original costs: test solve rate | Baseline costs: test solve rate | Change |
| --- | ---: | ---: | ---: |
| Fixed source, fixed goal | 100.0% (0.0 pp) | 100.0% (0.0 pp) | 0.0 pp |
| Fixed source, random goal | 91.7% (1.4 pp) | 92.3% (1.8 pp) | +0.6 pp |
| Random source, fixed goal | 45.8% (7.2 pp) | 65.8% (9.9 pp) | +20.0 pp |
| Random source, random goal | 10.5% (7.6 pp) | 47.3% (9.8 pp) | +36.9 pp |

The same 128-scene all-random `common_random_test` bank was also used across all
conditions. Its mean rates under original versus baseline costs were 2.2% vs
13.8% (fixed/fixed), 12.7% vs 11.3% (fixed/random goal), 8.9% vs 21.1%
(random source/fixed goal), and 10.9% vs 43.1% (both randomized).

These paired results suggest that the previous step and movement costs were
especially harmful when the source varied. The fixed-source/random-goal result
was essentially unchanged. Results remain exploratory with five PPO seeds.
`summary.csv`, per-seed test files, `banks.json`, and `manifest.json` contain the
underlying data and exact settings.
