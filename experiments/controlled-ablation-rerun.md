# Controlled two-mirror ablation reruns

## Design

These results supersede the earlier controlled-ablation summary. The earlier runner assigned different held-out scene banks by condition, so its comparisons mixed the treatment effect with test-set difficulty. The corrected runner gives each condition within a study the same validation and test scenes. The reward and duration studies also use the same base scenes and seeds, making their baseline checkpoints directly comparable.

Models were freshly initialized for each study and condition. No policy weights were carried between experiments. Except for the feature named in each study, conditions used the same setup: two mirrors, no obstacles, a fixed laser source at `(0.08, 0.50)` pointing right, a fixed goal at `(0.80, 0.82)`, random legal unsolved joint mirror poses, simultaneous actions on both mirrors, 100-step episodes, and PPO (`n_steps=1024`, batch size `64`, learning rate `0.0003`, 10 epochs, `gamma=0.99`, CPU). Standard reward used success `10`, step cost `0.01`, invalid-action cost `0.1`, and witness-potential shaping scale `1.0`. Five seeds (`0–4`) were used; models received 262,144 steps except the 131,072-step duration condition. The reflection-history input was present in every condition to keep observation sizes identical.

Checkpoints were selected by validation solve rate, with mean return as the tie-breaker. “Own test” is the held-out random-mirror-pose bank for the fixed source and goal. “Common random endpoints” is a shared bank with randomized source and goal. Values are mean ± sample standard deviation over five seeds; each seed's solve rate is measured over 128 episodes.

## Movement penalties

Translation and rotation costs were varied together; all other reward settings and training duration stayed at baseline.

| Translation / rotation cost | Own test solve rate | Mean solve steps | Common random endpoints |
|---|---:|---:|---:|
| `0 / 0` control | 91.6% ± 3.0% | 6.6 | 12.2% ± 2.2% |
| `0.1 / 0.02` | 91.4% ± 2.5% | 7.7 | 13.6% ± 2.9% |
| `0.5 / 0.1` | 90.6% ± 2.8% | 7.2 | 15.2% ± 2.0% |
| `1 / 0.2` | 88.3% ± 4.1% | 7.8 | 15.0% ± 2.3% |
| `2 / 0.4` | 90.3% ± 2.5% | 6.8 | 15.5% ± 1.7% |
| `5 / 1` | 84.7% ± 4.2% | 7.4 | 13.0% ± 2.6% |

Movement costs did not improve solve rate on the familiar fixed-endpoint puzzles. Some penalties raised the shared randomized-endpoint score by a few points, but absolute transfer remained low.

## Mirror-reflection bonuses

Each mirror's first reflection in an episode earned the listed bonus once. All other rewards and training settings stayed at baseline.

| Bonus per distinct mirror | Own test solve rate | Mean solve steps | Both mirrors used on own test | Common random endpoints |
|---:|---:|---:|---:|---:|
| `0` control | 91.6% ± 3.0% | 6.6 | 19.7% ± 3.7% | 12.2% ± 2.2% |
| `0.1` | 91.4% ± 2.5% | 10.0 | 23.1% ± 1.5% | 14.7% ± 3.6% |
| `0.5` | 88.4% ± 4.8% | 8.1 | 23.9% ± 6.1% | 15.9% ± 1.3% |
| `1.0` | 86.2% ± 6.4% | 11.1 | 48.3% ± 15.0% | 14.7% ± 3.2% |

The largest bonus clearly encouraged use of both mirrors, but reduced solve rate and increased solve time. Smaller bonuses produced only modest changes. More mirror contact did not translate into more successful solves.

## Step cost

Training duration remained 262,144 steps; movement costs and reflection bonus were zero.

| Step cost | Own test solve rate | Mean solve steps | Common random endpoints |
|---:|---:|---:|---:|
| `0.01` control | 91.6% ± 3.0% | 6.6 | 12.2% ± 2.2% |
| `0.1` | 91.7% ± 2.5% | 7.7 | 13.4% ± 1.8% |

Increasing the step cost barely changed familiar-puzzle solve rate and did not reduce the number of steps to solve. It also gave only a small transfer change on the shared randomized-endpoint test.

## Training duration

Both conditions used the standard reward and fresh PPO initialization. They shared the same training setup, seed set, validation scenes, and held-out test scenes; only the step budget changed.

| Steps per model | Own test solve rate | Mean solve steps | Common random endpoints |
|---:|---:|---:|---:|
| `131,072` | 88.8% ± 6.1% | 9.8 | 12.5% ± 4.1% |
| `262,144` | 91.6% ± 3.0% | 6.6 | 12.2% ± 2.2% |

On the own-test bank, the longer budget was 2.8 percentage points higher and solved in fewer steps on average. On the common randomized-endpoint bank, the two budgets were effectively tied. The higher 262k result is also the baseline reported in the reflection-bonus and step-cost studies: those control conditions use the same seed, training setup, checkpoint rule, and test scenes. Thus, the apparent baseline difference is explained by comparing a 131k model with a 262k control, not by a different reward baseline. The older 262k figure of 89.4% came from the unpaired run and is superseded here.

## Source and goal randomization

The matched rerun for this separate study was started with randomized-endpoint validation and test banks shared across all four conditions. It was stopped during the first condition and is incomplete; no endpoint-randomization comparisons are reported here. Earlier endpoint-randomization results were not rerun as part of the completed matched matrix and should not be combined with these corrected ablations.

## Files

- Matched run outputs: `experiments/runs-controlled-two-mirror-ablations-matched/`
- Aggregated completed-study results: `experiments/controlled-ablation-summary.csv`
- Runner: `experiments/scripts/controlled_ablation_suite.py`
- Reflection-use evaluation: `experiments/runs-controlled-two-mirror-ablations-matched/reflection-usage-summary.csv`

The matched run folder contains the manifest and shared evaluation banks, per-seed validation histories, selected and final checkpoints, and test episode results for the completed studies. The endpoint-randomization folder contains only its partial first condition.
