# Laser optics reinforcement learning

A Gymnasium environment where PPO learns to steer mirrors so a laser reaches a
target. The project includes single- and two-mirror puzzles, obstacles, randomized
scenes, training and evaluation tools, a policy viewer, and browser playback.

## Example policy rollouts

The final policy solves these four held-out layouts. The barrier moves around the
board, and each rollout follows a different path. Each clip has zero invalid and
zero no-op actions.

<table>
  <tr>
    <td align="center"><img src="figures/barrier-top.gif" alt="Policy solving a puzzle with the barrier on the top wall" width="300"><br><strong>Top barrier</strong> · 27 steps</td>
    <td align="center"><img src="figures/barrier-right.gif" alt="Policy solving a puzzle with the barrier on the right wall" width="300"><br><strong>Right barrier</strong> · 26 steps</td>
  </tr>
  <tr>
    <td align="center"><img src="figures/barrier-bottom.gif" alt="Policy solving a puzzle with the barrier on the bottom wall" width="300"><br><strong>Bottom barrier</strong> · 36 steps</td>
    <td align="center"><img src="figures/barrier-left.gif" alt="Policy solving a puzzle with the barrier on the left wall" width="300"><br><strong>Left barrier</strong> · 31 steps</td>
  </tr>
</table>

These are examples, not an aggregate score. They come from the held-out test
bank used by the [canonicalized generalized DAgger study](experiments/runs-canonical-generalized-dagger-v1/RESULTS.md).

## Setup and play

```bash
uv sync
uv run python src/optics_play.py --puzzle single
```

Open **http://127.0.0.1:8765**. Use the arrow controls to move a mirror and Q/E
to rotate it. Try `--puzzle relay` for two mirrors. Saved demonstrations are in
[`artifacts/`](artifacts/).

## Project layout

| Path | Contents |
| --- | --- |
| `src/` | Environment, experiment runner, scene generation, playback, and policy viewer. |
| `experiments/scripts/` | Scripts for individual studies and transfer evaluations. |
| `experiments/` | Frozen scene splits and run outputs. |
| `tests/` | Environment and experiment checks. |
| `artifacts/` | Example HTML and image outputs. |
| `docs/policy-examples/` | Animated GIF copies displayed in the README. |
| `LaserRL-Project-Overview.pptx` | Project overview deck with the policy rollout GIFs embedded. |

The overview PowerPoint embeds its animated rollout GIFs. The GIF copies under
`docs/` are only needed to show the examples in this README.

## Experiments

| Study | Question | Script / output |
| --- | --- | --- |
| Starting-pose diversity | How does the number of training mirror starts affect held-out performance? | `src/optics_experiment.py`; `experiments/runs-single/` |
| Single-mirror baseline | How do fixed or randomized mirror starts affect learning? | `experiments/scripts/single_mirror_baseline.py`; `experiments/runs-single-mirror-baseline/` |
| Two-mirror baseline | How do fixed or randomized joint starts affect learning? | `experiments/scripts/two_mirror_baseline.py`; `experiments/runs-two-mirror-baseline/` |
| Source and goal | Does varying the laser source or target help the policy generalize, and how do baseline reward costs affect it? | `experiments/scripts/source_goal_experiment.py`; `experiments/runs-single-source-goal/`; `experiments/runs-single-source-goal-standard-rewards/` |
| Movement penalties | How do translation and rotation costs affect mirror movement and solving? | `experiments/scripts/movement_penalty_experiment.py`; `experiments/runs-movement-penalties/` |
| Reflection bonuses | Do bonuses for hitting distinct mirrors improve learning? | `experiments/scripts/reflection_bonus_experiment.py`; `experiments/runs-reflection-bonuses/` |
| Randomized-scene progression | How does performance change as scenes add boxes and mirrors? | `src/optics_experiment.py train-scenes`; `experiments/runs-progression/` |
| Barrier training | Can policies learn a puzzle that requires two distinct mirror reflections? | `experiments/scripts/train_barrier.py`; `experiments/runs-barrier-training/` |
| Required-two-mirror transfer | Can existing policies solve barrier scenes outside their training setup? | `experiments/scripts/required_two_mirror_test.py`; `experiments/runs-required-two-mirrors/` |
| Curriculum study | Does staged training help on increasingly difficult reflection tasks? | `experiments/scripts/curriculum_experiment.py`; `experiments/runs-curriculum-study-v2/` |
| Route teacher | Do collision-free planner demonstrations help PPO solve random-start two-mirror layouts? | `experiments/scripts/route_teacher_experiment.py`; `experiments/runs-route-teacher-v2/` |
| Route-teacher DAgger | Do planner corrections from learner-visited states improve route imitation? | `experiments/scripts/route_teacher_dagger_experiment.py`; `experiments/runs-route-teacher-dagger-v2/` |
| Route-teacher symmetry transfer | Does canonicalizing board rotations and reflections help a learned policy transfer? | `experiments/scripts/route_teacher_symmetry_experiment.py`; `experiments/runs-route-teacher-symmetry-v1/` |
| Generalized curriculum | Do randomized edge sources, targets and certified barriers benefit from staged starts or route demonstrations? | `experiments/scripts/generalized_curriculum_experiment.py`; `experiments/runs-generalized-curriculum-v1/` |
| Canonicalized generalized DAgger | Does canonicalizing board symmetries and training with planner corrections transfer to randomized sources, targets, barriers and starts? | `experiments/scripts/canonicalized_generalized_dagger.py`; `experiments/runs-canonical-generalized-dagger-v1/` |
| Raw versus canonicalized generalized DAgger | Does explicit coordinate canonicalization help beyond training on the same randomized orientations and layouts? | `experiments/scripts/raw_generalized_ablation.py`; `experiments/runs-raw-generalized-dagger-v1/` |
| Controlled two-mirror ablations | How do training duration, start diversity, and action costs affect two-mirror solving? | `experiments/scripts/controlled_ablation_suite.py`; `experiments/runs-controlled-two-mirror-ablations*/` |
| Beam-path observation | Does adding beam-path information improve policy learning? | `experiments/scripts/beam_path_observation_experiment.py`; `experiments/runs-beam-path-observation/` |
| Switched mirror identity | Can the route planner choose either mirror-to-witness assignment, and does training from those routes help the policy? | `experiments/scripts/switched_mirror_identity_multigoal_test.py`; `experiments/scripts/switched_mirror_policy_experiment.py`; `experiments/runs-switched-mirror-identity-v2/`; `experiments/runs-switched-mirror-policy-v1/` |
| Mirror-slot augmentation | Does swapping mirror observation slots and matching actions help the learned policy? | `experiments/scripts/switched_mirror_augmentation_experiment.py`; `experiments/runs-switched-mirror-augmentation-v1/` |
| Canonicalized policy mirror augmentation | Does mirror-slot augmentation further improve the canonicalized generalized policy? | `experiments/scripts/canonicalized_mirror_permutation_finetune.py`; `experiments/runs-canonical-mirror-augmentation-v1/` |

## Recent findings

- The canonicalized generalized DAgger policy solved **83.9% ± 6.5 pp** on the
  held-out test set. The set contains 64 independent base layouts, each tested
  under eight board symmetries. See the [full results](experiments/runs-canonical-generalized-dagger-v1/RESULTS.md).
- Allowing the RRT teacher to choose either mirror assignment reduced its mean
  route length on the paired planner test, but the first learned policy from
  flexible-planner demonstrations scored **52.6%**, below the fixed-assignment
  reference at **57.3%**. See the [planner test](experiments/runs-switched-mirror-identity-v2/RESULTS.md)
  and [policy test](experiments/runs-switched-mirror-policy-v1/RESULTS.md).
- Adding mirror-slot swaps to that flexible-policy behavior-cloning data raised
  mean solve rate to **60.4%** in the three-seed test, with substantial variation
  across seeds. A later fine-tune from the already-trained canonicalized policy
  did not beat its validation checkpoints, so it retained the previous **83.9%**
  test result. See the [flexible-policy augmentation](experiments/runs-switched-mirror-augmentation-v1/RESULTS.md)
  and [canonicalized fine-tune](experiments/runs-canonical-mirror-augmentation-v1/RESULTS.md).

For the main diversity experiment, create splits, train, then evaluate:

```bash
uv run python src/optics_experiment.py prepare --puzzle single --seed 2026 \
  --train-count 128 --validation-count 16 --test-count 64 \
  --output experiments/single-splits.json
uv run python src/optics_experiment.py train \
  --splits experiments/single-splits.json --sizes 1,16,128 \
  --seeds 0,1,2 --timesteps 131072 --output experiments/runs-single
uv run python src/optics_experiment.py evaluate --runs experiments/runs-single
```

Run a focused experiment by invoking its script, for example:

```bash
uv run python experiments/scripts/train_barrier.py
uv run python experiments/scripts/required_two_mirror_test.py
```

## Two-mirror barrier task

The barrier puzzle places a tall box between the laser and target. Its geometry is
chosen so a direct beam or a one-reflection path cannot reach the target. The
saved solution witness hits both distinct mirrors before the target; the
environment's ray tracer checks each generated layout.

Barrier training compares starts sampled near that witness with uniformly random
legal, unsolved starts. These are separate training conditions, not curriculum
stages. Validation selects each checkpoint by solve rate, then mean return, then
the earlier checkpoint. Held-out test scenes do not select checkpoints. The
transfer evaluation instead measures existing progression policies on barrier
scenes they were not trained on. A valid witness proves a solution exists, but
does not guarantee every start can reach it within the 100-step episode limit.

To view a saved policy, run `uv run python src/policy_viewer.py` and select an
experiment root in the page. For the route-teacher study, choose
`experiments/runs-route-teacher-v2`, then select `ppo`, `route_bc_ppo`, or
`route_teacher_demo`. The viewer shows held-out solve rates by seed, mean and
standard deviation, invalid-action counts, and planner route coverage above the
playback controls. The policy conditions offer validation and random-start test
scenes; the planner condition offers 16 saved demonstrations. To regenerate
those demonstrations, run:

```bash
uv run python experiments/scripts/export_route_demonstrations.py \
  --runs experiments/runs-route-teacher-v2 --count 16
```

The DAgger follow-up is in `experiments/runs-route-teacher-dagger-v2`. In the
viewer, choose this experiment root, then compare `dagger_ppo` against the saved
`reference_ppo` and `reference_route_bc_ppo` policies. Its results panel includes
the matched test bank and a fresh confirmation bank. To regenerate the report:

```bash
uv run python experiments/scripts/route_teacher_dagger_experiment.py \
  --source-run experiments/runs-route-teacher-v2 \
  --output experiments/runs-route-teacher-dagger-v2 --timesteps 524288
uv run python experiments/scripts/route_teacher_dagger_extend.py \
  --runs experiments/runs-route-teacher-dagger-v2 --additional-steps 524288
uv run python experiments/scripts/route_teacher_dagger_report.py \
  --root experiments/runs-route-teacher-dagger-v2
```

## Generalized two-mirror curriculum

This study compares one-shot PPO, staged PPO, and route-demonstration BC followed
by the same PPO curriculum. The stages use fixed canonical endpoints with
near-witness starts, randomized endpoints with near-witness starts, then
randomized endpoints with random legal starts. Source edges are rotated or
reflected across the board; targets and barrier dimensions/positions are sampled
per layout. The barrier is placed by a geometric screen that blocks the direct
ray and every one-reflection path from the source ray to the target circle. The
ray tracer separately verifies a legal two-reflection witness for every layout.
The distribution is broad within this certified family; it does not claim to
cover every possible board arrangement.

## Canonicalized generalized DAgger

This follow-up starts from the narrow-family route-teacher DAgger checkpoints.
The wrapper maps each puzzle to a canonical frame (source entering from the left
and the barrier attached to the top wall), transforms policy actions back to the
world frame, and preserves world-frame rendering. Training randomizes legal
unsolved mirror starts, source height, target location, and certified barrier
position and dimensions. The held-out bank contains 64 independently sampled
layouts, each evaluated under all eight board rotations/reflections. These are
512 episodes per seed but only 64 independent base layouts.

Across three seeds, the initial narrow-family DAgger policies solved 25.0% ±
5.4 pp of the held-out scenes. After canonicalized generalized DAgger and up to
1.57 million additional PPO steps for the undertrained third seed, solve rate was
83.9% ± 6.5 pp. The validation curves are noisy, so checkpoints are selected by
validation solve rate. See `experiments/runs-canonical-generalized-dagger-v1/RESULTS.md`
for per-seed outcomes, validation progression, and limitations.

To inspect a rollout, run `uv run python src/policy_viewer.py`, choose
`experiments/runs-canonical-generalized-dagger-v1`, then select
`canonical_generalized_dagger` or `initial_dagger` and a held-out test scene.

The paired raw-versus-canonicalized ablation is in
`experiments/runs-raw-generalized-dagger-v1/RESULTS.md`. Its policy-viewer root
offers both `raw_coordinates` and `canonicalized` conditions on the same test
bank, alongside their per-seed comparison. The raw policies stayed near zero
solve rate after a matched 1.0–1.57 million PPO steps per seed, while the
canonicalized policies averaged 83.9% ± 6.5 pp.

Run the default three-seed comparison with:

```bash
uv run python experiments/scripts/generalized_curriculum_experiment.py
```

`progress.csv` records performance on the three validation levels at each
checkpoint, `summary.csv` reports held-out randomized-layout/random-start test
results, and `manifest.json` records split seeds, generation counts, budgets,
software versions, and source hashes. Open the output root in the policy viewer
to replay starts from `fixed_near`, `randomized_near`,
`randomized_random_validation`, or `randomized_random` (test).
Generate the aggregate table and largest validation drop with:

```bash
uv run python experiments/scripts/generalized_curriculum_report.py \
  --runs experiments/runs-generalized-curriculum-v1
```

## Checkpoint selection

New runs save the checkpoint with the highest validation solve rate. Ties go to
higher validation mean return; exact ties keep the earlier checkpoint. Test
results are held out from selection.
