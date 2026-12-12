# Laser Optics Reinforcement Learning

A Gymnasium environment where PPO learns to steer mirrors so a laser reaches a
target. The environment includes single- and two-mirror puzzles, obstacles, randomized
scenes, training and evaluation tools, a policy viewer, and browser playback.
This environment is the experimental testbed for the research questions in
*Learning Generalization through Diversity in LaserRL*. The [research writeup](https://drive.google.com/file/d/1Erakm6agfFDuwEpwDkTPmRdvTNO5dO4G/view?usp=sharing)
describes the experiments and results, and the [project presentation](https://docs.google.com/presentation/d/1IzylbHsvqbIi7031ZfxesZqGdeIeRuRA/edit?usp=sharing&ouid=114438142545074573548&rtpof=true&sd=true)
provides a visual overview of the same questions and findings.

## Example policy rollouts

The clips show individual episodes, not aggregate performance. The random-action
baseline and single-mirror PPO use the same held-out, obstacle-free scene.

<table>
  <tr>
    <td align="center"><img src="assets/random-policy-baseline.gif" alt="Uniform random actions on a held-out single-mirror puzzle without a barrier" width="300"><br><strong>Random-action baseline</strong><br>Samples random mirror moves, failing to solve this held-out start within 100 steps.</td>
    <td align="center"><img src="assets/single-mirror-ppo.gif" alt="One-mirror PPO policy solving the same held-out puzzle as the random baseline" width="300"><br><strong>Single-mirror PPO</strong><br>Trained across varied mirror poses, it solves the same held-out scene in 2 steps.</td>
  </tr>
  <tr>
    <td align="center"><img src="assets/two-mirror-dagger.gif" alt="RRT route-teacher DAgger policy solving a two-mirror barrier puzzle" width="300"><br><strong>Two-mirror RRT + DAgger + PPO</strong><br> The policy is initialized with RRT routes, receives additional direction from the learner-state corrections, and then PPO fine-tuned. It solves this barrier scene in 18 steps.</td>
    <td align="center"><img src="assets/barrier-right.gif" alt="Final canonicalized generalized DAgger policy solving a held-out two-mirror puzzle with the barrier on the right wall" width="300"><br><strong>Canonicalized generalized DAgger</strong><br> Canonicalized boards and DAgger corrections support increased generalization, allowing the policy to perform well on this held-out right-barrier example in 26 steps (83.9% ± 6.5 pp mean test rate).</td>
  </tr>
</table>

## Open the policy viewer

The local viewer lets you browse saved policies from the experiments below and
replay their validation or held-out test scenes. From the repository root, run:

```bash
uv sync
uv run python src/policy_viewer.py
```

Then open **http://127.0.0.1:8765**. The viewer discovers saved runs under
`experiments/` and groups them by study. Choose an experiment, policy condition,
seed, checkpoint, and scene to play a rollout. To use a different port, pass
`--port 8766`; to browse a different run directory, pass `--runs
path/to/runs`.

## Setup and play

```bash
uv sync
uv run python src/optics_play.py --puzzle single
```

Open **http://127.0.0.1:8765**. Use the arrow controls to move a mirror and Q/E
to rotate it. Use `--puzzle relay` for a two-mirror puzzle.

## Project layout

| Path | Contents |
| --- | --- |
| `src/` | Environment, experiment runner, scene generation, playback, and policy viewer. |
| `experiments/scripts/` | Scripts for individual studies and transfer evaluations. |
| `experiments/` | Frozen scene splits and run outputs. |
| `tests/` | Environment and experiment checks. |
| `assets/` | Animated policy rollouts displayed above. |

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
