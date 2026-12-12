# Curriculum study results

This report combines the pre-existing independent scene-progression runs with a new matched comparison of one-shot PPO, staged curriculum PPO, and curriculum PPO with witness-potential shaping.

## Existing scene progression

These were separately trained models at each scene level, not a transferred curriculum. Values below are the mean best-validation solve rate across five seeds.

| Scene level | Mean solve rate | Change from previous level |
|---|---:|---:|
| `boxes-1-mirrors-1` (5 seeds) | 92.5% | — |
| `boxes-1-mirrors-2` (5 seeds) | 68.1% | -24.4 pp |
| `boxes-2-mirrors-2` (5 seeds) | 47.5% | -20.6 pp |
| `boxes-2-mirrors-3` (5 seeds) | 25.0% | -22.5 pp |

The largest observed drop in those independent runs is from one box / one mirror to one box / two mirrors. These comparisons suggest increasing task complexity is associated with lower performance, but they do not establish what happens when one policy is progressively trained across those levels.

## New matched experiment

Each model received 262,144 environment steps over three seeds. One-shot PPO sampled the final task mixture from the start. Curriculum PPO trained on the one-reflection level, then the two-reflection-witness level, then the final mixture. The heuristic condition used the same schedule plus a potential-based reward toward the generated witness; the witness was not part of the observation. All conditions used fresh held-out layout banks and random legal starts.

**Important comparability caveat:** every new level used a two-mirror environment and six-dimensional action, including Level 1. Level 1 has a verified one-reflection solution, but the spare mirror is still movable and starts randomly. The curriculum only spends 65,536 steps on Level 1. This is not the original one-mirror task, whose existing runs used one mirror and 131,072 steps. Do not read the new 7–14% easy-level rates as PPO failing the original one-mirror setting.

| Condition | Checkpoint | One-reflection test | Two-reflection witness test | Certified two-required test |
|---|---|---:|---:|---:|
| One-shot | stage-0 | 2.1% ± 1.9% | 2.1% ± 1.5% | 0.0% ± 0.0% |
| One-shot | stage-1 | 11.5% ± 1.9% | 12.0% ± 2.9% | 0.0% ± 0.0% |
| One-shot | stage-2 | 10.4% ± 3.7% | 10.4% ± 4.5% | 0.0% ± 0.0% |
| One-shot | final | 7.3% ± 1.9% | 7.8% ± 5.6% | 0.0% ± 0.0% |
| Curriculum | stage-0 | 2.1% ± 1.9% | 2.1% ± 1.5% | 0.0% ± 0.0% |
| Curriculum | stage-1 | 14.1% ± 2.2% | 16.1% ± 3.9% | 0.0% ± 0.0% |
| Curriculum | stage-2 | 10.4% ± 6.0% | 8.3% ± 1.5% | 0.0% ± 0.0% |
| Curriculum | final | 12.0% ± 2.7% | 6.8% ± 4.1% | 0.0% ± 0.0% |
| Curriculum + witness potential | stage-0 | 2.1% ± 1.9% | 2.1% ± 1.5% | 0.0% ± 0.0% |
| Curriculum + witness potential | stage-1 | 13.0% ± 0.7% | 13.0% ± 1.9% | 0.0% ± 0.0% |
| Curriculum + witness potential | stage-2 | 17.7% ± 8.5% | 19.3% ± 1.9% | 0.0% ± 0.0% |
| Curriculum + witness potential | final | 12.5% ± 2.2% | 15.6% ± 3.4% | 0.0% ± 0.0% |

Rates are means across the three training seeds; the ± value is the population standard deviation across seeds. Each seed was evaluated on 64 held-out scenes per level. All three methods solved 0 of 64 certified two-required test scenes for every seed.

## What the results say

- Within the matched two-mirror experiment, the curriculum improved the final one-reflection-layout test rate over one-shot PPO by 4.7 percentage points, but the two-reflection-witness rate was 1.0 point lower. This is weak evidence of a curriculum benefit, not a decisive win.
- Witness-potential shaping improved final test rates over one-shot PPO by 5.2 points on the one-reflection level and 7.8 points on the two-reflection-witness level. It also exceeded plain curriculum by 0.5 and 8.8 points respectively. These are promising exploratory gains across only three seeds.
- The largest measured curriculum-transition drop was on the two-reflection-witness test: plain curriculum fell from 16.1% after Level 1 to 8.3% after Level 2, a 7.8-point decline. Witness-potential shaping avoided that intermediate drop, though its final Level 2 rate later fell from 19.3% to 15.6%.
- None of the new conditions solved certified two-required layouts from random starts. The largest performance gap is therefore between witness-based two-reflection scenes and layouts that are proven to require two reflections.
- The new curriculum stage checkpoints show regression after transitions on some tasks. Inspect `validation-curves.png` and `heldout-stage-comparison.png`; do not describe this as monotonic curriculum learning.
- The current heuristic only pulls poses toward one generated witness. It does not teach a legal route from an arbitrary start. The existing barrier study found near-witness training solved about 88% of held-out near-witness starts on average but only about 3.6% of random starts, supporting the interpretation that finding the solution basin is the major gap.

## Files

- `validation-curves.png`: per-level validation curves, averaged across seeds with min-to-max shading.
- `heldout-stage-comparison.png`: held-out solve rates at initial, stage-boundary, and final checkpoints.
- `test-summary.csv` and `validation.csv` files: episode aggregates and learning checkpoints.
- `manifest.json` and `banks.json`: configurations, definitions, and exact evaluation layouts.

Reproduce training with `uv run python experiments/scripts/curriculum_experiment.py --output experiments/runs-curriculum-study-v2 --seeds 0,1,2 --timesteps 262144`. Regenerate this report and plots with `uv run python curriculum_report.py`.

These are exploratory results. The three seeds share the same held-out scene banks, and each layout has one random start per evaluation. A stronger follow-up would use more training seeds and either witness-guided action demonstrations or a planner that produces legal paths from random starts.
