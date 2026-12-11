"""Summarize the curriculum study and pre-existing progression runs."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import statistics

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path('experiments/runs-curriculum-study-v2')
CONDITIONS = ['one_shot', 'curriculum', 'curriculum_witness_potential']
LABELS = {'one_shot': 'One-shot', 'curriculum': 'Curriculum',
          'curriculum_witness_potential': 'Curriculum + witness potential'}
LEVELS = ['1', '2', '3']
LEVEL_LABELS = {'1': 'One-reflection witness', '2': 'Two-reflection witness',
                '3': 'Two reflections required'}
CHECKPOINTS = ['stage-0', 'stage-1', 'stage-2', 'final']


def read_csv(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def aggregate(values):
    return statistics.mean(values), min(values), max(values)


def make_curves():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), sharey=True)
    colors = {'one_shot': '#526d9b', 'curriculum': '#d28a28',
              'curriculum_witness_potential': '#288b73'}
    for ax, level in zip(axes, LEVELS):
        for condition in CONDITIONS:
            curves = []
            for seed_dir in sorted((ROOT / condition).glob('seed-*')):
                rows = read_csv(seed_dir / 'validation.csv')
                curves.append([(int(r['steps']), float(r[f'level_{level}_solve_rate'])) for r in rows])
            if not curves:
                continue
            common_steps = sorted(set.intersection(*(set(step for step, _ in curve) for curve in curves)))
            means, mins, maxs = [], [], []
            for step in common_steps:
                vals = [dict(curve)[step] for curve in curves]
                means.append(statistics.mean(vals)); mins.append(min(vals)); maxs.append(max(vals))
            x = np.asarray(common_steps) / 1000
            ax.plot(x, means, color=colors[condition], label=LABELS[condition], linewidth=2)
            ax.fill_between(x, mins, maxs, color=colors[condition], alpha=.13)
        for boundary, label in ((65.536, 'L1 → L2'), (131.072, 'Final mix')):
            ax.axvline(boundary, color='#777777', linewidth=1, linestyle='--', alpha=.65)
        if level == '3':
            ax.text(.5, .05, '0% across all checkpoints and seeds', transform=ax.transAxes,
                    ha='center', va='bottom', color='#555555')
        ax.set_title(LEVEL_LABELS[level])
        ax.set_xlabel('Environment steps (thousands)')
        ax.set_ylim(-.02, 1.02)
        ax.grid(alpha=.25)
    axes[0].set_ylabel('Validation solve rate')
    axes[-1].legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=False)
    fig.suptitle('PPO training: one-shot vs curriculum', y=1.02, fontsize=15)
    fig.tight_layout()
    fig.savefig(ROOT / 'validation-curves.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


def make_stage_plot(test_rows):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), sharey=True)
    colors = {'one_shot': '#526d9b', 'curriculum': '#d28a28',
              'curriculum_witness_potential': '#288b73'}
    positions = np.arange(len(CHECKPOINTS))
    for ax, level in zip(axes, LEVELS):
        width = .23
        for idx, condition in enumerate(CONDITIONS):
            means, lows, highs = [], [], []
            for checkpoint in CHECKPOINTS:
                vals = [float(row['solve_rate']) for row in test_rows
                        if row['condition'] == condition and row['checkpoint'] == checkpoint
                        and row['level'] == level]
                means.append(statistics.mean(vals))
                lows.append(min(vals)); highs.append(max(vals))
            xpos = positions + (idx - 1) * width
            errors = [np.asarray(means) - np.asarray(lows), np.asarray(highs) - np.asarray(means)]
            ax.bar(xpos, means, width, color=colors[condition], label=LABELS[condition],
                   yerr=errors, capsize=2, error_kw={'linewidth': 1})
        if level == '3':
            ax.text(.5, .05, '0% across all checkpoints and seeds', transform=ax.transAxes,
                    ha='center', va='bottom', color='#555555')
        ax.set_title(LEVEL_LABELS[level])
        ax.set_xticks(positions, ['Initial', 'After L1', 'After L2', 'Final'], rotation=20)
        ax.set_ylim(0, 1.0)
        ax.grid(axis='y', alpha=.25)
    axes[0].set_ylabel('Held-out test solve rate')
    axes[-1].legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=False)
    fig.suptitle('Held-out performance at curriculum checkpoints (mean and seed range)', y=1.02, fontsize=15)
    fig.tight_layout()
    fig.savefig(ROOT / 'heldout-stage-comparison.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


def main():
    test_rows = read_csv(ROOT / 'test-summary.csv')
    make_curves()
    make_stage_plot(test_rows)

    lines = [
        '# Curriculum study results', '',
        'This report combines the pre-existing independent scene-progression runs with a new matched comparison of one-shot PPO, staged curriculum PPO, and curriculum PPO with witness-potential shaping.', '',
        '## Existing scene progression', '',
        'These were separately trained models at each scene level, not a transferred curriculum. Values below are the mean best-validation solve rate across five seeds.', '',
        '| Scene level | Mean solve rate | Change from previous level |', '|---|---:|---:|',
    ]
    progression = []
    for stage in sorted(Path('experiments/runs-progression').iterdir()):
        if not stage.is_dir():
            continue
        vals = [float(json.loads(path.read_text())['solve_rate']) for path in stage.glob('seed-*/best.json')]
        if vals:
            progression.append((stage.name, statistics.mean(vals), len(vals)))
    for idx, (name, rate, n) in enumerate(progression):
        delta = '—' if idx == 0 else f'{100 * (rate - progression[idx-1][1]):+.1f} pp'
        lines.append(f'| `{name}` ({n} seeds) | {rate:.1%} | {delta} |')

    lines += ['', 'The largest observed drop in those independent runs is from one box / one mirror to one box / two mirrors. These comparisons suggest increasing task complexity is associated with lower performance, but they do not establish what happens when one policy is progressively trained across those levels.', '',
        '## New matched experiment', '',
        'Each model received 262,144 environment steps over three seeds. One-shot PPO sampled the final task mixture from the start. Curriculum PPO trained on the one-reflection level, then the two-reflection-witness level, then the final mixture. The heuristic condition used the same schedule plus a potential-based reward toward the generated witness; the witness was not part of the observation. All conditions used fresh held-out layout banks and random legal starts.', '',
        '**Important comparability caveat:** every new level used a two-mirror environment and six-dimensional action, including Level 1. Level 1 has a verified one-reflection solution, but the spare mirror is still movable and starts randomly. The curriculum only spends 65,536 steps on Level 1. This is not the original one-mirror task, whose existing runs used one mirror and 131,072 steps. Do not read the new 7–14% easy-level rates as PPO failing the original one-mirror setting.', '',
              '| Condition | Checkpoint | One-reflection test | Two-reflection witness test | Certified two-required test |', '|---|---|---:|---:|---:|']
    stats = {}
    for condition in CONDITIONS:
        for checkpoint in CHECKPOINTS:
            cell = []
            for level in LEVELS:
                vals = [float(r['solve_rate']) for r in test_rows if r['condition'] == condition
                        and r['checkpoint'] == checkpoint and r['level'] == level]
                cell.append((statistics.mean(vals), statistics.pstdev(vals)))
            stats[(condition, checkpoint)] = cell
            formatted = [f'{mean:.1%} ± {sd:.1%}' for mean, sd in cell]
            lines.append(f'| {LABELS[condition]} | {checkpoint} | ' + ' | '.join(formatted) + ' |')

    lines += ['', 'Rates are means across the three training seeds; the ± value is the population standard deviation across seeds. Each seed was evaluated on 64 held-out scenes per level. All three methods solved 0 of 64 certified two-required test scenes for every seed.', '',
              '## What the results say', '',
              '- Within the matched two-mirror experiment, the curriculum improved the final one-reflection-layout test rate over one-shot PPO by 4.7 percentage points, but the two-reflection-witness rate was 1.0 point lower. This is weak evidence of a curriculum benefit, not a decisive win.',
              '- Witness-potential shaping improved final test rates over one-shot PPO by 5.2 points on the one-reflection level and 7.8 points on the two-reflection-witness level. It also exceeded plain curriculum by 0.5 and 8.8 points respectively. These are promising exploratory gains across only three seeds.',
              '- The largest measured drop at a curriculum transition was on the two-reflection-witness test: plain curriculum fell from 16.1% after Level 1 to 8.3% after Level 2, a 7.8-point decline. Witness-potential shaping avoided that intermediate drop, though its final Level 2 rate later fell from 19.3% to 15.6%.',
              '- None of the new conditions solved certified two-required layouts from random starts. The largest performance gap is therefore between witness-based two-reflection scenes and layouts that are proven to require two reflections.',
              '- The new curriculum stage checkpoints show regression after transitions on some tasks. Inspect `validation-curves.png` and `heldout-stage-comparison.png`; do not describe this as monotonic curriculum learning.',
              '- The current heuristic only pulls poses toward one generated witness. It does not teach a legal route from an arbitrary start. The existing barrier study found near-witness training solved about 88% of held-out near-witness starts on average but only about 3.6% of random starts, supporting the interpretation that finding the solution basin is the major gap.', '',
              '## Files', '',
              '- `validation-curves.png`: per-level validation curves, averaged across seeds with min-to-max shading.',
              '- `heldout-stage-comparison.png`: held-out solve rates at initial, stage-boundary, and final checkpoints.',
              '- `test-summary.csv` and `validation.csv` files: episode aggregates and learning checkpoints.',
              '- `manifest.json` and `banks.json`: configurations, definitions, and exact evaluation layouts.', '',
              'Reproduce training with `uv run python experiments/scripts/curriculum_experiment.py --output experiments/runs-curriculum-study-v2 --seeds 0,1,2 --timesteps 262144`. Regenerate this report and plots with `uv run python curriculum_report.py`.', '',
              'These are exploratory results. The three seeds share the same held-out scene banks, and each layout has one random start per evaluation. A stronger follow-up would use more training seeds and either witness-guided action demonstrations or a planner that produces legal paths from random starts.', '']
    (ROOT / 'RESULTS.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
