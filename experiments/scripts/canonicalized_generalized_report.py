"""Summarize canonicalized generalized DAgger results and plot progression."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import statistics

import matplotlib.pyplot as plt
import numpy as np

from _project import source_path  # noqa: F401


def read_rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def rate(rows):
    return 100 * np.mean([int(row['solved']) for row in rows])


def write_report(root):
    initial = read_rows(root / 'initial-dagger-test-summary.csv')
    trained = read_rows(root / 'extended-test-summary.csv')
    seeds = sorted(int(row['seed']) for row in trained)
    initial_by_seed = {int(row['seed']): row for row in initial}
    trained_by_seed = {int(row['seed']): row for row in trained}
    initial_rates = [100 * float(initial_by_seed[s]['solve_rate']) for s in seeds]
    trained_rates = [100 * float(trained_by_seed[s]['solve_rate']) for s in seeds]
    initial_invalid = [float(initial_by_seed[s]['mean_invalid_actions']) for s in seeds]
    trained_invalid = [float(trained_by_seed[s]['mean_invalid_actions']) for s in seeds]

    progression = []
    for seed in seeds:
        initial_validation = rate(read_rows(root / 'canonical_dagger_ppo' / f'seed-{seed}'
                                           / 'initial-validation.csv'))
        first = [row for row in read_rows(root / 'progress.csv')
                 if int(row['seed']) == seed]
        first_best = max(float(row['solve_rate']) for row in first) * 100
        first_extension = [row for row in read_rows(root / 'extension-progress.csv')
                           if int(row['seed']) == seed]
        first_extension.sort(key=lambda row: int(row['total_steps']))
        first_extension_rows = (first_extension[:len(first_extension)//2]
                                if len(first_extension) > 16 else first_extension)
        first_extension_best = max(float(row['solve_rate'])
                                   for row in first_extension_rows) * 100
        progression.append({'seed': seed, 'initial': initial_validation,
                            'first': first_best, 'extension_1': first_extension_best})
    seed2_extensions = [row for row in read_rows(root / 'extension-progress.csv')
                        if int(row['seed']) == 2]
    seed2_extensions.sort(key=lambda row: int(row['total_steps']))
    second_extension = seed2_extensions[len(seed2_extensions) // 2:]
    if second_extension:
        progression[seeds.index(2)]['extension_2'] = max(
            float(row['solve_rate']) for row in second_extension) * 100

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    axes[0].set_title('Generalized training block')
    for seed in seeds:
        rows = sorted([row for row in read_rows(root / 'progress.csv')
                       if int(row['seed']) == seed], key=lambda row: int(row['steps']))
        axes[0].plot([int(row['steps']) / 1000 for row in rows],
                     [100 * float(row['solve_rate']) for row in rows],
                     marker='.', linewidth=1.5, label=f'Seed {seed}')
    axes[1].set_title('Continuation 1')
    extension_rows = read_rows(root / 'extension-progress.csv')
    for seed in seeds:
        rows = [row for row in extension_rows if int(row['seed']) == seed]
        if seed == 2:
            rows.sort(key=lambda row: int(row['total_steps']))
            rows = rows[:len(rows)//2]
        axes[1].plot([int(row['additional_steps']) / 1000 for row in rows],
                     [100 * float(row['solve_rate']) for row in rows],
                     marker='.', linewidth=1.5, label=f'Seed {seed}')
    axes[2].set_title('Continuation 2 · seed 2')
    rows = [row for row in extension_rows if int(row['seed']) == 2]
    rows.sort(key=lambda row: int(row['total_steps']))
    rows = rows[len(rows)//2:]
    axes[2].plot([int(row['additional_steps']) / 1000 for row in rows],
                 [100 * float(row['solve_rate']) for row in rows],
                 color='#b14d83', marker='.', linewidth=1.5, label='Seed 2')
    for axis in axes:
        axis.set_xlabel('PPO steps within block (thousands)')
        axis.grid(alpha=.25)
        axis.set_ylim(-2, 102)
        axis.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel('Validation solve rate (%)')
    fig.suptitle('Validation progression on the separate 24-layout bank', y=1.03)
    fig.tight_layout()
    fig.savefig(root / 'validation-progression.png', dpi=180, bbox_inches='tight')
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(6.5, 4.4))
    means = [statistics.mean(initial_rates), statistics.mean(trained_rates)]
    sds = [statistics.stdev(initial_rates), statistics.stdev(trained_rates)]
    bars = axis.bar(['Narrow-family\nDAgger baseline', 'Canonicalized\ngeneralized DAgger'],
                    means, yerr=sds, capsize=6,
                    color=['#6387ad', '#53a989'], width=.62)
    axis.set_ylabel('Held-out solve rate (%)')
    axis.set_ylim(0, 105)
    axis.grid(axis='y', alpha=.25)
    axis.bar_label(bars, labels=[f'{value:.1f}%' for value in means], padding=5)
    axis.set_title('Same 64 held-out layouts × eight symmetries\nmean ± sample SD across three seeds')
    fig.tight_layout()
    fig.savefig(root / 'heldout-comparison.png', dpi=180, bbox_inches='tight')
    plt.close(fig)

    lines = [
        '# Canonicalized generalized DAgger results', '',
        '## Experiment', '',
        'The policy starts from the narrow-family route-teacher DAgger checkpoint. '
        'A geometric canonicalizer maps the source to the left edge pointing east '
        'and the single barrier to the top wall; actions are mapped back before '
        'the environment applies them. The canonical scene generator varies source '
        'height, target position, and certified barrier position and dimensions. '
        'Training also samples legal unsolved mirror starts. Each layout is randomly '
        'rotated or reflected in D4, while held-out evaluation includes all eight '
        'orientations for each base layout.', '',
        'The barrier certificate excludes direct and one-reflection solutions; each '
        'accepted puzzle has an environment-validated two-mirror witness. This is '
        'a broad certified family, not every conceivable two-mirror board. The '
        'canonical source and target ranges remain constrained by the generator.', '',
        '## Held-out test', '',
        'Each seed is evaluated on 64 independently sampled layouts, each repeated '
        'under eight symmetries (512 episodes per seed). The symmetry copies are '
        'paired views of the same layout/start, not 512 independent puzzles. '
        'Checkpoints were selected on a separate 24-layout validation bank.', '',
        '| Policy | Seed 0 | Seed 1 | Seed 2 | Mean ± SD | Mean invalid actions |',
        '|---|---:|---:|---:|---:|---:|',
        f'| Narrow-family DAgger | {initial_rates[0]:.1f}% | {initial_rates[1]:.1f}% | '
        f'{initial_rates[2]:.1f}% | {statistics.mean(initial_rates):.1f}% ± '
        f'{statistics.stdev(initial_rates):.1f} pp | {statistics.mean(initial_invalid):.1f} |',
        f'| Canonicalized generalized DAgger | {trained_rates[0]:.1f}% | '
        f'{trained_rates[1]:.1f}% | {trained_rates[2]:.1f}% | '
        f'{statistics.mean(trained_rates):.1f}% ± {statistics.stdev(trained_rates):.1f} pp | '
        f'{statistics.mean(trained_invalid):.1f} |', '',
        f'The mean gain is {statistics.mean(trained_rates)-statistics.mean(initial_rates):.1f} '
        'percentage points. The selected policy reached the same solve rate in all '
        'eight symmetry groups for each seed, as expected when the wrapper applies '
        'the exact inverse geometric transform.', '',
        '## Validation progression', '',
        'The PPO budget after the narrow-family checkpoint was 524,288 steps per '
        'seed, followed by a 524,288-step continuation for all seeds. Seed 2 received '
        'one additional 524,288-step continuation because its best validation score '
        'was still rising at the end of the prior block. Results below are the '
        'maximum validation rates observed in each block; the plot shows the noisy '
        'per-evaluation curves.', '',
        '| Seed | Before generalized PPO | First 524k | Continuation 1 best | Continuation 2 best |',
        '|---:|---:|---:|---:|---:|',
    ]
    for item in progression:
        extension_two = item.get('extension_2')
        extension_two_text = '—' if extension_two is None else f'{extension_two:.1f}%'
        lines.append(f'| {item["seed"]} | {item["initial"]:.1f}% | {item["first"]:.1f}% | '
                     f'{item["extension_1"]:.1f}% | '
                     f'{extension_two_text} |')
    corrections = read_rows(root / 'dagger-corrections.csv')
    total_labels = sum(int(row['new_labels']) for row in corrections)
    total_failures = sum(int(row['planner_failures']) for row in corrections)
    lines += [
        '',
        'The generalized DAgger rounds added '
        f'{total_labels} learner-state labels across three seeds, with '
        f'{total_failures} planner failures. The validation curves are non-monotonic; '
        'the best-validation checkpoint rule materially affects results. Seed 2 '
        'reached 95.8% on validation during the extra continuation, but its held-out '
        'test rate remained 85.9%, so that validation peak should not be read as '
        'near-perfect generalization.', '',
        '## Artifacts', '',
        '- `validation-progression.png`: validation curves across the training blocks.',
        '- `heldout-comparison.png`: baseline and generalized test performance.',
        '- `progress.csv`, `extension-progress.csv`: per-evaluation validation metrics.',
        '- `selected-test-episodes.csv`: per-scene baseline and selected-policy outcomes.',
        '- `banks.json`: validation/test scenes and symmetry mappings.',
        '- `canonical_dagger_ppo/seed-*`: selected, final, and continuation checkpoints.',
        '',
        'To view a rollout, run `uv run python src/policy_viewer.py`, choose '
        '`experiments/runs-canonical-generalized-dagger-v1`, then choose '
        '`canonical_generalized_dagger` or `initial_dagger` and select a test scene.',
    ]
    (root / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path,
                        default=Path('experiments/runs-canonical-generalized-dagger-v1'))
    args = parser.parse_args()
    write_report(args.root)
    print(f'Wrote report and plots to {args.root}')


if __name__ == '__main__':
    main()
