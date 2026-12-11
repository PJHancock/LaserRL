"""Compare randomly sampled start banks with the original prefix-bank sweep."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import statistics

import matplotlib.pyplot as plt
import numpy as np


def read_json(path):
    return json.loads(Path(path).read_text())


def read_csv(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    root = Path('experiments/runs-single-random-start-banks')
    prefix_root = Path('experiments/runs-single-diversity-expanded')
    prefix = read_json(prefix_root / 'start-pose-diversity-analysis.json')
    random_rows = read_json(root / 'summary.json')
    analysis = {
        'question': 'Does selecting each fixed-size training start bank randomly change the starting-pose diversity trend?',
        'seeds': [0, 1, 2, 3, 4],
        'training_steps': 131072,
        'test_poses_per_seed': 64,
        'bank_sampling': 'For each count and seed, choose that many distinct poses uniformly without replacement from the 128-pose training pool. The selected indices and subset RNG seed are saved with each run.',
        'test_bank': 'The same held-out test poses are used for all conditions.',
        '128_start_note': 'Reuses the previous five-seed 128-start condition because selecting all 128 poses yields the same bank.',
        'conditions': [],
    }
    prefix_by_count = {int(item['start_count']): item for item in prefix['conditions']}

    for count in [1, 4, 16, 64, 128]:
        if count == 128:
            old = prefix_by_count[count]
            analysis['conditions'].append({
                'start_count': count,
                'sampling': 'full bank; reused previous five-seed results',
                'random_bank_test_by_seed': old['ppo_test_by_seed'],
                'random_bank_test_mean': old['ppo_test_mean'],
                'random_bank_test_sd': old['ppo_test_sd'],
                'prefix_test_by_seed': old['ppo_test_by_seed'],
                'prefix_test_mean': old['ppo_test_mean'],
                'prefix_test_sd': old['ppo_test_sd'],
                'difference_by_seed': {seed: 0.0 for seed in old['ppo_test_by_seed']},
                'difference_vs_prefix': 0.0,
                'random_test_mean': old['random_test_mean'],
                'validation_curve': old['validation_curve'],
                'bank_indices_by_seed': {str(seed): list(range(128)) for seed in range(5)},
            })
            continue

        rows = [row for row in random_rows
                if row.get('condition') == str(count) and row.get('split') == 'test']
        rates = {str(int(row['training_seed'])): float(row['solve_rate'])
                 for row in rows if row['policy'] == 'ppo'}
        random_rates = [float(row['solve_rate']) for row in rows if row['policy'] == 'random']
        if sorted(map(int, rates)) != [0, 1, 2, 3, 4]:
            raise ValueError(f'Missing randomized test seeds for {count} starts')

        curves_by_seed = {}
        indices_by_seed = {}
        for seed in range(5):
            run = root / f'starts-{count}' / f'seed-{seed}'
            validation = read_csv(run / 'validation.csv')
            curves_by_seed[seed] = {
                int(row['environment_steps']): float(row['solve_rate'])
                for row in validation
            }
            indices_by_seed[str(seed)] = read_json(run / 'training_bank_indices.json')
        step_grids = {tuple(sorted(points)) for points in curves_by_seed.values()}
        if len(step_grids) != 1:
            raise ValueError(f'Mismatched learning-curve steps for {count} starts')
        curve = []
        for step in next(iter(step_grids)):
            values = [curves_by_seed[seed][step] for seed in range(5)]
            curve.append({'steps': step, 'mean': float(np.mean(values)),
                          'min': float(np.min(values)), 'max': float(np.max(values))})
        old = prefix_by_count[count]
        values = [rates[str(seed)] for seed in range(5)]
        prefix_rates = old['ppo_test_by_seed']
        differences = {str(seed): rates[str(seed)] - prefix_rates[str(seed)]
                       for seed in range(5)}
        analysis['conditions'].append({
            'start_count': count,
            'sampling': 'independent random subset per seed, without replacement',
            'random_bank_test_by_seed': rates,
            'random_bank_test_mean': float(np.mean(values)),
            'random_bank_test_sd': float(statistics.stdev(values)),
            'prefix_test_by_seed': prefix_rates,
            'prefix_test_mean': old['ppo_test_mean'],
            'prefix_test_sd': old['ppo_test_sd'],
            'difference_by_seed': differences,
            'difference_vs_prefix': float(np.mean(values) - old['ppo_test_mean']),
            'random_test_mean': float(np.mean(random_rates)),
            'validation_curve': curve,
            'bank_indices_by_seed': indices_by_seed,
        })

    output_json = root / 'random-start-bank-analysis.json'
    output_json.write_text(json.dumps(analysis, indent=2, allow_nan=False) + '\n')

    colors = ['#5967a8', '#218c92', '#c6812f', '#7958a5', '#c65a49']
    counts = [item['start_count'] for item in analysis['conditions']]
    positions = np.arange(len(counts))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for index, item in enumerate(analysis['conditions']):
        vals = np.asarray(list(item['random_bank_test_by_seed'].values())) * 100
        jitter = np.linspace(-.07, .07, len(vals))
        axes[0].scatter(positions[index] + jitter, vals, color=colors[index], alpha=.75, s=30, zorder=3)
        axes[0].errorbar(positions[index] - .08, item['random_bank_test_mean'] * 100,
                         yerr=item['random_bank_test_sd'] * 100, color=colors[index],
                         marker='o', capsize=4, linewidth=2.5, zorder=4)
        axes[0].scatter(positions[index] + .08, item['prefix_test_mean'] * 100,
                        marker='D', facecolors='none', edgecolors=colors[index], s=55, zorder=5)
        if item['random_test_mean'] is not None:
            axes[0].scatter(positions[index], item['random_test_mean'] * 100,
                            marker='x', s=55, linewidth=2, color='#777777', zorder=5)
    axes[0].set_xticks(positions, [str(count) for count in counts])
    axes[0].set(xlabel='Distinct training start poses', ylabel='Held-out test solve rate (%)',
                title='Random banks (circle) vs prefix banks (diamond)', ylim=(-2, 104))
    axes[0].grid(alpha=.22)

    steps = np.asarray([row['steps'] for row in analysis['conditions'][0]['validation_curve']])
    for index, item in enumerate(analysis['conditions']):
        curve = item['validation_curve']
        means = np.asarray([row['mean'] for row in curve]) * 100
        lows = np.asarray([row['min'] for row in curve]) * 100
        highs = np.asarray([row['max'] for row in curve]) * 100
        axes[1].plot(steps, means, color=colors[index], label=f"{item['start_count']} starts", linewidth=2)
        axes[1].fill_between(steps, lows, highs, color=colors[index], alpha=.10)
    axes[1].set(xlabel='Training environment steps', ylabel='Validation solve rate (%)',
                title='Random-bank learning curves (mean; min–max shaded)', ylim=(-2, 104))
    axes[1].grid(alpha=.22)
    axes[1].legend(frameon=False, ncol=2)
    fig.suptitle('Starting-pose Diversity (Randomly Sampled)', fontsize=15, y=1.02)
    fig.tight_layout()
    output_plot = root / 'random-start-bank-comparison.png'
    fig.savefig(output_plot, dpi=180, bbox_inches='tight')
    plt.close(fig)

    print(output_json)
    print(output_plot)
    for item in analysis['conditions']:
        print(f"{item['start_count']:>3} starts: random bank {item['random_bank_test_mean']*100:.1f}% "
              f"(SD {item['random_bank_test_sd']*100:.1f}), prefix {item['prefix_test_mean']*100:.1f}%")


if __name__ == '__main__':
    main()
