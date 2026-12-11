"""Combine existing and expanded start-bank sweeps; save a comparison chart."""
from __future__ import annotations

import argparse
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--existing', default='experiments/runs-single')
    parser.add_argument('--expanded', default='experiments/runs-single-diversity-expanded')
    args = parser.parse_args()
    existing, expanded = Path(args.existing), Path(args.expanded)
    old_rows = read_json(existing / 'summary.json')
    new_rows = read_json(expanded / 'summary.json')
    combined_rows = old_rows + new_rows
    counts = [1, 4, 16, 64, 128]
    seeds = [0, 1, 2, 3, 4]
    analysis = {
        'question': 'How does the number of distinct mirror starting poses used for training affect held-out performance?',
        'training_budget_steps': 131072,
        'held_out_test_poses_per_seed': 64,
        'test_bank_note': 'The same 64 test poses are reused across counts and seeds; reported per-seed rates are paired on that bank.',
        'training_bank_sampling': 'Nested prefix subsets of one shared 128-pose bank: each count n uses the first n poses, and all five PPO seeds at that count use the same subset. Seeds vary PPO randomness, not pose-bank composition.',
        'independent_bank_comparison': 'See experiments/runs-single-random-start-banks/random-start-bank-comparison.png for independently sampled pose subsets per seed.',
        'seed_sources': {
            '1,16,128 seeds 0-2': str(existing),
            '1,16,128 seeds 3-4 and all 4,64 seeds': str(expanded),
        },
        'conditions': [],
    }

    for count in counts:
        condition = str(count)
        rate_by_seed = {}
        random_by_seed = {}
        for row in combined_rows:
            if row.get('condition') != condition or row.get('split') != 'test':
                continue
            seed = int(row.get('training_seed', row.get('seed')))
            target = rate_by_seed if row['policy'] == 'ppo' else random_by_seed
            target[seed] = float(row['solve_rate'])
        if sorted(rate_by_seed) != seeds:
            raise ValueError(f'{condition} starts has PPO test seeds {sorted(rate_by_seed)}, expected {seeds}')

        curve_by_seed = {}
        for seed in seeds:
            run = (expanded if (expanded / f'starts-{condition}' / f'seed-{seed}').exists() else existing)
            validation = read_csv(run / f'starts-{condition}' / f'seed-{seed}' / 'validation.csv')
            curve_by_seed[seed] = {
                int(row['environment_steps']): float(row['solve_rate'])
                for row in validation
            }
        step_grids = {tuple(sorted(points)) for points in curve_by_seed.values()}
        if len(step_grids) != 1:
            raise ValueError(f'{condition} starts has mismatched validation checkpoints')
        steps = next(iter(step_grids))
        curve = []
        for step in steps:
            values = [curve_by_seed[seed][step] for seed in seeds]
            curve.append({
                'steps': step,
                'mean': float(np.mean(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values)),
            })
        rates = [rate_by_seed[seed] for seed in seeds]
        random_rates = [random_by_seed[seed] for seed in seeds if seed in random_by_seed]
        analysis['conditions'].append({
            'start_count': count,
            'ppo_test_by_seed': {str(seed): rate_by_seed[seed] for seed in seeds},
            'ppo_test_mean': float(np.mean(rates)),
            'ppo_test_sd': float(statistics.stdev(rates)),
            'ppo_test_min': float(np.min(rates)),
            'ppo_test_max': float(np.max(rates)),
            'random_test_mean': float(np.mean(random_rates)) if random_rates else None,
            'random_test_seed_count': len(random_rates),
            'validation_curve': curve,
        })

    output_json = expanded / 'start-pose-diversity-analysis.json'
    output_json.write_text(json.dumps(analysis, indent=2, allow_nan=False) + '\n')

    colors = ['#5967a8', '#218c92', '#c6812f', '#7958a5', '#c65a49']
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    x = np.arange(len(counts))
    for index, item in enumerate(analysis['conditions']):
        values = np.asarray(list(item['ppo_test_by_seed'].values())) * 100
        jitter = np.linspace(-0.07, 0.07, len(values))
        axes[0].scatter(x[index] + jitter, values, color=colors[index], alpha=.75, s=30, zorder=3)
        axes[0].errorbar(x[index], item['ppo_test_mean'] * 100,
                         yerr=item['ppo_test_sd'] * 100, color=colors[index],
                         marker='o', capsize=4, linewidth=2.5, zorder=4)
        if item['random_test_mean'] is not None:
            axes[0].scatter(x[index], item['random_test_mean'] * 100,
                            marker='x', s=65, linewidth=2, color='#777777', zorder=5)
    axes[0].set_xticks(x, [str(count) for count in counts])
    axes[0].set(xlabel='Distinct training start poses', ylabel='Held-out test solve rate (%)',
                title='Test performance · shared nested-prefix banks', ylim=(-2, 104))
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
                title='Learning curves · same subset across seeds', ylim=(-2, 104))
    axes[1].grid(alpha=.22)
    axes[1].legend(frameon=False, ncol=2)
    fig.suptitle('Starting-pose Diversity (Nested Subsets)', fontsize=15, y=1.02)
    fig.tight_layout(rect=[0, 0, 1, .98])
    output_plot = expanded / 'start-pose-diversity.png'
    fig.savefig(output_plot, dpi=180, bbox_inches='tight')
    plt.close(fig)

    print(output_json)
    print(output_plot)
    for item in analysis['conditions']:
        print(f"{item['start_count']:>3} starts: PPO {item['ppo_test_mean']*100:.1f}% "
              f"(SD {item['ppo_test_sd']*100:.1f}), "
              f"random {item['random_test_mean']*100:.1f}%")


if __name__ == '__main__':
    main()
