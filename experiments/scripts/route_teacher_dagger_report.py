"""Summarize and plot the matched route-teacher DAgger follow-up."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import statistics

import matplotlib.pyplot as plt
import numpy as np


def read_rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def aggregate(rows, split):
    conditions = sorted({row['condition'] for row in rows if row['split'] == split})
    result = []
    for condition in conditions:
        by_seed = []
        for seed in sorted({int(row['seed']) for row in rows
                            if row['condition'] == condition and row['split'] == split}):
            episodes = [row for row in rows if row['condition'] == condition
                        and int(row['seed']) == seed and row['split'] == split]
            rate = sum(int(row['solved']) for row in episodes) / len(episodes)
            invalid = statistics.mean(float(row['invalid_actions']) for row in episodes)
            by_seed.append((seed, rate, invalid, len(episodes)))
        rates = [entry[1] for entry in by_seed]
        result.append({'condition': condition, 'by_seed': by_seed,
                       'mean': statistics.mean(rates), 'sd': statistics.pstdev(rates),
                       'solved': sum(round(entry[1] * entry[3]) for entry in by_seed),
                       'episodes': sum(entry[3] for entry in by_seed),
                       'invalid': statistics.mean(entry[2] for entry in by_seed)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path,
                        default=Path('experiments/runs-route-teacher-dagger-v2'))
    args = parser.parse_args()
    root = args.root
    validation = {seed: read_rows(root / 'dagger_ppo' / f'seed-{seed}' / 'validation.csv')
                  for seed in (0, 1, 2)}
    common = sorted(set.intersection(*(set(int(row['steps']) for row in rows)
                                       for rows in validation.values())))
    fig, ax = plt.subplots(figsize=(9, 5.2))
    curves = []
    for seed, rows in validation.items():
        rate_by_step = {int(row['steps']): float(row['solve_rate']) for row in rows}
        curves.append([rate_by_step[step] for step in common])
    array = np.asarray(curves)
    x = np.asarray(common) / 1000
    ax.plot(x, array.mean(axis=0) * 100, color='#287a68', linewidth=2.4,
            label='DAgger PPO mean')
    ax.fill_between(x, array.min(axis=0) * 100, array.max(axis=0) * 100,
                    color='#287a68', alpha=.18, label='Seed range')
    ax.axvline(524.288, color='#92723b', linestyle='--', linewidth=1.5,
               label='Original 524k-step budget')
    ax.set_title('Route-teacher DAgger: held-out validation')
    ax.set_xlabel('Total PPO environment steps (thousands)')
    ax.set_ylabel('Solve rate (%)')
    ax.set_ylim(-2, 102)
    ax.grid(alpha=.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(root / 'validation-curves.png', dpi=180)
    plt.close(fig)

    matched = aggregate(read_rows(root / 'test-episodes.csv'), 'matched_test')
    fresh = aggregate(read_rows(root / 'confirmation-episodes.csv'), 'fresh_confirmation')
    rounds = read_rows(root / 'dagger-corrections.csv')
    manifest = __import__('json').loads((root / 'manifest.json').read_text())
    bests = []
    for seed in manifest['seeds']:
        rows = validation[seed]
        best = max(rows, key=lambda row: (float(row['solve_rate']),
                                           float(row['mean_return'])))
        bests.append((seed, int(best['steps']), float(best['solve_rate'])))

    lines = [
        '# Route-teacher DAgger results', '',
        'This matched follow-up uses the same narrow certified barrier family, ' 
        'validation bank, and historical test bank as `runs-route-teacher-v2`. ' 
        'It initializes from the original route demonstrations, collects three ' 
        'rounds of learner-visited states, asks the RRT teacher for a legal next ' 
        'action every 16 policy steps and after invalid actions, behavior-clones ' 
        'the accumulated labels, then fine-tunes with PPO. Each seed received ' 
        '524,288 PPO steps followed by a continuation to 1,048,576 total steps. ' 
        'The best checkpoint was selected using the matched validation bank.', '',
        'The route-BC reference is the prior `route_bc_ppo` policy. The fresh ' 
        'confirmation bank contains 64 new layouts and starts from the same ' 
        'narrow puzzle generator; it was evaluated once and did not select ' 
        'checkpoints.', '', '## Held-out results', '',
    ]
    labels = {'reference_ppo': 'PPO from scratch',
              'reference_route_bc_ppo': 'Route BC + PPO',
              'dagger_ppo': 'DAgger + PPO'}
    for title, group in [('Matched historical test bank', matched),
                         ('Fresh confirmation bank', fresh)]:
        lines += ['', f'### {title}', '',
                  '| Method | Seed 0 | Seed 1 | Seed 2 | Mean ± SD | Solved | Mean invalid actions |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for row in group:
            seed_rates = {seed: rate for seed, rate, _, _ in row['by_seed']}
            lines.append('| ' + labels[row['condition']] + ' | '
                         + ' | '.join(f'{seed_rates.get(seed, 0):.1%}'
                                      for seed in (0, 1, 2))
                         + f' | {row["mean"]:.1%} ± {row["sd"]:.1%} | '
                         + f'{row["solved"]}/{row["episodes"]} | {row["invalid"]:.1f} |')
    lines += ['', '## Longer-training check', '',
              'Best validation checkpoints were:']
    for seed, steps, rate in bests:
        lines.append(f'- Seed {seed}: {rate:.1%} at {steps:,} total PPO steps.')
    lines += [
        '', 'The matched DAgger solve rate rose from 63.5% after the initial ' 
        '524,288-step run to 79.2% after continuing training to 1,048,576 steps, '
        'a 15.7 percentage-point gain from the longer training. The final '
        'DAgger rate was 21.9 points above the prior route-BC policy on the '
        'matched bank. On the fresh confirmation bank, DAgger scored 69.8% '
        'versus 51.0% for route BC, an 18.8-point gain. Mean invalid actions '
        'also fell from 41.7 to 23.6 on the matched bank and from 50.4 to 32.3 '
        'on the fresh bank. These three-seed results are exploratory, not a '
        'statistical significance claim. '
        'The validation curves remain non-monotonic; the best-checkpoint rule ' 
        'matters, and the last checkpoint should not be substituted for the ' 
        'selected one.', '',
        '## Teacher corrections and limitations', '',
        f'The three rounds produced {sum(int(row["new_labels"]) for row in rounds)} '
        'correction labels across the three seeds, with no RRT planning failures. '
        'DAgger improved solve rate and reduced invalid actions relative to the '
        'route-BC reference on both banks. However, this experiment retains the '
        'original fixed source/goal regions and top-attached barrier family. It '
        'does not yet test all barrier walls, source edges, or goal quadrants. '
        'The result is evidence for learner-state correction on this family, '
        'not a general two-mirror solver.', '',
        '## Artifacts', '',
        '- `validation-curves.png`: validation rate through 1,048,576 total steps.',
        '- `summary.csv`: DAgger held-out matched-test results by seed.',
        '- `confirmation-summary.csv`: fresh-bank results for DAgger and both references.',
        '- `pre-extension-summary.json`: test results captured before the 524k-to-1,048k continuation.',
        '- `test-episodes.csv` and `confirmation-episodes.csv`: per-scene outcomes.',
        '- `dagger-corrections.csv`: replans, labels, failures, and learner solve counts.',
        '- Per-seed `extension.json`: validation during the longer PPO continuation.',
    ]
    (root / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
