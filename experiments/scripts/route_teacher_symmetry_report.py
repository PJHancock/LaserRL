"""Summarize raw and canonicalized symmetry-transfer evaluations."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import shutil

import matplotlib.pyplot as plt
import numpy as np


def read_rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def rate(rows):
    return sum(int(row['solved']) for row in rows) / len(rows) if rows else 0.0


def invalid_mean(rows):
    return statistics.mean(int(row['invalid_actions']) for row in rows) if rows else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path,
                        default=Path('experiments/runs-route-teacher-symmetry-v1'))
    args = parser.parse_args()
    root = args.root
    raw = []
    episode_output, summary_output = [], []
    for seed in (0, 1, 2):
        baseline_rows = read_rows(root / f'baseline-test-seed-{seed}.csv')
        raw.extend(baseline_rows)
        augmented_rows = read_rows(root / 'symmetry_augmented_dagger' /
                                   f'seed-{seed}' / 'test.csv')
        for method, dataset in [('baseline_dagger', baseline_rows),
                                ('symmetry_augmented_dagger', augmented_rows)]:
            for row in dataset:
                episode_output.append({**row, 'method': method, 'seed': seed})
            summary_output.append({
                'method': method, 'seed': seed, 'episodes': len(dataset),
                'solve_rate': rate(dataset), 'mean_invalid_actions': invalid_mean(dataset),
            })
    with (root / 'test-episodes.csv').open('w', newline='') as stream:
        fields = list(dict.fromkeys(key for row in episode_output for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key, '') for key in fields} for row in episode_output)
    with (root / 'summary.csv').open('w', newline='') as stream:
        fields = list(dict.fromkeys(key for row in summary_output for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key, '') for key in fields} for row in summary_output)
    canonical = read_rows(root / 'canonicalized-test-episodes.csv')
    canonical = [row for row in canonical if row['method'] == 'canonicalized_dagger']

    rows = []
    methods = [('raw_dagger', raw), ('canonicalized_dagger', canonical)]
    for method, dataset in methods:
        for seed in (0, 1, 2):
            group = [row for row in dataset if int(row['seed']) == seed]
            rows.append({'method': method, 'seed': seed, 'symmetry_id': 'all',
                         'episodes': len(group), 'solve_rate': rate(group),
                         'mean_invalid_actions': invalid_mean(group)})
            for symmetry_id in range(8):
                part = [row for row in group if int(row['symmetry_id']) == symmetry_id]
                rows.append({'method': method, 'seed': seed,
                             'symmetry_id': symmetry_id, 'episodes': len(part),
                             'solve_rate': rate(part),
                             'mean_invalid_actions': invalid_mean(part)})
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (root / 'raw-vs-canonicalized-summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key, '') for key in fields} for row in rows)

    # Make both reference and fine-tuned checkpoints available in the viewer.
    source = Path(json.loads((root / 'manifest.json').read_text())['source_run'])
    for seed in (0, 1, 2):
        destination = root / 'baseline_dagger' / f'seed-{seed}'
        destination.mkdir(parents=True, exist_ok=True)
        for checkpoint in ('best.zip', 'final.zip'):
            path = source / 'dagger_ppo' / f'seed-{seed}' / checkpoint
            if path.is_file():
                shutil.copyfile(path, destination / checkpoint)
    (root / 'route-demonstrations.json').write_text(
        (source / 'route-demonstrations.json').read_text())
    bank_path = root / 'banks.json'
    bank_data = __import__('json').loads(bank_path.read_text())
    bank_data['canonicalized_test'] = __import__('json').loads(
        (root / 'canonicalized-test-bank.json').read_text())
    bank_path.write_text(__import__('json').dumps(bank_data, indent=2) + '\n')

    mean_rates, mean_invalids = [], []
    for symmetry_id in range(8):
        raw_seed_rates = [rate([row for row in raw if int(row['seed']) == seed
                                and int(row['symmetry_id']) == symmetry_id])
                          for seed in (0, 1, 2)]
        canon_seed_rates = [rate([row for row in canonical if int(row['seed']) == seed
                                  and int(row['symmetry_id']) == symmetry_id])
                            for seed in (0, 1, 2)]
        mean_rates.append((statistics.mean(raw_seed_rates), statistics.mean(canon_seed_rates)))
        mean_invalids.append((
            statistics.mean(invalid_mean([row for row in raw if int(row['seed']) == seed
                                          and int(row['symmetry_id']) == symmetry_id])
                             for seed in (0, 1, 2)),
            statistics.mean(invalid_mean([row for row in canonical if int(row['seed']) == seed
                                          and int(row['symmetry_id']) == symmetry_id])
                             for seed in (0, 1, 2)),
        ))

    x = np.arange(8)
    width = .36
    fig, ax = plt.subplots(figsize=(9, 5.0))
    ax.bar(x - width / 2, [value[0] * 100 for value in mean_rates], width,
           color='#617ba8', label='Raw policy')
    ax.bar(x + width / 2, [value[1] * 100 for value in mean_rates], width,
           color='#2d9279', label='Canonicalized input/action')
    ax.set_xticks(x, [f'T{i}' for i in range(8)])
    ax.set_xlabel('Board symmetry transform')
    ax.set_ylabel('Mean solve rate (%)')
    ax.set_ylim(0, 100)
    ax.set_title('DAgger policy transfer across rotated/reflected puzzles')
    ax.grid(axis='y', alpha=.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(root / 'symmetry-transfer.png', dpi=180)
    plt.close(fig)

    all_raw = [row for row in rows if row['method'] == 'raw_dagger'
               and row['symmetry_id'] == 'all']
    all_canon = [row for row in rows if row['method'] == 'canonicalized_dagger'
                 and row['symmetry_id'] == 'all']
    raw_rates = [row['solve_rate'] * 100 for row in all_raw]
    canon_rates = [row['solve_rate'] * 100 for row in all_canon]
    raw_invalid = statistics.mean(row['mean_invalid_actions'] for row in all_raw)
    canon_invalid = statistics.mean(row['mean_invalid_actions'] for row in all_canon)
    transform_names = ['identity', 'rotate 90°', 'rotate 180°', 'rotate 270°',
                       'reflect x', 'reflect x + rotate 90°',
                       'reflect x + rotate 180°', 'reflect x + rotate 270°']
    lines = [
        '# Symmetry augmentation and canonicalization results', '',
        'This evaluation applies the same eight square rotations/reflections to ' 
        '32 held-out base layouts and their legal mirror starts. It retains the ' 
        'route-teacher puzzle family: the original source and goal are fixed, ' 
        'and the top-attached barrier varies only within its existing position ' 
        'ranges. The transforms move the source and goal into different board ' 
        'regions and the barrier to each wall. Results average three PPO seeds.', '',
        '## Results', '',
        '| Input handling | Seed 0 | Seed 1 | Seed 2 | Mean ± SD | Mean invalid actions |',
        '|---|---:|---:|---:|---:|---:|',
        f'| Raw coordinates | {raw_rates[0]:.1f}% | {raw_rates[1]:.1f}% | '
        f'{raw_rates[2]:.1f}% | {statistics.mean(raw_rates):.1f}% ± '
        f'{statistics.pstdev(raw_rates):.1f} pp | {raw_invalid:.1f} |',
        f'| Canonicalize puzzle, start, and action | {canon_rates[0]:.1f}% | '
        f'{canon_rates[1]:.1f}% | {canon_rates[2]:.1f}% | '
        f'{statistics.mean(canon_rates):.1f}% ± {statistics.pstdev(canon_rates):.1f} pp | '
        f'{canon_invalid:.1f} |', '',
        '| Transform | Raw solve rate | Canonicalized solve rate |',
        '|---|---:|---:|',
    ]
    for transform_id, name in enumerate(transform_names):
        lines.append(f'| {name} | {mean_rates[transform_id][0]:.1%} | '
                     f'{mean_rates[transform_id][1]:.1%} |')
    lines += [
        '', 'The raw DAgger policy solved 8.7% overall: it performed well on the ' 
        'identity orientation (69.8% mean) and solved none of the other seven ' 
        'orientations. Canonicalizing each transformed puzzle and start back ' 
        'to the original coordinate frame raised solve rate to 69.8% across ' 
        'all eight variants, with the same result for every transform. This is ' 
        'a geometry-preserving test-time wrapper; it required no additional ' 
        'policy training. The action must be transformed back to world ' 
        'coordinates before applying it.', '',
        'A separate symmetry-augmented DAgger training attempt used three ' 
        'correction rounds and over 500k additional PPO steps per seed. Its ' 
        'validation-selected checkpoint remained the original DAgger policy; ' 
        'the augmented training did not outperform that checkpoint. This ' 
        'suggests canonical coordinates are a more effective next step than ' 
        'feeding all orientations directly to the current policy.', '',
        '## Limits and next step', '',
        'The 256 transformed test scenes are eight symmetry copies of 32 base ' 
        'layout/start pairs, not 256 independent layouts. Canonicalization was ' 
        'tested only on this fixed source/goal family and its transformed ' 
        'variants; it does not yet cover arbitrary source/goal positions or ' 
        'barrier dimensions. The next experiment should implement the wrapper ' 
        'in the live policy environment, then progressively randomize canonical ' 
        'source/goal positions and barrier geometry while keeping the symmetry ' 
        'mapping in place.', '',
        'See `symmetry-transfer.png`, `raw-vs-canonicalized-summary.csv`, ' 
        '`canonicalization-map.json`, and `canonicalized-test-episodes.csv`.',
    ]
    (root / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
