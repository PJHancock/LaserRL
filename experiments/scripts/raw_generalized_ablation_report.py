"""Summarize the paired raw-vs-canonicalized generalized-layout ablation."""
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


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-run', type=Path,
                        default=Path('experiments/runs-raw-generalized-dagger-v1'))
    parser.add_argument('--canonical-run', type=Path,
                        default=Path('experiments/runs-canonical-generalized-dagger-v1'))
    args = parser.parse_args()
    raw_root, canonical_root = args.raw_run, args.canonical_run
    raw_rows, canonical_rows = [], []
    per_seed = []
    per_symmetry = []
    for seed in (0, 1, 2):
        raw = read_rows(raw_root / 'raw_generalized_dagger' / f'seed-{seed}' / 'test-episodes.csv')
        canonical = read_rows(canonical_root / 'canonical_dagger_ppo' / f'seed-{seed}' / 'test-episodes.csv')
        raw_rate = 100 * np.mean([int(row['solved']) for row in raw])
        canonical_rate = 100 * np.mean([int(row['solved']) for row in canonical])
        raw_invalid = float(np.mean([int(row['invalid_actions']) for row in raw]))
        canonical_invalid = float(np.mean([int(row['invalid_actions']) for row in canonical]))
        per_seed.append({'seed': seed, 'raw_solve_rate': raw_rate,
                         'canonical_solve_rate': canonical_rate,
                         'raw_invalid_actions': raw_invalid,
                         'canonical_invalid_actions': canonical_invalid,
                         'raw_solved': sum(int(row['solved']) for row in raw),
                         'canonical_solved': sum(int(row['solved']) for row in canonical),
                         'episodes': len(raw)})
        raw_rows.extend([{'condition': 'raw_coordinates', 'seed': seed, **row}
                         for row in raw])
        canonical_rows.extend([{'condition': 'canonicalized', 'seed': seed, **row}
                               for row in canonical])
        for transform in range(8):
            raw_group = [row for index, row in enumerate(raw) if index % 8 == transform]
            canonical_group = [row for index, row in enumerate(canonical) if index % 8 == transform]
            per_symmetry.append({
                'seed': seed, 'symmetry_id': transform,
                'raw_solve_rate': float(np.mean([int(row['solved']) for row in raw_group])),
                'canonical_solve_rate': float(np.mean([int(row['solved']) for row in canonical_group])),
                'raw_mean_invalid_actions': float(np.mean([int(row['invalid_actions']) for row in raw_group])),
                'canonical_mean_invalid_actions': float(np.mean([int(row['invalid_actions']) for row in canonical_group])),
                'episodes_per_condition': len(raw_group),
            })
    write_rows = lambda path, rows: _write_csv(path, rows)
    write_rows(raw_root / 'paired-test-episodes.csv', raw_rows + canonical_rows)
    write_rows(raw_root / 'paired-test-summary.csv', per_seed)
    write_rows(raw_root / 'per-symmetry-summary.csv', per_symmetry)

    raw_rates = [row['raw_solve_rate'] for row in per_seed]
    canonical_rates = [row['canonical_solve_rate'] for row in per_seed]
    raw_invalids = [row['raw_invalid_actions'] for row in per_seed]
    canonical_invalids = [row['canonical_invalid_actions'] for row in per_seed]
    raw_mean, raw_sd = mean_sd(raw_rates)
    canonical_mean, canonical_sd = mean_sd(canonical_rates)

    fig, axis = plt.subplots(figsize=(6.8, 4.5))
    positions = np.array([0, 1])
    means = [raw_mean, canonical_mean]
    deviations = [raw_sd, canonical_sd]
    bars = axis.bar(positions, means, yerr=deviations, capsize=7,
                    color=['#d17b5d', '#53a989'], width=.58)
    for offset, values in zip(positions, (raw_rates, canonical_rates)):
        axis.scatter(np.full(3, offset), values, color='#172234', zorder=4, s=34)
    axis.bar_label(bars, labels=[f'{value:.1f}%' for value in means], padding=6)
    axis.set_xticks(positions, ['Raw coordinates', 'Canonicalized'])
    axis.set_ylabel('Held-out solve rate (%)')
    axis.set_ylim(0, 105)
    axis.grid(axis='y', alpha=.25)
    axis.set_title('Matched randomized layouts and held-out scenes\nmean ± sample SD across three seeds')
    fig.tight_layout()
    fig.savefig(raw_root / 'raw-vs-canonicalized.png', dpi=180, bbox_inches='tight')
    plt.close(fig)

    lines = [
        '# Raw coordinates versus canonicalization', '',
        '## Matched setup', '',
        'Both conditions start from the same narrow-family DAgger checkpoint per seed. '
        'They use the same saved generalized DAgger correction states, the same validation '
        'and held-out banks, the same generalized scene generator, rewards, PPO settings, '
        'and training-step budgets. For the raw arm, each saved canonical correction '
        'state and action is transformed into one balanced random D4 world orientation. '
        'The canonical arm receives the canonical labels directly. During PPO, both '
        'sample fresh randomized certified layouts, legal unsolved mirror starts, and '
        'random board orientations; only the raw arm sees those orientations directly.', '',
        'The held-out bank has 64 independent base layouts, each evaluated under all '
        'eight rotations/reflections (512 scenes per seed). The same bank and starts '
        'are used by both arms. Symmetry copies are paired scenes, not independent layouts. '
        'The raw arm received 524,288 PPO steps in each of its first two phases for all '
        'seeds, plus a third 524,288-step phase for seed 2, matching the canonical run.', '',
        'PPO training used the same randomized generator and seed per arm, but the '
        'realized reset sequences are not necessarily identical step-for-step: the '
        'policies end episodes at different times. The held-out scenes and saved '
        'teacher-correction states/actions are paired exactly.', '',
        '## Held-out results', '',
        '| Seed | Raw solve rate | Canonicalized solve rate | Raw invalid actions | Canonical invalid actions |',
        '|---:|---:|---:|---:|---:|',
    ]
    for row in per_seed:
        lines.append(f'| {row["seed"]} | {row["raw_solve_rate"]:.1f}% '
                     f'({row["raw_solved"]}/{row["episodes"]}) | '
                     f'{row["canonical_solve_rate"]:.1f}% '
                     f'({row["canonical_solved"]}/{row["episodes"]}) | '
                     f'{row["raw_invalid_actions"]:.1f} | '
                     f'{row["canonical_invalid_actions"]:.1f} |')
    lines += [
        f'| Mean ± SD | {raw_mean:.1f}% ± {raw_sd:.1f} pp | '
        f'{canonical_mean:.1f}% ± {canonical_sd:.1f} pp | '
        f'{statistics.mean(raw_invalids):.1f} | '
        f'{statistics.mean(canonical_invalids):.1f} |', '',
        f'Canonicalization improved the mean held-out solve rate by '
        f'{canonical_mean-raw_mean:.1f} percentage points under this matched training '
        'budget. Raw-coordinate solve rate remained near zero in all three seeds, and '
        'the raw policies made far more invalid moves. The result suggests that simply '
        'showing the MLP diverse orientations was not enough for it to learn a reliable '
        'coordinate transformation. The canonicalizer supplies that transformation '
        'directly, leaving the policy to learn mirror placement in one frame.', '',
        'The raw validation-best rates were '
        + ', '.join(f'{max(float(row["solve_rate"]) for row in read_rows(raw_root / "raw_generalized_dagger" / f"seed-{seed}" / "validation.csv"))*100:.1f}%'
                    for seed in (0, 1, 2))
        + ' for seeds 0–2. The raw arm did not show a late upward validation trend; '
        'seed 2 received the full 1.57 million-step matched schedule. This is evidence '
        'against simple short-run underfitting at these settings, though it does not '
        'rule out a raw architecture that is specifically equivariant or much longer training. '
        'All three raw successes occurred on the identity orientation for seed 0; '
        'its other seven orientations and every orientation for seeds 1 and 2 scored zero.', '',
        '## Interpretation and limits', '',
        'This isolates the value of the representation for the current certified layout '
        'family; it does not prove that canonicalization alone solves arbitrary puzzles. '
        'The source/goal relationships and barrier geometry remain generator-constrained. '
        'Only three training seeds and 64 independent test layouts were used.', '',
        '## Artifacts', '',
        '- `raw-vs-canonicalized.png`: matched held-out solve rates.',
        '- `paired-test-summary.csv`: per-seed results.',
        '- `per-symmetry-summary.csv`: solve rate and invalid actions by transform.',
        '- `paired-test-episodes.csv`: all per-scene outcomes for both conditions.',
        '- `progress.csv`: raw arm validation curve and phase budgets.',
        '',
        'The canonical policies and report are in `experiments/runs-canonical-generalized-dagger-v1`.',
    ]
    (raw_root / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    print(f'Wrote paired report to {raw_root}')


def _write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
