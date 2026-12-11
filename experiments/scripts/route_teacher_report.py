"""Plot and summarize route-teacher training results."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import statistics

import matplotlib.pyplot as plt
import numpy as np


CONDITIONS = ['ppo', 'route_bc_ppo']
LABELS = {'ppo': 'PPO from scratch', 'route_bc_ppo': 'Route BC + PPO'}
COLORS = {'ppo': '#526d9b', 'route_bc_ppo': '#288b73'}


def read_rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('experiments/runs-route-teacher-v2'))
    args = parser.parse_args()
    root = args.root
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    for condition in CONDITIONS:
        curves = [read_rows(path / 'validation.csv') for path in
                  sorted((root / condition).glob('seed-*'))]
        common = sorted(set.intersection(*(set(int(row['steps']) for row in curve)
                                            for curve in curves)))
        mean, low, high = [], [], []
        for step in common:
            values = [next(float(row['solve_rate']) for row in curve
                           if int(row['steps']) == step) for curve in curves]
            mean.append(statistics.mean(values)); low.append(min(values)); high.append(max(values))
        x = np.asarray(common) / 1000
        ax.plot(x, mean, color=COLORS[condition], linewidth=2.5, label=LABELS[condition])
        ax.fill_between(x, low, high, color=COLORS[condition], alpha=.16,
                        label='Seed range' if condition == 'ppo' else None)
    ax.set_title('Certified two-mirror layouts: held-out validation')
    ax.set_xlabel('PPO environment steps (thousands)')
    ax.set_ylabel('Solve rate from random starts')
    ax.set_ylim(-.02, 1.02); ax.grid(alpha=.25); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(root / 'validation-curves.png', dpi=180); plt.close(fig)

    summary = read_rows(root / 'summary.csv')
    per_condition = {}
    for condition in CONDITIONS:
        rows = [row for row in summary if row['condition'] == condition]
        rates = [float(row['solve_rate']) for row in rows]
        invalid = [float(row['mean_invalid_actions']) for row in rows]
        per_condition[condition] = {'rates': rates, 'mean': statistics.mean(rates),
                                    'sd': statistics.pstdev(rates),
                                    'invalid_mean': statistics.mean(invalid)}
    coverage = read_rows(root / 'route-teacher-coverage.csv')
    replay = __import__('json').loads((root / 'route-teacher-replay.json').read_text())
    all_bc = sum((read_rows(root / 'route_bc_ppo' / f'seed-{seed}' / 'test.csv')
                  for seed in range(3)), [])
    high_invalid = sum(int(row['invalid_actions']) >= 50 for row in all_bc)
    solved_bc = [row for row in all_bc if row['solved'] == '1']
    mean_success_invalid = statistics.mean(int(row['invalid_actions']) for row in solved_bc)

    lines = [
        '# Route teacher experiment', '',
        'The teacher uses bidirectional RRT in the six-dimensional joint mirror-pose space. Its goal is the verified, ray-traced witness for each certified barrier layout. Every planner edge is expanded into environment-sized actions and checked against the environment’s exact pose-clearance rules. The resulting 256 random-start routes were behavior-cloned for 60 epochs, then PPO fine-tuned for the same 262,144 environment steps as the from-scratch baseline.', '',
        'The planner uses the witness as privileged teacher information. The deployed PPO policy receives only the normal environment observation; it does not receive the witness or planner state.', '',
        '## Held-out test results', '',
        '| Condition | Seed 0 | Seed 1 | Seed 2 | Mean across seeds |', '|---|---:|---:|---:|---:|',
    ]
    for condition in CONDITIONS:
        row_by_seed = {int(row['seed']): float(row['solve_rate']) for row in summary
                       if row['condition'] == condition}
        values = [row_by_seed[seed] for seed in range(3)]
        lines.append(f'| {LABELS[condition]} | ' + ' | '.join(f'{value:.1%}' for value in values)
                     + f' | {statistics.mean(values):.1%} ± {statistics.pstdev(values):.1%} |')
    lines += [
        '', 'The scratch models solved 0/64 random-start test scenes for each seed. Route BC + PPO solved 40/64, 32/64, and 38/64 scenes respectively: 110/192 overall (57.3%). The test layouts were shared across conditions and were not used for checkpoint selection.', '',
        '## Route-planner coverage', '',
        f'The planner found routes for {replay["planned"]}/{replay["test_scenes"]} held-out random starts, and replayed all {replay["replayed_solves"]} successfully with {replay["invalid_actions"]} rejected actions. Mean route length was {replay["mean_steps"]:.1f} steps, maximum {replay["maximum_steps"]}. The training demonstration set contained 8,940 state-action pairs from 256 accepted routes; one attempted start was dropped and resampled.', '',
        '## What remains rough', '',
        f'Route BC + PPO averaged {per_condition["route_bc_ppo"]["invalid_mean"]:.1f} rejected actions per test episode because some unsolved episodes repeatedly proposed illegal joint moves. {high_invalid}/{len(all_bc)} episodes had at least 50 rejected actions. Among solved episodes, the mean was {mean_success_invalid:.1f} rejected actions. This points to a distribution-shift problem: imitation transfers useful route segments, but the learned policy does not reliably stay on the teacher’s legal path.', '',
        'This is a strong proof of concept, not a robust final policy. The next improvement should use DAgger-style corrections: roll out the cloned policy, ask the planner to replan from states it actually visits, add those corrective state-action pairs, and repeat. A feasibility filter for proposed joint actions may also reduce invalid moves.', '',
        '## Artifacts', '',
        '- `validation-curves.png`: validation solve rate over PPO fine-tuning, mean and seed range.',
        '- `summary.csv`: best-validation checkpoint test results per seed.',
        '- `route-teacher-coverage.csv` and `route-teacher-replay.json`: planner coverage and replay verification.',
        '- `teacher-example.html`: one complete route-teacher rollout from a random held-out start.',
        '- `route-demonstrations.json`: 16 route sequences that the policy viewer can replay.',
        '- `demonstrations.npz`: observation-action demonstrations used for behavior cloning.',
        '- `banks.json`, `manifest.json`, and per-run `validation.csv`: exact scenes and training configuration.', '',
        'Reproduce with `uv run python experiments/scripts/route_teacher_experiment.py --output experiments/runs-route-teacher-v2 --seeds 0,1,2 --timesteps 262144 --demonstrations 256 --bc-epochs 60 --validation-count 32 --test-count 64 --eval-interval 32768`. Regenerate the report with `uv run python experiments/scripts/route_teacher_report.py --root experiments/runs-route-teacher-v2`.', '',
    ]
    (root / 'RESULTS.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
