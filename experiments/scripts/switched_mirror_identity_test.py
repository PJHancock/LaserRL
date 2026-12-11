"""Paired planner test for fixed versus exchangeable mirror witness identity.

The exact held-out random-start bank from route-teacher-v2 is reused. For every
scene and start, the same RRT planner is asked to reach the saved witness in
its original mirror order and in the swapped order. No policy is trained.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import statistics
import time

import numpy as np

from _project import source_path
from optics_env import ContinuousOpticsEnv
from optics_experiment import puzzle_from_data
from route_teacher_experiment import ENV_CONFIG, edge_states, replay_route, route_to_witness


SOURCE_RUN = Path('experiments/runs-route-teacher-v2')
OUTPUT = Path('experiments/runs-switched-mirror-identity-v1')
PLANNER_MAX_ITERATIONS = 2500
PAIRED_SEED_BASE = 73501


def trace_has_both_mirrors(env, goal):
    trace = env.trace_beam(goal)
    return bool(trace['solved'] and len(trace['hits']) == 2
                and set(trace['hits']) == {0, 1})


def run_condition(env, start, goal, *, seed):
    direct = edge_states(env, start, goal)
    rng = np.random.default_rng(seed)
    began = time.perf_counter()
    route = route_to_witness(env, start, goal=goal, rng=rng,
                             max_iterations=PLANNER_MAX_ITERATIONS)
    elapsed = time.perf_counter() - began
    if route is None:
        return {
            'direct_legal': int(direct is not None),
            'route_found': 0,
            'route_length': '',
            'within_horizon': 0,
            'replay_solved': 0,
            'replay_steps': '',
            'invalid_actions': '',
            'planner_seconds': round(elapsed, 6),
        }
    solved, replay_steps, invalid_actions = replay_route(
        env, start, route, seed=seed + 100000,
    )
    return {
        'direct_legal': int(direct is not None),
        'route_found': 1,
        'route_length': len(route),
        'within_horizon': int(len(route) <= ENV_CONFIG['max_steps']),
        'replay_solved': int(solved),
        'replay_steps': replay_steps,
        'invalid_actions': invalid_actions,
        'planner_seconds': round(elapsed, 6),
    }


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    fixed = {row['episode']: row for row in rows if row['condition'] == 'fixed'}
    switched = {row['episode']: row for row in rows if row['condition'] == 'switched'}
    fixed_rows = list(fixed.values())
    switched_rows = list(switched.values())
    paired = [(int(fixed[index]['route_length']), int(switched[index]['route_length']))
              for index in fixed.keys() & switched.keys()
              if fixed[index]['route_length'] != '' and switched[index]['route_length'] != '']
    differences = [switched_length - fixed_length
                   for fixed_length, switched_length in paired]

    def condition_stats(condition_rows):
        lengths = [int(row['route_length']) for row in condition_rows
                   if row['route_length'] != '']
        return {
            'episodes': len(condition_rows),
            'direct_legal': sum(int(row['direct_legal']) for row in condition_rows),
            'routes_found': sum(int(row['route_found']) for row in condition_rows),
            'within_horizon': sum(int(row['within_horizon']) for row in condition_rows),
            'replay_solved': sum(int(row['replay_solved']) for row in condition_rows),
            'mean_route_length_found': statistics.mean(lengths) if lengths else None,
            'median_route_length_found': statistics.median(lengths) if lengths else None,
        }

    return {
        'paired_episodes': len(fixed),
        'fixed': condition_stats(fixed_rows),
        'switched': condition_stats(switched_rows),
        'paired_route_comparison': {
            'both_found': len(paired),
            'switched_shorter': sum(value < 0 for value in differences),
            'equal_length': sum(value == 0 for value in differences),
            'switched_longer': sum(value > 0 for value in differences),
            'mean_switched_minus_fixed_moves': statistics.mean(differences) if differences else None,
            'median_switched_minus_fixed_moves': statistics.median(differences) if differences else None,
        },
    }


def main():
    if OUTPUT.exists():
        raise FileExistsError(f'Refusing to overwrite existing results: {OUTPUT}')
    banks_path = SOURCE_RUN / 'banks.json'
    manifest_path = SOURCE_RUN / 'manifest.json'
    if not banks_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f'Incomplete source run: {SOURCE_RUN}')

    banks = json.loads(banks_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    scenes = banks['test']['random_start']
    OUTPUT.mkdir(parents=True)
    rows = []
    for index, scene in enumerate(scenes):
        puzzle = puzzle_from_data(scene['puzzle'])
        env = ContinuousOpticsEnv(puzzle, **ENV_CONFIG)
        start = env.validate_poses(scene['mirror_poses'])
        if env.trace_beam(start)['solved']:
            raise RuntimeError(f'Test start {index} is already solved')

        fixed_goal = env.validate_poses(puzzle.solution)
        switched_goal = env.validate_poses(np.asarray(puzzle.solution)[::-1])
        if not trace_has_both_mirrors(env, fixed_goal):
            raise RuntimeError(f'Original witness does not use both mirrors in episode {index}')
        if not trace_has_both_mirrors(env, switched_goal):
            raise RuntimeError(f'Swapped witness does not use both mirrors in episode {index}')

        paired_seed = PAIRED_SEED_BASE + index
        for condition, goal in (('fixed', fixed_goal), ('switched', switched_goal)):
            result = run_condition(env, start, goal, seed=paired_seed)
            rows.append({
                'episode': index,
                'layout_index': scene.get('layout_index', index),
                'condition': condition,
                'paired_seed': paired_seed,
                **result,
            })
        env.close()
        if (index + 1) % 8 == 0 or index + 1 == len(scenes):
            print(f'paired scenes {index + 1}/{len(scenes)}', flush=True)

    write_csv(OUTPUT / 'paired-results.csv', rows)
    result_summary = summarize(rows)
    (OUTPUT / 'summary.json').write_text(json.dumps(result_summary, indent=2) + '\n')
    run_manifest = {
        'format': 'switched-mirror-identity-planner-test-v1',
        'source_run': str(SOURCE_RUN),
        'source_bank_sha256': hashlib.sha256(banks_path.read_bytes()).hexdigest(),
        'source_manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        'episodes': len(scenes),
        'conditions': {
            'fixed': 'RRT to puzzle.solution in original mirror order',
            'switched': 'RRT to the exact same two witness poses with mirror order reversed',
        },
        'paired_design': 'Each condition uses the exact same puzzle, random start, environment config, RRT settings, and per-episode RNG seed.',
        'planner': {
            'algorithm': 'route_teacher_experiment.route_to_witness (bidirectional RRT-Connect)',
            'max_iterations': PLANNER_MAX_ITERATIONS,
            'shortcut_attempts': 200,
            'shortcut_rule': 'accept only collision-free straight joint-pose edges with fewer action states',
            'environment': ENV_CONFIG,
        },
        'paired_seed_base': PAIRED_SEED_BASE,
        'source_test_split': 'route-teacher-v2 held-out random_start bank',
        'policy_training': 'none; planner-only test',
        'source_training_budget_per_seed': manifest.get('training_budget_per_model'),
        'source_route_teacher_conditions': manifest.get('conditions'),
        'source_sha256': {
            name: hashlib.sha256(source_path(name).read_bytes()).hexdigest()
            for name in ['experiments/scripts/route_teacher_experiment.py',
                         'experiments/scripts/switched_mirror_identity_test.py',
                         'src/optics_env.py', 'src/optics_experiment.py']
        },
        'summary': result_summary,
    }
    (OUTPUT / 'manifest.json').write_text(json.dumps(run_manifest, indent=2) + '\n')

    comparison = result_summary['paired_route_comparison']
    mean_difference = comparison['mean_switched_minus_fixed_moves']
    difference_text = ('not available' if mean_difference is None
                       else f'{mean_difference:.2f} moves')
    lines = [
        '# Switched mirror identity: paired RRT test',
        '',
        '## Design',
        '',
        f'This planner-only test reuses all {len(scenes)} held-out random-start scenes from route-teacher-v2. Each exact puzzle and starting mirror pose is planned twice: once to the saved witness in its original mirror order, and once to those same two witness poses in reversed order. Each pair uses the same environment configuration, bidirectional RRT-Connect implementation, iteration limit, shortcut rule, and random seed. No policy was trained.',
        '',
        'Both terminal assignments were ray-traced before planning and required to solve using both distinct mirrors. Every found route was replayed through the environment; routes longer than the 100-step episode horizon are reported separately.',
        '',
        '| Metric | Fixed assignment | Switched assignment |',
        '|---|---:|---:|',
    ]
    for key, label in [
        ('direct_legal', 'Direct legal routes'),
        ('routes_found', 'Routes found'),
        ('within_horizon', 'Routes within 100-step horizon'),
        ('replay_solved', 'Successful route replays'),
        ('mean_route_length_found', 'Mean route length (moves)'),
        ('median_route_length_found', 'Median route length (moves)'),
    ]:
        a, b = result_summary['fixed'][key], result_summary['switched'][key]
        fmt = (lambda value: '—' if value is None else f'{value:.2f}') if 'length' in key else str(a)
        if 'length' in key:
            left, right = fmt(a), fmt(b)
        else:
            left, right = f'{a}/{len(scenes)}', f'{b}/{len(scenes)}'
        lines.append(f'| {label} | {left} | {right} |')
    lines += [
        '',
        f'Among {comparison["both_found"]} pairs where both planners found a route, the switched assignment was shorter in {comparison["switched_shorter"]}, equal in {comparison["equal_length"]}, and longer in {comparison["switched_longer"]}. Mean switched-minus-fixed route length was {difference_text}.',
        '',
        'This isolates goal identity assignment for the route planner on the existing narrow barrier family. It does not test whether a learned policy becomes identity-invariant; that requires a separate policy-training ablation with mirror-permutation augmentation.',
        '',
        '## Files',
        '',
        '- `paired-results.csv`: one row per episode and assignment, including route and replay outcomes.',
        '- `summary.json`: paired aggregate metrics.',
        '- `manifest.json`: source bank hashes and exact planner settings.',
        '',
    ]
    (OUTPUT / 'RESULTS.md').write_text('\n'.join(lines))
    print(json.dumps(result_summary, indent=2))
    print(f'Results: {OUTPUT}')


if __name__ == '__main__':
    main()
