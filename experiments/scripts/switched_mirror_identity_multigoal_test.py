"""Paired fixed, switched, and permutation-invariant RRT goal test."""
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
from route_teacher_experiment import (
    ENV_CONFIG, Tree, distance, edge_states, partial_steer, replay_route,
    route_to_witness, sample_legal, shortcut_route,
)


SOURCE_RUN = Path('experiments/runs-route-teacher-v2')
OUTPUT = Path('experiments/runs-switched-mirror-identity-v2')
PLANNER_MAX_ITERATIONS = 2500
PAIRED_SEED_BASE = 73501


def route_to_either_witness(env, start, goals, *, rng, max_iterations):
    """RRT-Connect with both label permutations as roots of one goal tree."""
    start = env.validate_poses(start)
    goals = [env.validate_poses(goal) for goal in goals]
    for goal in goals:
        if not env.trace_beam(goal)['solved']:
            raise ValueError('Every candidate goal must be a solving witness')

    direct_routes = [edge_states(env, start, goal) for goal in goals]
    direct_routes = [route for route in direct_routes if route is not None]
    if direct_routes:
        return min(direct_routes, key=len)

    start_tree = Tree(start)
    goal_tree = Tree(goals[0])
    for goal in goals[1:]:
        goal_tree.nodes.append(np.asarray(goal, dtype=float).copy())
        goal_tree.parents.append(-1)

    for _ in range(max_iterations):
        target = goals[int(rng.integers(len(goals)))] if rng.random() < .15 else sample_legal(env, rng)
        start_index = start_tree.nearest(target)
        extension = partial_steer(env, start_tree.nodes[start_index], target)
        if not extension:
            continue
        meeting = extension[-1]
        start_index = start_tree.add(meeting, start_index)

        goal_index = goal_tree.nearest(meeting)
        current_index = goal_index
        reached = distance(goal_tree.nodes[current_index], meeting) < 1e-7
        for _ in range(100):
            if reached:
                break
            link = partial_steer(env, goal_tree.nodes[current_index], meeting)
            if not link:
                break
            current_index = goal_tree.add(link[-1], current_index)
            reached = distance(goal_tree.nodes[current_index], meeting) < 1e-7
        if not reached:
            continue

        left = start_tree.path(start_index)
        right = list(reversed(goal_tree.path(current_index)))
        coarse = left + right[1:]
        route = []
        for a, b in zip(coarse[:-1], coarse[1:]):
            segment = edge_states(env, a, b)
            if segment is None:
                route = []
                break
            route.extend(segment)
        if route and any(np.allclose(route[-1], goal, atol=1e-7) for goal in goals):
            return shortcut_route(env, start, route, rng)
    return None


def trace_uses_both(env, goal):
    trace = env.trace_beam(goal)
    return bool(trace['solved'] and len(trace['hits']) == 2
                and set(trace['hits']) == {0, 1})


def plan_and_replay(env, start, goal, *, seed, multi_goal=False):
    began = time.perf_counter()
    if multi_goal:
        route = route_to_either_witness(
            env, start, goal, rng=np.random.default_rng(seed),
            max_iterations=PLANNER_MAX_ITERATIONS,
        )
        direct_legal = any(edge_states(env, start, candidate) is not None for candidate in goal)
    else:
        direct_legal = edge_states(env, start, goal) is not None
        route = route_to_witness(
            env, start, goal=goal, rng=np.random.default_rng(seed),
            max_iterations=PLANNER_MAX_ITERATIONS,
        )
    elapsed = time.perf_counter() - began
    if route is None:
        return {'direct_legal': int(direct_legal), 'route_found': 0,
                'route_length': '', 'within_horizon': 0, 'replay_solved': 0,
                'replay_steps': '', 'invalid_actions': '',
                'planner_seconds': round(elapsed, 6), 'goal_order': ''}
    solved, replay_steps, invalid_actions = replay_route(
        env, start, route, seed=seed + 100000,
    )
    return {
        'direct_legal': int(direct_legal),
        'route_found': 1,
        'route_length': len(route),
        'within_horizon': int(len(route) <= ENV_CONFIG['max_steps']),
        'replay_solved': int(solved),
        'replay_steps': replay_steps,
        'invalid_actions': invalid_actions,
        'planner_seconds': round(elapsed, 6),
        'goal_order': ('switched' if np.allclose(route[-1], goal[1], atol=1e-7)
                       else 'fixed') if multi_goal and route else '',
    }


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, scene_count):
    conditions = {name: [row for row in rows if row['condition'] == name]
                  for name in ('fixed', 'switched', 'flexible')}

    def stats(condition_rows):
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

    by_condition = {name: {row['episode']: row for row in condition_rows}
                    for name, condition_rows in conditions.items()}

    def paired(a, b):
        pairs = [(int(by_condition[a][i]['route_length']), int(by_condition[b][i]['route_length']))
                 for i in range(scene_count)
                 if by_condition[a][i]['route_length'] != ''
                 and by_condition[b][i]['route_length'] != '']
        diffs = [right-left for left, right in pairs]
        return {
            'both_found': len(pairs),
            'b_shorter': sum(value < 0 for value in diffs),
            'equal': sum(value == 0 for value in diffs),
            'b_longer': sum(value > 0 for value in diffs),
            'mean_b_minus_a_moves': statistics.mean(diffs) if diffs else None,
            'median_b_minus_a_moves': statistics.median(diffs) if diffs else None,
        }

    return {
        **{name: stats(condition_rows) for name, condition_rows in conditions.items()},
        'paired_comparisons': {
            'switched_vs_fixed': paired('fixed', 'switched'),
            'flexible_vs_fixed': paired('fixed', 'flexible'),
            'flexible_vs_switched': paired('switched', 'flexible'),
        },
        'flexible_goal_orders': {
            order: sum(row['goal_order'] == order for row in conditions['flexible'])
            for order in ('fixed', 'switched')
        },
    }


def main():
    if OUTPUT.exists():
        raise FileExistsError(f'Refusing to overwrite existing results: {OUTPUT}')
    banks_path = SOURCE_RUN / 'banks.json'
    manifest_path = SOURCE_RUN / 'manifest.json'
    banks = json.loads(banks_path.read_text())
    source_manifest = json.loads(manifest_path.read_text())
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
        if not trace_uses_both(env, fixed_goal) or not trace_uses_both(env, switched_goal):
            raise RuntimeError(f'Witness permutation failed two-mirror certification in scene {index}')

        paired_seed = PAIRED_SEED_BASE + index
        goal_sets = (
            ('fixed', fixed_goal, False),
            ('switched', switched_goal, False),
            ('flexible', [fixed_goal, switched_goal], True),
        )
        for condition, goals, multi_goal in goal_sets:
            result = plan_and_replay(env, start, goals, seed=paired_seed,
                                     multi_goal=multi_goal)
            if not multi_goal:
                result['goal_order'] = condition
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
    result_summary = summarize(rows, len(scenes))
    (OUTPUT / 'summary.json').write_text(json.dumps(result_summary, indent=2) + '\n')
    run_manifest = {
        'format': 'switched-mirror-identity-multigoal-test-v1',
        'source_run': str(SOURCE_RUN),
        'source_bank_sha256': hashlib.sha256(banks_path.read_bytes()).hexdigest(),
        'source_manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        'episodes': len(scenes),
        'conditions': {
            'fixed': 'single-goal RRT to saved witness in original mirror order',
            'switched': 'single-goal RRT to the same witness poses in reversed order',
            'flexible': 'one multi-root RRT goal tree containing both witness permutations',
        },
        'paired_design': 'Each condition uses the exact same puzzle, random start, environment config, RRT iteration limit, shortcut rule, and per-episode RNG seed.',
        'planner': {
            'algorithm': 'bidirectional RRT-Connect with 15% goal bias',
            'max_iterations': PLANNER_MAX_ITERATIONS,
            'shortcut_attempts': 200,
            'environment': ENV_CONFIG,
        },
        'paired_seed_base': PAIRED_SEED_BASE,
        'source_test_split': 'route-teacher-v2 held-out random_start bank',
        'policy_training': 'none; planner-only test',
        'source_training_budget_per_seed': source_manifest.get('training_budget_per_model'),
        'source_sha256': {
            name: hashlib.sha256(source_path(name).read_bytes()).hexdigest()
            for name in ['experiments/scripts/route_teacher_experiment.py',
                         'experiments/scripts/switched_mirror_identity_multigoal_test.py',
                         'src/optics_env.py', 'src/optics_experiment.py']
        },
        'summary': result_summary,
    }
    (OUTPUT / 'manifest.json').write_text(json.dumps(run_manifest, indent=2) + '\n')

    def fmt(value):
        return '—' if value is None else f'{value:.2f}'

    lines = [
        '# Switched mirror identity: paired multi-goal RRT test',
        '',
        '## Design',
        '',
        f'This planner-only test reuses all {len(scenes)} held-out random-start scenes from route-teacher-v2. Each exact puzzle and start is planned three ways: fixed witness order, forced-switched witness order, and one multi-root goal tree containing both permutations. The same environment settings, 2,500 RRT iteration limit, 200 shortcut attempts, and per-scene random seed are used in each condition. No policy was trained.',
        '',
        'Both witness permutations were ray-traced before planning and required to solve using both mirrors. Every found route was replayed through the environment.',
        '',
        '| Metric | Fixed | Switched | Either assignment |',
        '|---|---:|---:|---:|',
    ]
    for key, label in [('direct_legal', 'Direct legal routes'),
                       ('routes_found', 'Routes found'),
                       ('within_horizon', 'Routes within 100-step horizon'),
                       ('replay_solved', 'Successful route replays')]:
        vals = [result_summary[c][key] for c in ('fixed', 'switched', 'flexible')]
        lines.append(f'| {label} | ' + ' | '.join(f'{v}/{len(scenes)}' for v in vals) + ' |')
    vals = [result_summary[c]['mean_route_length_found'] for c in ('fixed', 'switched', 'flexible')]
    lines.append('| Mean route length (moves) | ' + ' | '.join(fmt(v) for v in vals) + ' |')
    vals = [result_summary[c]['median_route_length_found'] for c in ('fixed', 'switched', 'flexible')]
    lines.append('| Median route length (moves) | ' + ' | '.join(fmt(v) for v in vals) + ' |')
    flex_pair = result_summary['paired_comparisons']['flexible_vs_fixed']
    forced_pair = result_summary['paired_comparisons']['switched_vs_fixed']
    lines += [
        '',
        f'Forcing the swapped assignment alone was shorter in {forced_pair["b_shorter"]} paired scenes and longer in {forced_pair["b_longer"]}. The flexible multi-goal planner chose the swapped witness in {result_summary["flexible_goal_orders"]["switched"]} scenes and the original witness in {result_summary["flexible_goal_orders"]["fixed"]}. Against fixed order, flexible was shorter in {flex_pair["b_shorter"]}, equal in {flex_pair["equal"]}, and longer in {flex_pair["b_longer"]}; mean paired change was {fmt(flex_pair["mean_b_minus_a_moves"])} moves.',
        '',
        'The multi-goal condition uses one goal tree with both witness assignments as roots and the same RRT iteration budget; it does not run two full searches and pick the better result. This isolates the planner-level benefit of an unordered witness. It does not test whether a learned policy becomes invariant to mirror identity.',
        '',
        '## Files',
        '',
        '- `paired-results.csv`: one row per scene and condition.',
        '- `summary.json`: aggregate and paired metrics.',
        '- `manifest.json`: source bank hashes and planner settings.',
        '',
    ]
    (OUTPUT / 'RESULTS.md').write_text('\n'.join(lines))
    print(json.dumps(result_summary, indent=2))
    print(f'Results: {OUTPUT}')


if __name__ == '__main__':
    main()
