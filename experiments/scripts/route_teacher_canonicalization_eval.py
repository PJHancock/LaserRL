"""Evaluate whether geometric canonicalization transfers DAgger across symmetries."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics

import numpy as np
from stable_baselines3 import PPO

from _project import source_path  # noqa: F401
from optics_env import ContinuousOpticsEnv
from optics_experiment import puzzle_from_data, rollout_scenes
from generalized_scene_generator import GeneralizedRequiredTwoSceneGenerator
from route_teacher_symmetry_experiment import transform_poses
from route_teacher_experiment import ENV_CONFIG, write_csv, write_json


def find_canonical_transform(puzzle):
    """Map an orientation variant back to the source-east, top-barrier frame."""
    candidates = []
    for transform_id in range(8):
        candidate = GeneralizedRequiredTwoSceneGenerator._transform(puzzle, transform_id)
        direction = np.asarray([np.cos(candidate.source_angle),
                                np.sin(candidate.source_angle)])
        top_barrier = any(rect[1] <= 1e-8 for rect in candidate.obstacles)
        if np.linalg.norm(direction - np.asarray([1.0, 0.0])) < 1e-7 and top_barrier:
            candidates.append((transform_id, candidate))
    if len(candidates) != 1:
        raise ValueError(f'Expected one canonical symmetry, found {len(candidates)}')
    return candidates[0]


def same_canonical_puzzle(first, second):
    if (not np.allclose(first.source, second.source, atol=1e-8)
            or not np.allclose(first.target, second.target, atol=1e-8)
            or not np.allclose(first.obstacles, second.obstacles, atol=1e-8)
            or not np.isclose(first.target_radius, second.target_radius)
            or not np.isclose(first.mirror_length, second.mirror_length)
            or not np.allclose([np.cos(first.source_angle), np.sin(first.source_angle)],
                               [np.cos(second.source_angle), np.sin(second.source_angle)],
                               atol=1e-8)):
        return False
    first_solution = np.asarray(first.solution, dtype=float)
    second_solution = np.asarray(second.solution, dtype=float)
    angle_difference = ((first_solution[:, 2] - second_solution[:, 2] + np.pi / 2)
                        % np.pi - np.pi / 2)
    return (np.allclose(first_solution[:, :2], second_solution[:, :2], atol=1e-8)
            and np.allclose(angle_difference, 0, atol=1e-8))


def canonicalize_bank(items):
    normalized = []
    transforms = []
    base_fingerprints = {}
    for item in items:
        puzzle = puzzle_from_data(item['puzzle'])
        transform_id, canonical = find_canonical_transform(puzzle)
        pose = transform_poses(item['mirror_poses'], transform_id)
        env = ContinuousOpticsEnv(canonical, **ENV_CONFIG)
        pose = env.validate_poses(pose)
        if env.trace_beam(pose)['solved']:
            raise RuntimeError('Canonicalization changed an unsolved test start into a solved start')
        env.close()
        base_fingerprints.setdefault(item['layout_index'], canonical)
        if not same_canonical_puzzle(base_fingerprints[item['layout_index']], canonical):
            raise RuntimeError('Eight transformed variants did not map to one canonical layout')
        normalized.append({'layout_index': item['layout_index'],
                           'symmetry_id': item['symmetry_id'],
                           'canonical_transform_id': transform_id,
                           'puzzle': canonical.__dict__,
                           'mirror_poses': pose.tolist()})
        transforms.append({'layout_index': item['layout_index'],
                           'symmetry_id': item['symmetry_id'],
                           'canonical_transform_id': transform_id})
    return normalized, transforms


def evaluate(items, model, seed):
    env = ContinuousOpticsEnv(puzzle_from_data(items[0]['puzzle']), **ENV_CONFIG)
    try:
        return rollout_scenes(env, items, model,
                              action_seed=880000 + seed * 1000)[0]
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--symmetry-runs', type=Path,
                        default=Path('experiments/runs-route-teacher-symmetry-v1'))
    parser.add_argument('--dagger-runs', type=Path,
                        default=Path('experiments/runs-route-teacher-dagger-v2'))
    args = parser.parse_args()
    root = args.symmetry_runs
    banks = json.loads((root / 'banks.json').read_text())
    canonical, transforms = canonicalize_bank(banks['test'])
    write_json(root / 'canonicalization-map.json', transforms)
    write_json(root / 'canonicalized-test-bank.json', canonical)

    episodes, summaries = [], []
    for seed in (0, 1, 2):
        model = PPO.load(args.dagger_runs / 'dagger_ppo' / f'seed-{seed}' / 'best.zip',
                         device='cpu')
        rows = evaluate(canonical, model, seed)
        per_sym = {index: [row for row, item in zip(rows, canonical)
                           if item['symmetry_id'] == index] for index in range(8)}
        for index, row in enumerate(rows):
            item = canonical[index]
            episodes.append({'method': 'canonicalized_dagger', 'seed': seed,
                             'layout_index': item['layout_index'],
                             'symmetry_id': item['symmetry_id'],
                             'canonical_transform_id': item['canonical_transform_id'],
                             **row})
        summary = {'method': 'canonicalized_dagger', 'seed': seed,
                   'episodes': len(rows),
                   'solve_rate': float(np.mean([row['solved'] for row in rows])),
                   'mean_invalid_actions': float(np.mean([row['invalid_actions'] for row in rows]))}
        summaries.append(summary)
        for symmetry_id, group in per_sym.items():
            summaries.append({'method': 'canonicalized_by_symmetry', 'seed': seed,
                              'symmetry_id': symmetry_id,
                              'episodes': len(group),
                              'solve_rate': float(np.mean([row['solved'] for row in group])),
                              'mean_invalid_actions': float(np.mean(
                                  [row['invalid_actions'] for row in group]))})
        print(f'Canonicalized DAgger seed={seed} solve={summary["solve_rate"]:.3f}', flush=True)

    write_csv(root / 'canonicalized-test-episodes.csv', episodes)
    fields = list(dict.fromkeys(key for row in summaries for key in row))
    write_csv(root / 'canonicalized-test-summary.csv',
              [{key: row.get(key, '') for key in fields} for row in summaries])
    write_json(root / 'canonicalized-test-summary.json', summaries)

    # Merge raw and canonicalized metrics by seed and symmetry class.
    raw_rows = []
    for seed in (0, 1, 2):
        raw_rows.extend(csv.DictReader((root / f'baseline-test-seed-{seed}.csv').open(newline='')))
    raw_groups = {}
    for seed in (0, 1, 2):
        for symmetry_id in range(8):
            group = [row for row in raw_rows
                     if int(row['seed']) == seed and int(row['symmetry_id']) == symmetry_id]
            raw_groups[(seed, symmetry_id)] = group
    comparisons = []
    for seed in (0, 1, 2):
        for symmetry_id in range(8):
            raw = raw_groups[(seed, symmetry_id)]
            normalized = [row for row in episodes if row['seed'] == seed
                          and row['symmetry_id'] == symmetry_id]
            comparisons.append({
                'seed': seed, 'symmetry_id': symmetry_id,
                'raw_solve_rate': sum(int(row['solved']) for row in raw) / len(raw),
                'canonicalized_solve_rate': sum(int(row['solved']) for row in normalized) / len(normalized),
                'raw_invalid_actions': statistics.mean(int(row['invalid_actions']) for row in raw),
                'canonicalized_invalid_actions': statistics.mean(
                    int(row['invalid_actions']) for row in normalized),
            })
    write_csv(root / 'raw-vs-canonicalized.csv', comparisons)
    print(f'Wrote canonicalization evaluation to {root}', flush=True)


if __name__ == '__main__':
    main()
