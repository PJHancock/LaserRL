"""Fine-tune route-teacher DAgger policies with board-symmetry augmentation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from _project import source_path
from optics_env import ContinuousOpticsEnv
from optics_experiment import puzzle_from_data, rollout_scenes
from generalized_scene_generator import GeneralizedRequiredTwoSceneGenerator
from route_teacher_experiment import (
    ENV_CONFIG, PPO_CONFIG, action_to, behavior_clone, route_to_witness,
    sample_legal, scene, write_csv, write_json,
)


def transform_point(value, transform_id):
    x, y = map(float, value)
    if transform_id >= 4:
        x = 1.0 - x
    for _ in range(transform_id % 4):
        x, y = 1.0 - y, x
    return np.asarray([x, y], dtype=float)


def transform_vector(value, transform_id):
    x, y = map(float, value)
    if transform_id >= 4:
        x = -x
    for _ in range(transform_id % 4):
        x, y = -y, x
    return np.asarray([x, y], dtype=float)


def transform_poses(poses, transform_id):
    transformed = np.asarray(poses, dtype=float).copy()
    for index, pose in enumerate(poses):
        xy = transform_point(pose[:2], transform_id)
        tangent = transform_vector((np.cos(pose[2]), np.sin(pose[2])), transform_id)
        transformed[index] = (xy[0], xy[1], np.arctan2(tangent[1], tangent[0]) % np.pi)
    return transformed


def transformed_scene(rng, transform_id=None):
    base = scene(rng)
    transform_id = int(rng.integers(8)) if transform_id is None else int(transform_id)
    puzzle = GeneralizedRequiredTwoSceneGenerator._transform(base, transform_id)
    return puzzle, transform_id


def make_bank(layout_seed, start_seed, layout_count):
    layout_rng, start_rng = np.random.default_rng(layout_seed), np.random.default_rng(start_seed)
    items = []
    for layout_index in range(layout_count):
        puzzle = scene(layout_rng)
        env = ContinuousOpticsEnv(puzzle, **ENV_CONFIG)
        start = sample_legal(env, start_rng)
        for transform_id in range(8):
            transformed_puzzle = GeneralizedRequiredTwoSceneGenerator._transform(
                puzzle, transform_id)
            transformed_start = transform_poses(start, transform_id)
            check_env = ContinuousOpticsEnv(transformed_puzzle, **ENV_CONFIG)
            transformed_start = check_env.validate_poses(transformed_start)
            if check_env.trace_beam(transformed_start)['solved']:
                raise RuntimeError('Symmetry augmentation changed an unsolved start into a solved one')
            items.append({'layout_index': layout_index, 'symmetry_id': transform_id,
                          'puzzle': transformed_puzzle.__dict__,
                          'mirror_poses': transformed_start.tolist()})
            check_env.close()
        env.close()
    return items


class SymmetryBarrierEnv(ContinuousOpticsEnv):
    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        puzzle, _ = transformed_scene(self.np_random)
        return super().reset(seed=int(self.np_random.integers(2**32 - 1)),
                             options={'puzzle': puzzle})


def evaluate(scenes, model, seed):
    env = ContinuousOpticsEnv(puzzle_from_data(scenes[0]['puzzle']), **ENV_CONFIG)
    try:
        return rollout_scenes(env, scenes, model, action_seed=880000 + seed * 1000)[0]
    finally:
        env.close()


def metrics(rows):
    return {'episodes': len(rows),
            'solve_rate': float(np.mean([row['solved'] for row in rows])),
            'mean_invalid_actions': float(np.mean([row['invalid_actions'] for row in rows])),
            'mean_episode_steps': float(np.mean([row['steps'] for row in rows])),
            'mean_solve_steps': (float(np.mean([row['solve_steps'] for row in rows
                                                 if row['solved']]))
                                 if any(row['solved'] for row in rows) else None)}


def write_episode_rows(path, rows, seed, method):
    output = []
    for index, row in enumerate(rows):
        output.append({'method': method, 'seed': seed,
                       'layout_index': index // 8, 'symmetry_id': index % 8, **row})
    write_csv(path, output)
    return output


def collect_corrections(model, *, seed, episodes, stride, round_index):
    rng = np.random.default_rng(seed)
    observations, actions = [], []
    stats = {'round': round_index, 'episodes': episodes, 'replan_attempts': 0,
             'planned_labels': 0, 'planner_failures': 0,
             'learner_invalid_actions': 0, 'episode_solves': 0}
    for episode in range(episodes):
        puzzle, _ = transformed_scene(rng)
        env = ContinuousOpticsEnv(puzzle, **ENV_CONFIG)
        start = sample_legal(env, rng)
        obs, _ = env.reset(seed=int(rng.integers(2**32 - 1)),
                           options={'puzzle': puzzle, 'mirror_poses': start})
        already_labeled = False
        for step in range(ENV_CONFIG['max_steps']):
            should_label = step % stride == 0
            if should_label:
                stats['replan_attempts'] += 1
                route = route_to_witness(env, env.mirror_poses, rng=rng)
                already_labeled = False
                if route:
                    observations.append(obs.copy())
                    actions.append(action_to(env.mirror_poses, route[0]))
                    stats['planned_labels'] += 1
                    already_labeled = True
                else:
                    stats['planner_failures'] += 1
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            if not info['action_valid']:
                stats['learner_invalid_actions'] += 1
                if not already_labeled:
                    stats['replan_attempts'] += 1
                    route = route_to_witness(env, env.mirror_poses, rng=rng)
                    if route:
                        observations.append(obs.copy())
                        actions.append(action_to(env.mirror_poses, route[0]))
                        stats['planned_labels'] += 1
                    else:
                        stats['planner_failures'] += 1
            if info['solved']:
                stats['episode_solves'] += 1
            if terminated or truncated:
                break
        env.close()
        if (episode + 1) % 4 == 0:
            print(f'Symmetry DAgger round={round_index} episode={episode + 1}/{episodes} '
                  f'labels={stats["planned_labels"]}', flush=True)
    return np.asarray(observations, dtype=np.float32), np.asarray(actions, dtype=np.float32), stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path,
                        default=Path('experiments/runs-route-teacher-dagger-v2'))
    parser.add_argument('--output', type=Path,
                        default=Path('experiments/runs-route-teacher-symmetry-v1'))
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--additional-steps', type=int, default=524288)
    parser.add_argument('--dagger-rounds', type=int, default=3)
    parser.add_argument('--episodes-per-round', type=int, default=16)
    parser.add_argument('--label-stride', type=int, default=16)
    parser.add_argument('--correction-epochs', type=int, default=15)
    parser.add_argument('--eval-interval', type=int, default=32768)
    parser.add_argument('--validation-layouts', type=int, default=16)
    parser.add_argument('--test-layouts', type=int, default=32)
    args = parser.parse_args()
    seeds = [int(item) for item in args.seeds.split(',')]
    if (not seeds or len(set(seeds)) != len(seeds) or args.additional_steps < 1024
            or args.additional_steps % 1024 or min(args.dagger_rounds,
            args.episodes_per_round, args.label_stride, args.correction_epochs,
            args.validation_layouts, args.test_layouts) < 1):
        parser.error('Use unique seeds, positive layout/DAgger counts, and steps divisible by 1024')
    source = args.source_run
    args.output.mkdir(parents=True, exist_ok=False)
    root = args.output

    validation = make_bank(99101, 99201, args.validation_layouts)
    test = make_bank(99301, 99401, args.test_layouts)
    write_json(root / 'banks.json', {'validation': validation, 'test': test})
    manifest = {
        'format': 'route-teacher-symmetry-v1',
        'task': 'same two-mirror barrier family across all eight square symmetries',
        'source_run': str(source),
        'conditions': {'baseline_dagger': 'saved 1,048,576-step DAgger policy without symmetry training',
                       'symmetry_augmented_dagger': 'continued DAgger training on random rotations/reflections with planner corrections'},
        'transforms': ['identity', 'rotate-90', 'rotate-180', 'rotate-270',
                       'reflect-x', 'reflect-x-rotate-90', 'reflect-x-rotate-180',
                       'reflect-x-rotate-270'],
        'training_budget_additional_per_seed': args.additional_steps,
        'seeds': seeds, 'dagger_rounds': args.dagger_rounds,
        'episodes_per_round': args.episodes_per_round,
        'label_stride': args.label_stride,
        'correction_epochs_per_round': args.correction_epochs,
        'validation_layouts': args.validation_layouts,
        'test_layouts': args.test_layouts,
        'scene_family': 'fixed source/goal regions; barrier x/bottom vary; all puzzle components transformed together; random legal unsolved mirror start per base layout shared across symmetries',
        'environment': ENV_CONFIG, 'ppo': PPO_CONFIG,
        'source_sha256': {name: hashlib.sha256(source_path(name).read_bytes()).hexdigest()
                          for name in ['experiments/scripts/route_teacher_symmetry_experiment.py',
                                       'experiments/scripts/route_teacher_experiment.py',
                                       'experiments/scripts/required_two_mirror_test.py',
                                       'src/optics_env.py', 'src/optics_experiment.py']},
        'software': {name: importlib.metadata.version(name) for name in
                     ['numpy', 'gymnasium', 'stable-baselines3', 'torch']},
        'checkpoint_selection': 'Best validation solve rate, then return, across initial DAgger checkpoint and continued training; test scenes do not select checkpoints.',
    }
    write_json(root / 'manifest.json', manifest)

    summary_rows, validation_rows, test_episode_rows = [], [], []
    baseline_validation_rows = []
    for seed in seeds:
        source_model_path = source / 'dagger_ppo' / f'seed-{seed}' / 'best.zip'
        baseline = PPO.load(source_model_path, device='cpu')
        baseline_validation = evaluate(validation, baseline, seed)
        baseline_test = evaluate(test, baseline, seed)
        write_episode_rows(root / f'baseline-validation-seed-{seed}.csv',
                           baseline_validation, seed, 'baseline_dagger')
        base_rows = write_episode_rows(root / f'baseline-test-seed-{seed}.csv', baseline_test, seed,
                                       'baseline_dagger')
        baseline_validation_rows.extend(
            {'method': 'baseline_dagger', 'seed': seed,
             'layout_index': index // 8, 'symmetry_id': index % 8, **row}
            for index, row in enumerate(baseline_validation))
        test_episode_rows.extend(base_rows)

        run = root / 'symmetry_augmented_dagger' / f'seed-{seed}'
        run.mkdir(parents=True)
        train_env = Monitor(SymmetryBarrierEnv(scene(np.random.default_rng(seed + 10)),
                                              **ENV_CONFIG),
                            str(run / 'training.monitor.csv'),
                            info_keywords=('solved', 'miss_distance'))
        model = PPO.load(source_model_path, env=train_env, device='cpu')
        baseline_stats = metrics(baseline_validation)
        baseline_score = (baseline_stats['solve_rate'], float(np.mean(
            [row['return'] for row in baseline_validation])))
        baseline.save(run / 'best')
        aggregate = np.load(Path('experiments/runs-route-teacher-v2/demonstrations.npz'))
        observations = [aggregate['observations']]
        actions = [aggregate['actions']]
        for round_index in range(1, args.dagger_rounds + 1):
            data_path = source / 'dagger_ppo' / f'seed-{seed}' / f'dagger-round-{round_index}' / 'corrections.npz'
            data = np.load(data_path)
            observations.append(data['observations'])
            actions.append(data['actions'])
        obs_data = np.concatenate(observations, axis=0)
        action_data = np.concatenate(actions, axis=0)
        loss_initial = behavior_clone(model, obs_data, action_data, 15,
                                      PPO_CONFIG['batch_size'], seed)
        write_csv(run / 'initial-augmented-bc.csv',
                  [{'epoch': index + 1, 'mse': loss}
                   for index, loss in enumerate(loss_initial)])

        correction_rows = []
        for round_index in range(args.dagger_rounds):
            corr_obs, corr_actions, stats = collect_corrections(
                model, seed=99500 + seed * 100 + round_index,
                episodes=args.episodes_per_round, stride=args.label_stride,
                round_index=round_index + 1)
            folder = run / f'dagger-round-{round_index + 1}'
            folder.mkdir()
            np.savez_compressed(folder / 'corrections.npz',
                                observations=corr_obs, actions=corr_actions)
            obs_data = np.concatenate((obs_data, corr_obs), axis=0)
            action_data = np.concatenate((action_data, corr_actions), axis=0)
            stats['new_labels'] = int(len(corr_obs))
            stats['aggregate_labels'] = int(len(obs_data))
            correction_rows.append(stats)
            if len(corr_obs):
                losses = behavior_clone(model, obs_data, action_data,
                                        args.correction_epochs,
                                        PPO_CONFIG['batch_size'], seed + round_index + 1)
                write_csv(folder / 'behavior-cloning.csv',
                          [{'epoch': index + 1, 'mse': loss}
                           for index, loss in enumerate(losses)])
        write_csv(run / 'dagger-rounds.csv', correction_rows)

        initial_aug_validation = evaluate(validation, model, seed)
        initial_stats = metrics(initial_aug_validation)
        initial_score = (initial_stats['solve_rate'], float(np.mean(
            [row['return'] for row in initial_aug_validation])))
        best_score = max(baseline_score, initial_score)
        if initial_score > baseline_score:
            model.save(run / 'best')
        write_episode_rows(run / 'initial-validation.csv', initial_aug_validation,
                           seed, 'symmetry_augmented_dagger')

        class Validation(BaseCallback):
            def __init__(self):
                super().__init__()
                self.best = best_score
                self.last = int(model.num_timesteps)
                self.rows = []

            def evaluate_now(self):
                result = evaluate(validation, self.model, seed)
                summary = metrics(result)
                self.rows.append({'steps': self.num_timesteps, **summary})
                validation_rows.extend({'method': 'symmetry_augmented_dagger',
                                        'seed': seed, 'steps': self.num_timesteps,
                                        'symmetry_id': index % 8, **row}
                                       for index, row in enumerate(result))
                score = (summary['solve_rate'], float(np.mean(
                    [row['return'] for row in result])))
                if score > self.best:
                    self.best = score
                    self.model.save(run / 'best')
                print(f'Symmetry DAgger seed={seed} total_steps={self.num_timesteps} '
                      f'validation={summary["solve_rate"]:.3f}', flush=True)

            def _on_training_start(self):
                self.last = self.num_timesteps

            def _on_step(self):
                if self.num_timesteps - self.last >= args.eval_interval:
                    self.evaluate_now()
                    self.last = self.num_timesteps
                return True

            def _on_training_end(self):
                self.evaluate_now()

        started = time.perf_counter()
        initial_steps = int(model.num_timesteps)
        callback = Validation()
        model.learn(total_timesteps=args.additional_steps, callback=callback,
                    reset_num_timesteps=False)
        model.save(run / 'final')
        write_csv(run / 'validation.csv',
                  [{'steps': initial_steps, **baseline_stats},
                   {'steps': initial_steps, **initial_stats}] + callback.rows)
        selected = PPO.load(run / 'best.zip', device='cpu')
        augmented_test = evaluate(test, selected, seed)
        write_episode_rows(run / 'test.csv', augmented_test, seed,
                           'symmetry_augmented_dagger')
        test_episode_rows.extend({'method': 'symmetry_augmented_dagger', 'seed': seed,
                                  'layout_index': index // 8,
                                  'symmetry_id': index % 8, **row}
                                 for index, row in enumerate(augmented_test))
        summary_rows.append({'method': 'baseline_dagger', 'seed': seed,
                             **metrics(baseline_test)})
        summary_rows.append({'method': 'symmetry_augmented_dagger', 'seed': seed,
                             **metrics(augmented_test),
                             'initial_validation_rate': initial_stats['solve_rate'],
                             'initial_steps': initial_steps,
                             'additional_steps': args.additional_steps,
                             'seconds': time.perf_counter() - started,
                             'correction_labels': sum(row['new_labels'] for row in correction_rows)})
        train_env.close()
        print(f'Finished symmetry DAgger seed={seed}', flush=True)

    summary_fields = list(dict.fromkeys(key for row in summary_rows for key in row))
    write_csv(root / 'summary.csv',
              [{key: row.get(key, '') for key in summary_fields} for row in summary_rows])
    write_csv(root / 'validation-episodes.csv', baseline_validation_rows + validation_rows)
    write_csv(root / 'test-episodes.csv', test_episode_rows)
    write_json(root / 'summary.json', summary_rows)
    print(f'Finished symmetry augmentation experiment: {root}', flush=True)


if __name__ == '__main__':
    main()
