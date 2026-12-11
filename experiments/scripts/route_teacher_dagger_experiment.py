"""DAgger route-teacher follow-up matched to the saved route-teacher study."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import time

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from _project import source_path
from optics_env import ContinuousOpticsEnv
from optics_experiment import puzzle_from_data, rollout_scenes, summarize
from route_teacher_experiment import (
    ENV_CONFIG, PPO_CONFIG, RandomBarrierEnv, action_to, behavior_clone,
    route_to_witness, sample_legal, scene, write_csv, write_json,
)


def collect_corrections(model, *, seed, episode_count, stride, round_index):
    """Label learner-visited states with the first action on a legal RRT route."""
    rng = np.random.default_rng(seed)
    observations, actions = [], []
    stats = {'round': round_index, 'episodes': episode_count,
             'replan_attempts': 0, 'planned_labels': 0, 'planner_failures': 0,
             'learner_invalid_actions': 0, 'episode_solves': 0}
    for episode in range(episode_count):
        puzzle = scene(rng)
        env = ContinuousOpticsEnv(puzzle, **ENV_CONFIG)
        start = sample_legal(env, rng)
        while env.trace_beam(start)['solved']:
            start = sample_legal(env, rng)
        obs, _ = env.reset(seed=int(rng.integers(2**32 - 1)),
                           options={'puzzle': puzzle, 'mirror_poses': start})
        already_labeled = False
        for step in range(ENV_CONFIG['max_steps']):
            # Replan at regular intervals and immediately after an invalid move.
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
            print(f'DAgger collection round={round_index} episode={episode + 1}/'
                  f'{episode_count} labels={stats["planned_labels"]} '
                  f'planner_failures={stats["planner_failures"]}', flush=True)
    return (np.asarray(observations, dtype=np.float32),
            np.asarray(actions, dtype=np.float32), stats)


def evaluate(scenes, model, seed):
    env = ContinuousOpticsEnv(puzzle_from_data(scenes[0]['puzzle']), **ENV_CONFIG)
    try:
        return rollout_scenes(env, scenes, model,
                              action_seed=810000 + seed * 1000)[0]
    finally:
        env.close()


def load_rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def summarize_rows(rows):
    return {**summarize(rows),
            'mean_invalid_actions': float(np.mean([row['invalid_actions'] for row in rows]))}


def metric_rows(rows, condition, seed, split):
    return [{'condition': condition, 'seed': seed, 'split': split, **row} for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path,
                        default=Path('experiments/runs-route-teacher-v2'))
    parser.add_argument('--output', type=Path,
                        default=Path('experiments/runs-route-teacher-dagger-v1'))
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--timesteps', type=int, default=262144)
    parser.add_argument('--dagger-rounds', type=int, default=3)
    parser.add_argument('--episodes-per-round', type=int, default=16)
    parser.add_argument('--label-stride', type=int, default=16)
    parser.add_argument('--correction-epochs', type=int, default=15)
    parser.add_argument('--eval-interval', type=int, default=32768)
    parser.add_argument('--confirmation-count', type=int, default=64)
    args = parser.parse_args()
    seeds = [int(item) for item in args.seeds.split(',')]
    if (not seeds or len(set(seeds)) != len(seeds) or args.timesteps < 1024
            or args.timesteps % 1024 or args.dagger_rounds < 1
            or args.episodes_per_round < 1 or args.label_stride < 1
            or args.correction_epochs < 1 or args.confirmation_count < 1):
        parser.error('Use unique seeds and positive DAgger parameters; timesteps must be divisible by 1024')

    source = args.source_run
    if not (source / 'manifest.json').is_file() or not (source / 'banks.json').is_file():
        parser.error(f'Route-teacher source run is incomplete: {source}')
    source_manifest = json.loads((source / 'manifest.json').read_text())
    if source_manifest.get('format') != 'route-teacher-bc-ppo-v1':
        parser.error('Source run is not a route-teacher experiment')
    banks = json.loads((source / 'banks.json').read_text())
    demonstrations = np.load(source / 'demonstrations.npz')
    initial_obs = demonstrations['observations']
    initial_actions = demonstrations['actions']
    args.output.mkdir(parents=True, exist_ok=False)
    root = args.output
    shutil.copyfile(source / 'route-demonstrations.json',
                    root / 'route-demonstrations.json')
    for seed in seeds:
        for source_condition, view_condition in (
                ('ppo', 'reference_ppo'),
                ('route_bc_ppo', 'reference_route_bc_ppo')):
            source_model = source / source_condition / f'seed-{seed}'
            view_run = root / view_condition / f'seed-{seed}'
            view_run.mkdir(parents=True)
            for checkpoint in ('best.zip', 'final.zip'):
                if (source_model / checkpoint).is_file():
                    shutil.copyfile(source_model / checkpoint, view_run / checkpoint)

    # The historical test bank is retained for the paired comparison. A fresh
    # confirmation bank is evaluated once after checkpoint selection.
    fresh_banks = __import__('required_two_mirror_test').make_banks(
        98101, 98201, args.confirmation_count)
    confirmation = fresh_banks['random_start']
    write_json(root / 'banks.json', {
        'matched_validation': banks['validation']['random_start'],
        'matched_test': banks['test']['random_start'],
        'fresh_confirmation': confirmation,
    })

    manifest = {
        'format': 'route-teacher-dagger-v1',
        'task': 'same narrow certified barrier family as route-teacher-v2',
        'source_run': str(source),
        'source_run_manifest_sha256': hashlib.sha256((source / 'manifest.json').read_bytes()).hexdigest(),
        'matched_banks': 'validation and test random_start banks copied from route-teacher-v2',
        'fresh_confirmation_seed': {'layout': 98101, 'start': 98201},
        'conditions': {'dagger_ppo': 'route BC initialization, three learner-state correction rounds, then PPO fine-tuning',
                       'reference_ppo': 'saved from-scratch PPO baseline from route-teacher-v2',
                       'reference_route_bc_ppo': 'saved route-BC PPO baseline from route-teacher-v2'},
        'dagger_rounds': args.dagger_rounds,
        'episodes_per_round': args.episodes_per_round,
        'label_stride': args.label_stride,
        'correction_epochs_per_round': args.correction_epochs,
        'initial_demonstration_count': source_manifest['planner_demo_count'],
        'initial_demonstration_steps': source_manifest['demonstration_steps'],
        'training_budget_per_seed': args.timesteps,
        'seeds': seeds,
        'ppo': PPO_CONFIG,
        'environment': ENV_CONFIG,
        'confirmation_count': args.confirmation_count,
        'software': {name: importlib.metadata.version(name) for name in
                     ['numpy', 'gymnasium', 'stable-baselines3', 'torch']},
        'source_sha256': {name: hashlib.sha256(source_path(name).read_bytes()).hexdigest()
                          for name in ['experiments/scripts/route_teacher_dagger_experiment.py',
                                       'experiments/scripts/route_teacher_experiment.py',
                                       'experiments/scripts/required_two_mirror_test.py',
                                       'src/optics_env.py', 'src/optics_experiment.py']},
        'test_note': 'Matched historical test bank plus fresh confirmation bank; test data never selects checkpoints.',
    }
    write_json(root / 'manifest.json', manifest)

    seed_summaries, test_rows, confirmation_rows, correction_summaries = [], [], [], []
    for seed in seeds:
        run = root / 'dagger_ppo' / f'seed-{seed}'
        run.mkdir(parents=True)
        train_env = Monitor(RandomBarrierEnv(
            scene(np.random.default_rng(seed + 1)), **ENV_CONFIG),
            str(run / 'training.monitor.csv'),
            info_keywords=('solved', 'miss_distance'))
        model = PPO('MlpPolicy', train_env, seed=seed, verbose=0, **PPO_CONFIG)
        obs_data = initial_obs.copy()
        action_data = initial_actions.copy()
        losses = behavior_clone(model, obs_data, action_data, 60,
                                PPO_CONFIG['batch_size'], seed)
        write_csv(run / 'initial-behavior-cloning.csv',
                  [{'epoch': i + 1, 'mse': value} for i, value in enumerate(losses)])

        round_stats = []
        for round_index in range(args.dagger_rounds):
            corrections_obs, corrections_actions, stats = collect_corrections(
                model, seed=91000 + seed * 1000 + round_index,
                episode_count=args.episodes_per_round, stride=args.label_stride,
                round_index=round_index + 1)
            round_dir = run / f'dagger-round-{round_index + 1}'
            round_dir.mkdir()
            np.savez_compressed(round_dir / 'corrections.npz',
                                observations=corrections_obs, actions=corrections_actions)
            obs_data = np.concatenate((obs_data, corrections_obs), axis=0)
            action_data = np.concatenate((action_data, corrections_actions), axis=0)
            stats['new_labels'] = int(len(corrections_obs))
            stats['aggregate_labels'] = int(len(obs_data))
            round_stats.append(stats)
            if len(corrections_obs):
                round_losses = behavior_clone(
                    model, obs_data, action_data, args.correction_epochs,
                    PPO_CONFIG['batch_size'], seed + round_index + 1)
                write_csv(round_dir / 'behavior-cloning.csv',
                          [{'epoch': i + 1, 'mse': value}
                           for i, value in enumerate(round_losses)])
            print(f'DAgger seed={seed} round={round_index + 1} '
                  f'labels={len(corrections_obs)} planner_failures={stats["planner_failures"]}',
                  flush=True)
        write_csv(run / 'dagger-rounds.csv', round_stats)
        correction_summaries.extend({'seed': seed, **stats} for stats in round_stats)

        validation_scenes = banks['validation']['random_start']

        class Validation(BaseCallback):
            def __init__(self):
                super().__init__()
                self.best = (-1.0, float('-inf'))
                self.history = []
                self.last = 0

            def evaluate_now(self):
                rows = evaluate(validation_scenes, self.model, seed)
                stats = summarize_rows(rows)
                self.history.append({'steps': self.num_timesteps, **stats})
                write_csv(run / 'validation.csv', self.history)
                score = (stats['solve_rate'], stats['mean_return'])
                if score > self.best:
                    self.best = score
                    self.model.save(run / 'best')
                print(f'DAgger PPO seed={seed} steps={self.num_timesteps} '
                      f'validation={stats["solve_rate"]:.3f}', flush=True)

            def _on_training_start(self):
                self.evaluate_now()

            def _on_step(self):
                if (self.num_timesteps - self.last >= args.eval_interval
                        and self.num_timesteps < args.timesteps):
                    self.evaluate_now()
                    self.last = self.num_timesteps
                return True

            def _on_training_end(self):
                self.evaluate_now()

        started = time.perf_counter()
        model.learn(total_timesteps=args.timesteps, callback=Validation())
        model.save(run / 'final')
        write_json(run / 'runtime.json', {
            'environment_steps': model.num_timesteps,
            'seconds_including_validation_and_dagger': time.perf_counter() - started,
            'supervised_labels': int(len(obs_data)),
        })
        best_model = PPO.load(run / 'best.zip', device='cpu')
        matched_rows = evaluate(banks['test']['random_start'], best_model, seed)
        confirmation_seed_rows = evaluate(confirmation, best_model, seed)
        write_csv(run / 'test.csv', matched_rows)
        write_csv(run / 'confirmation-test.csv', confirmation_seed_rows)
        seed_summaries.append({'condition': 'dagger_ppo', 'seed': seed,
                               **summarize_rows(matched_rows)})
        test_rows.extend(metric_rows(matched_rows, 'dagger_ppo', seed, 'matched_test'))
        confirmation_rows.extend(metric_rows(confirmation_seed_rows, 'dagger_ppo', seed,
                                             'fresh_confirmation'))
        train_env.close()

        # Evaluate all saved methods on the same fresh layouts for a paired check.
        for condition in ('ppo', 'route_bc_ppo'):
            reference = PPO.load(source / condition / f'seed-{seed}' / 'best.zip', device='cpu')
            fresh_rows = evaluate(confirmation, reference, seed)
            confirmation_rows.extend(metric_rows(fresh_rows, f'reference_{condition}', seed,
                                                 'fresh_confirmation'))
            test_rows.extend(metric_rows(
                load_rows(source / condition / f'seed-{seed}' / 'test.csv'),
                f'reference_{condition}', seed, 'matched_test'))
        write_csv(root / 'summary.csv', seed_summaries)
        write_json(root / 'summary.json', seed_summaries)
        write_csv(root / 'test-episodes.csv', test_rows)
        write_csv(root / 'confirmation-episodes.csv', confirmation_rows)
        write_csv(root / 'dagger-corrections.csv', correction_summaries)
        print(f'Finished DAgger seed={seed}', flush=True)

    # Aggregate the paired fresh-bank check by method and seed.
    confirmation_summary = []
    for condition in ('reference_ppo', 'reference_route_bc_ppo', 'dagger_ppo'):
        for seed in seeds:
            rows = [row for row in confirmation_rows
                    if row['condition'] == condition and row['seed'] == seed]
            if rows:
                values = [{'solved': int(row['solved']),
                           'return': float(row['return']),
                           'steps': int(row['steps']),
                           'invalid_actions': int(row['invalid_actions'])}
                          for row in rows]
                confirmation_summary.append({'condition': condition, 'seed': seed,
                    'episodes': len(values),
                    'solve_rate': sum(row['solved'] for row in values) / len(values),
                    'mean_invalid_actions': float(np.mean([row['invalid_actions'] for row in values]))})
    write_csv(root / 'confirmation-summary.csv', confirmation_summary)
    write_json(root / 'confirmation-summary.json', confirmation_summary)
    print(f'Finished DAgger comparison: {root}', flush=True)


if __name__ == '__main__':
    main()
