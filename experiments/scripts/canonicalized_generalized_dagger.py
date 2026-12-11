"""DAgger + PPO in canonical coordinates on randomized two-mirror layouts.

This extends the route-teacher DAgger policy to independently randomized
source/goal locations, barrier geometry, and all eight board orientations.
Validation layouts select checkpoints; the held-out bank is evaluated only
after training.
"""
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
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from _project import source_path
from generalized_scene_generator import GeneralizedRequiredTwoSceneGenerator
from optics_env import ContinuousOpticsEnv
from optics_experiment import puzzle_from_data
from route_teacher_experiment import (
    ENV_CONFIG, PPO_CONFIG, action_to, behavior_clone, route_to_witness,
    sample_legal, write_csv, write_json,
)
from route_teacher_symmetry_experiment import transform_poses
from symmetry import (CanonicalizedEnv, canonical_transform_id,
                      transform_action)


class RandomizedCanonicalTrainEnv(ContinuousOpticsEnv):
    """Fresh certified puzzle and legal random start on each training reset."""
    def __init__(self, **kwargs):
        self.generator = GeneralizedRequiredTwoSceneGenerator(randomize_endpoints=True)
        super().__init__(self.generator(np.random.default_rng(4100)), **kwargs)

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        options = {} if options is None else dict(options)
        if 'puzzle' in options:
            puzzle = options['puzzle']
            poses = options.get('mirror_poses')
        else:
            puzzle = self.generator(self.np_random)
            sampler = ContinuousOpticsEnv(puzzle, **ENV_CONFIG)
            for _ in range(1000):
                poses = sample_legal(sampler, self.np_random)
                if not sampler.trace_beam(poses)['solved']:
                    break
            else:
                sampler.close()
                raise RuntimeError('Could not sample an unsolved legal training start')
            sampler.close()
        return super().reset(seed=int(self.np_random.integers(2**32 - 1)),
                             options={'puzzle': puzzle, 'mirror_poses': poses})


def make_bank(layout_count, layout_seed, start_seed):
    layout_rng = np.random.default_rng(layout_seed)
    start_rng = np.random.default_rng(start_seed)
    generator = GeneralizedRequiredTwoSceneGenerator(randomize_endpoints=True)
    items = []
    for layout_index in range(layout_count):
        generated = generator(layout_rng)
        canonical_id = canonical_transform_id(generated)
        base = GeneralizedRequiredTwoSceneGenerator._transform(generated, canonical_id)
        start_env = ContinuousOpticsEnv(base, **ENV_CONFIG)
        start = sample_legal(start_env, start_rng)
        if start_env.trace_beam(start)['solved']:
            raise RuntimeError('Expected unsolved held-out start')
        start_env.close()
        for symmetry_id in range(8):
            puzzle = GeneralizedRequiredTwoSceneGenerator._transform(base, symmetry_id)
            poses = transform_poses(start, symmetry_id)
            check = ContinuousOpticsEnv(puzzle, **ENV_CONFIG)
            poses = check.validate_poses(poses)
            if check.trace_beam(poses)['solved']:
                raise RuntimeError('Symmetry changed held-out start solvability')
            check.close()
            items.append({'layout_index': layout_index,
                          'symmetry_id': symmetry_id,
                          'puzzle': puzzle.__dict__,
                          'mirror_poses': poses.tolist()})
    return items, generator


def evaluate(items, model, seed):
    base = RandomizedCanonicalTrainEnv(**ENV_CONFIG)
    env = CanonicalizedEnv(base)
    rows = []
    rng = np.random.default_rng(711000 + seed)
    try:
        for index, item in enumerate(items):
            observation, _ = env.reset(seed=int(rng.integers(2**32 - 1)), options={
                'puzzle': puzzle_from_data(item['puzzle']),
                'mirror_poses': item['mirror_poses'],
            })
            invalid = 0
            solved = False
            steps = 0
            for steps in range(1, ENV_CONFIG['max_steps'] + 1):
                action, _ = model.predict(observation, deterministic=True)
                observation, _, terminated, truncated, info = env.step(action)
                invalid += int(not info['action_valid'])
                solved = bool(info['solved'])
                if terminated or truncated:
                    break
            rows.append({'layout_index': item['layout_index'],
                         'symmetry_id': item['symmetry_id'],
                         'solved': int(solved), 'steps': steps,
                         'invalid_actions': invalid,
                         'solve_steps': steps if solved else ''})
            if index and index % 128 == 0:
                print(f'eval seed={seed}: {index}/{len(items)}', flush=True)
    finally:
        env.close()
    return rows


def stats(rows):
    solved = [int(row['solved']) for row in rows]
    return {'episodes': len(rows), 'solve_rate': float(np.mean(solved)),
            'mean_invalid_actions': float(np.mean([row['invalid_actions'] for row in rows])),
            'mean_solve_steps': (float(np.mean([int(row['steps']) for row in rows if row['solved']]))
                                 if any(solved) else None)}


def collect_corrections(model, seed, episode_count, stride, round_index):
    rng = np.random.default_rng(seed)
    env = CanonicalizedEnv(RandomizedCanonicalTrainEnv(**ENV_CONFIG))
    observations, actions = [], []
    summary = {'round': round_index, 'episodes': episode_count,
               'replan_attempts': 0, 'planned_labels': 0,
               'planner_failures': 0, 'learner_invalid_actions': 0,
               'episode_solves': 0}
    try:
        for episode in range(episode_count):
            obs, _ = env.reset(seed=int(rng.integers(2**32 - 1)))
            world_env = env.unwrapped
            transform_id = env.transform_id
            already_labeled = False
            for step in range(ENV_CONFIG['max_steps']):
                if step % stride == 0:
                    summary['replan_attempts'] += 1
                    route = route_to_witness(world_env, world_env.mirror_poses,
                                             rng=rng, max_iterations=3500)
                    already_labeled = False
                    if route:
                        world_action = action_to(world_env.mirror_poses, route[0])
                        observations.append(obs.copy())
                        actions.append(transform_action(world_action, transform_id))
                        summary['planned_labels'] += 1
                        already_labeled = True
                    else:
                        summary['planner_failures'] += 1
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(action)
                if not info['action_valid']:
                    summary['learner_invalid_actions'] += 1
                    if not already_labeled:
                        summary['replan_attempts'] += 1
                        route = route_to_witness(world_env, world_env.mirror_poses,
                                                 rng=rng, max_iterations=3500)
                        if route:
                            world_action = action_to(world_env.mirror_poses, route[0])
                            observations.append(obs.copy())
                            actions.append(transform_action(world_action, transform_id))
                            summary['planned_labels'] += 1
                        else:
                            summary['planner_failures'] += 1
                if info['solved']:
                    summary['episode_solves'] += 1
                if terminated or truncated:
                    break
            if (episode + 1) % 4 == 0:
                print(f'corrections round={round_index} episode={episode + 1}/'
                      f'{episode_count} labels={summary["planned_labels"]}', flush=True)
    finally:
        env.close()
    return np.asarray(observations, np.float32), np.asarray(actions, np.float32), summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path,
                        default=Path('experiments/runs-route-teacher-dagger-v2'))
    parser.add_argument('--output', type=Path,
                        default=Path('experiments/runs-canonical-generalized-dagger-v1'))
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--additional-steps', type=int, default=524288)
    parser.add_argument('--dagger-rounds', type=int, default=3)
    parser.add_argument('--episodes-per-round', type=int, default=12)
    parser.add_argument('--label-stride', type=int, default=16)
    parser.add_argument('--correction-epochs', type=int, default=15)
    parser.add_argument('--eval-interval', type=int, default=32768)
    parser.add_argument('--validation-layouts', type=int, default=24)
    parser.add_argument('--test-layouts', type=int, default=64)
    parser.add_argument('--resume', action='store_true',
                        help='Resume an existing output directory after an interrupted run')
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(',')]
    if (not seeds or len(set(seeds)) != len(seeds) or args.additional_steps < 1024
            or args.additional_steps % 1024 or args.dagger_rounds < 1
            or min(args.episodes_per_round, args.label_stride, args.correction_epochs,
                   args.eval_interval, args.validation_layouts, args.test_layouts) < 1):
        parser.error('Use unique seeds and positive DAgger/evaluation parameters; steps must divide by 1024')
    source = args.source_run
    if not (source / 'dagger_ppo' / 'seed-0' / 'best.zip').is_file():
        parser.error(f'Missing DAgger checkpoints in {source}')
    args.output.mkdir(parents=True, exist_ok=args.resume)
    root = args.output
    if args.resume and (root / 'banks.json').is_file():
        saved_banks = json.loads((root / 'banks.json').read_text())
        validation, test = saved_banks['validation'], saved_banks['test']
        validation_generator = test_generator = None
    else:
        validation, validation_generator = make_bank(args.validation_layouts, 71201, 71202)
        test, test_generator = make_bank(args.test_layouts, 71301, 71302)
        write_json(root / 'banks.json', {'validation': validation, 'test': test})
    manifest = {
        'format': 'canonical-generalized-dagger-v1',
        'task': 'two mirrors, independently randomized source/goal positions and certified barrier geometry; all D4 orientations',
        'conditions': {
            'initial_dagger': 'narrow-family route-teacher DAgger checkpoint before generalized fine-tuning',
            'canonical_generalized_dagger': 'the same checkpoint after canonicalized generalized DAgger and PPO training'},
        'initial_checkpoint_run': str(source),
        'training': 'continue from narrow-family route DAgger checkpoint; collect generalized learner-state RRT corrections in canonical coordinates; PPO on freshly randomized certified layouts and legal random starts',
        'canonical_frame': 'source enters from left and travels east; single barrier is attached to top wall',
        'generator_certificate': 'barrier excludes direct/one-reflection routes and accepted layouts have an environment-validated two-mirror witness',
        'additional_steps_per_seed': args.additional_steps,
        'dagger_rounds': args.dagger_rounds,
        'episodes_per_round': args.episodes_per_round,
        'label_stride': args.label_stride,
        'correction_epochs': args.correction_epochs,
        'seeds': seeds,
        'validation_base_layouts': args.validation_layouts,
        'test_base_layouts': args.test_layouts,
        'symmetries_per_layout': 8,
        'ppo': PPO_CONFIG,
        'environment': ENV_CONFIG,
        'software': {name: importlib.metadata.version(name) for name in
                     ['numpy', 'gymnasium', 'stable-baselines3', 'torch']},
        'source_sha256': {name: hashlib.sha256(source_path(name).read_bytes()).hexdigest()
                          for name in ['experiments/scripts/canonicalized_generalized_dagger.py',
                                       'experiments/scripts/generalized_scene_generator.py',
                                       'experiments/scripts/route_teacher_experiment.py',
                                       'src/symmetry.py', 'src/optics_env.py']},
        'generator_rejections': {
            'validation': validation_generator.layouts_rejected if validation_generator else 'loaded from saved bank',
            'test': test_generator.layouts_rejected if test_generator else 'loaded from saved bank'},
    }
    if not (args.resume and (root / 'manifest.json').is_file()):
        write_json(root / 'manifest.json', manifest)

    def read_csv_rows(path):
        return list(csv.DictReader(path.open(newline=''))) if path.is_file() else []

    all_summary = []
    all_progress = read_csv_rows(root / 'progress.csv') if args.resume else []
    all_corrections = read_csv_rows(root / 'dagger-corrections.csv') if args.resume else []
    for seed in seeds:
        run = root / 'canonical_dagger_ppo' / f'seed-{seed}'
        if args.resume and (run / 'test-episodes.csv').is_file():
            print(f'skipping completed seed={seed}', flush=True)
            continue
        if args.resume and (run / 'best.zip').is_file():
            best = PPO.load(run / 'best.zip', device='cpu')
            if not (run / 'test-episodes.csv').is_file():
                rows = evaluate(test, best, seed)
                write_csv(run / 'test-episodes.csv', rows)
                result = {'method': 'canonical_generalized_dagger', 'seed': seed, **stats(rows)}
                all_summary.append(result)
                write_csv(root / 'summary.csv', all_summary)
                write_json(root / 'summary.json', all_summary)
                print(f'recovered test seed={seed} solve={result["solve_rate"]:.3f}', flush=True)
                continue
            print(f'skipping completed seed={seed}', flush=True)
            continue
        run.mkdir(parents=True)
        initial = PPO.load(source / 'dagger_ppo' / f'seed-{seed}' / 'best.zip', device='cpu')
        baseline_rows = evaluate(validation, initial, seed)
        baseline = {'method': 'initial_dagger', 'seed': seed, **stats(baseline_rows)}
        write_csv(run / 'initial-validation.csv', baseline_rows)
        all_summary.append(baseline)

        obs_data, action_data = [], []
        round_results = []
        for round_index in range(args.dagger_rounds):
            obs, acts, record = collect_corrections(
                initial, 78100 + seed * 100 + round_index,
                args.episodes_per_round, args.label_stride, round_index + 1)
            round_dir = run / f'dagger-round-{round_index + 1}'
            round_dir.mkdir()
            np.savez_compressed(round_dir / 'corrections.npz', observations=obs, actions=acts)
            obs_data.extend(obs); action_data.extend(acts)
            record['new_labels'] = len(obs)
            record['aggregate_labels'] = len(obs_data)
            round_results.append(record)
            all_corrections.append({'seed': seed, **record})
            if len(obs):
                # Apply labels to the learner policy before on-policy fine-tuning.
                behavior_clone(initial, np.asarray(obs_data, np.float32),
                               np.asarray(action_data, np.float32),
                               args.correction_epochs, PPO_CONFIG['batch_size'],
                               seed + round_index + 301)
            initial.save(run / f'after-dagger-round-{round_index + 1}')
        write_csv(run / 'dagger-rounds.csv', round_results)

        train_env = Monitor(CanonicalizedEnv(RandomizedCanonicalTrainEnv(**ENV_CONFIG)),
                            str(run / 'training.monitor.csv'),
                            info_keywords=('solved', 'miss_distance'))
        initial.set_env(train_env)
        initial.learning_rate = PPO_CONFIG['learning_rate']
        initial.tensorboard_log = None
        starting_timesteps = initial.num_timesteps

        class Progress(BaseCallback):
            def __init__(self):
                super().__init__(); self.last_eval = -1; self.best = -1.0

            def evaluate_and_checkpoint(self):
                rows = evaluate(validation, self.model, seed)
                result = {'method': 'canonical_generalized_dagger', 'seed': seed,
                          'steps': self.num_timesteps - starting_timesteps,
                          'total_steps': self.num_timesteps, **stats(rows)}
                all_progress.append(result)
                write_csv(root / 'progress.csv', all_progress)
                write_csv(run / 'validation.csv',
                          [row for row in all_progress if row['seed'] == seed])
                self.last_eval = self.num_timesteps
                if result['solve_rate'] > self.best:
                    self.best = result['solve_rate']
                    self.model.save(run / 'best')
                    write_json(run / 'best-checkpoint.json', result)
                print(f'validation seed={seed} steps={self.num_timesteps} '
                      f'solve={result["solve_rate"]:.3f} '
                      f'invalid={result["mean_invalid_actions"]:.1f}', flush=True)

            def _on_step(self):
                relative_steps = self.num_timesteps - starting_timesteps
                if (relative_steps - (self.last_eval - starting_timesteps) >= args.eval_interval
                        and relative_steps < args.additional_steps):
                    self.evaluate_and_checkpoint()
                return True

            def _on_training_end(self):
                self.evaluate_and_checkpoint()

        start_time = time.perf_counter()
        initial.learn(total_timesteps=args.additional_steps, callback=Progress(),
                      reset_num_timesteps=False, progress_bar=False)
        initial.save(run / 'final')
        write_json(run / 'runtime.json', {'seconds_including_evaluation': time.perf_counter()-start_time,
                                           'additional_environment_steps': args.additional_steps})
        best = PPO.load(run / 'best.zip', device='cpu')
        rows = evaluate(test, best, seed)
        write_csv(run / 'test-episodes.csv', rows)
        result = {'method': 'canonical_generalized_dagger', 'seed': seed, **stats(rows)}
        all_summary.append(result)
        write_csv(root / 'summary.csv', all_summary)
        write_json(root / 'summary.json', all_summary)
        train_env.close()
        print(f'test seed={seed} solve={result["solve_rate"]:.3f}', flush=True)
    write_csv(root / 'dagger-corrections.csv', all_corrections)
    print(f'Finished: {root}', flush=True)


if __name__ == '__main__':
    main()
