"""Reproducible PPO starting-pose diversity experiments.

Use --help, or see README.md for the full prepare/train/evaluate/render workflow.
"""
from __future__ import annotations
import argparse
import csv
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np
from optics_env import ContinuousOpticsEnv, Puzzle, puzzle_named
from optics_generation import RandomSceneGenerator
from optics_render import save_playback

def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def csv_rows(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_splits(path):
    data = json.loads(Path(path).read_text())
    puzzle_data = data['puzzle']
    puzzle_values = {
        key: (
            tuple(tuple(row) for row in value)
            if key in ('solution', 'obstacles')
            else tuple(value)
            if key in ('source', 'target')
            else value
        )
        for key, value in puzzle_data.items()
    }
    puzzle = Puzzle(**puzzle_values)
    if data['puzzle_fingerprint'] != puzzle.fingerprint:
        raise ValueError('Puzzle fingerprint mismatch')
    seen = set()
    env = ContinuousOpticsEnv(puzzle)
    for split in ('train', 'validation', 'test'):
        if not data[split]:
            raise ValueError('Each split must contain starts')
        for pose in data[split]:
            arr = env.validate_poses(pose)
            key = tuple(np.round(arr, 10).ravel())
            if key in seen:
                raise ValueError('Duplicate pose across or within splits')
            seen.add(key)
            if env.trace_beam(arr)['solved']:
                raise ValueError('Split contains a solved start')
    return puzzle,data


def puzzle_from_data(data):
    puzzle_data = dict(data)
    puzzle_data['source'] = tuple(puzzle_data['source'])
    puzzle_data['target'] = tuple(puzzle_data['target'])
    puzzle_data['solution'] = tuple(tuple(row) for row in puzzle_data['solution'])
    puzzle_data['obstacles'] = tuple(tuple(row) for row in puzzle_data['obstacles'])
    return Puzzle(**puzzle_data)


def layout_fingerprint(puzzle):
    layout = asdict(puzzle)
    layout.pop('solution')
    return hashlib.sha256(
        json.dumps(layout, sort_keys=True).encode()
    ).hexdigest()[:16]


def load_scene_splits(path):
    data = json.loads(Path(path).read_text())
    if data.get('format') != 'randomized-scenes-v1':
        raise ValueError('Expected a randomized-scenes split file')
    generator_config = dict(data['generator'])
    generator_config.setdefault('randomize_source_target', False)
    generator = RandomSceneGenerator(**generator_config)
    if data['generator']['box_count'] < 1:
        raise ValueError('Randomized scene experiments require at least one box')
    seen = set()
    for split in ('validation', 'test'):
        if not data[split]:
            raise ValueError(f'{split} must contain scenes')
        for episode in data[split]:
            puzzle = puzzle_from_data(episode['puzzle'])
            if puzzle.num_mirrors != generator.mirror_count:
                raise ValueError('Scene mirror count does not match generator configuration')
            if len(puzzle.obstacles) != generator.box_count:
                raise ValueError('Scene box count does not match generator configuration')
            env = ContinuousOpticsEnv(puzzle)
            if not env.trace_beam(puzzle.solution)['solved']:
                raise ValueError('A saved scene has an invalid solution witness')
            pose = env.validate_poses(episode['mirror_poses'])
            if env.trace_beam(pose)['solved']:
                raise ValueError('A saved episode starts already solved')
            fingerprint = layout_fingerprint(puzzle)
            if fingerprint in seen:
                raise ValueError('Duplicate scene across or within validation and test')
            seen.add(fingerprint)
    return generator, data


def split_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(args):
    if min(args.train_count, args.validation_count, args.test_count) < 1:
        raise ValueError('All split sizes must be positive')
    if Path(args.output).exists():
        raise ValueError('Split file already exists; choose a new output to preserve experiments')
    puzzle = puzzle_named(args.puzzle)
    env = ContinuousOpticsEnv(puzzle)
    if not env.trace_beam(env.validate_poses(puzzle.solution))['solved']:
        raise ValueError('Puzzle solution witness does not illuminate target')
    rng = np.random.default_rng(args.seed)
    poses = []
    seen = set()
    total_count = args.train_count + args.validation_count + args.test_count
    while len(poses) < total_count:
        pose = env.sample_poses(rng)
        key = tuple(np.round(pose, 10).ravel())
        if key not in seen:
            seen.add(key)
            poses.append(pose.tolist())
    train_count = args.train_count
    validation_count = args.validation_count
    data = {
        'version': 1,
        'seed': args.seed,
        'puzzle': asdict(puzzle),
        'puzzle_fingerprint': puzzle.fingerprint,
        'distribution': 'uniform legal unsolved joint poses; finite disjoint banks',
        'train': poses[:train_count],
        'validation': poses[train_count:train_count + validation_count],
        'test': poses[train_count + validation_count:],
    }
    write_json(args.output,data)
    print(
        f'Saved {train_count} train / {validation_count} validation / '
        f'{args.test_count} test starts to {args.output}'
    )


def make_scene_bank(generator, count, seed):
    rng = np.random.default_rng(seed)
    scenes = []
    fingerprints = set()
    for _ in range(count):
        puzzle = generator(rng)
        env = ContinuousOpticsEnv(puzzle)
        pose = env.sample_poses(rng)
        fingerprint = layout_fingerprint(puzzle)
        if fingerprint in fingerprints:
            raise RuntimeError('Scene generator produced a duplicate layout')
        fingerprints.add(fingerprint)
        scenes.append({'puzzle': asdict(puzzle), 'mirror_poses': pose.tolist()})
    return scenes


def prepare_scenes(args):
    if args.boxes < 1 or args.mirrors < 1:
        raise ValueError('Randomized scene experiments require at least one box and one mirror')
    if min(args.validation_count, args.test_count) < 1:
        raise ValueError('Validation and test counts must be positive')
    if Path(args.output).exists():
        raise ValueError('Split file already exists; choose a new output to preserve experiments')
    generator = RandomSceneGenerator(
        box_count=args.boxes,
        mirror_count=args.mirrors,
    )
    validation_seed, test_seed = np.random.SeedSequence(args.seed).spawn(2)
    validation = make_scene_bank(generator, args.validation_count, validation_seed)
    test = make_scene_bank(generator, args.test_count, test_seed)
    validation_fingerprints = {
        layout_fingerprint(puzzle_from_data(episode['puzzle']))
        for episode in validation
    }
    if any(
        layout_fingerprint(puzzle_from_data(episode['puzzle'])) in validation_fingerprints
        for episode in test
    ):
        raise RuntimeError('Validation and test scene banks overlap')
    data = {
        'format': 'randomized-scenes-v1',
        'seed': args.seed,
        'generator': asdict(generator),
        'training': 'A fresh scene is generated at every environment reset.',
        'validation': validation,
        'test': test,
    }
    write_json(args.output, data)
    print(
        f'Saved {args.validation_count} validation and {args.test_count} test scenes '
        f'for {args.boxes} boxes / {args.mirrors} mirrors to {args.output}'
    )


def rollout(env, poses, model=None, action_seed=90000, record=False):
    """Frozen deterministic PPO, or uniform random actions, on exact supplied poses."""
    rows = []
    frames = []
    for i, pose in enumerate(poses):
        obs, info = env.reset(seed=10000 + i, options={'mirror_poses': pose})
        rng = np.random.default_rng(action_seed + i)
        episode_frames = [env.frame()] if record else []
        total = 0.0
        invalid = 0
        while True:
            if model is None:
                action = rng.uniform(-1, 1, env.action_space.shape).astype(np.float32)
            else:
                action = model.predict(obs, deterministic=True)[0]
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            invalid += not info['action_valid']
            if record:
                episode_frames.append(env.frame())
            if terminated or truncated:
                break
        rows.append({
            'episode': i,
            'return': total,
            'solved': int(terminated),
            'steps': env.steps,
            'solve_steps': env.steps if terminated else '',
            'miss_distance': info['miss_distance'],
            'truncated': int(truncated),
            'invalid_actions': invalid,
        })
        if record:
            frames.append(episode_frames)
    return rows,frames


def rollout_scenes(env, scenes, model=None, action_seed=90000, record=False):
    """Evaluate exact saved layouts and starting mirror poses."""
    rows = []
    frames = []
    for index, episode in enumerate(scenes):
        obs, info = env.reset(
            seed=10000 + index,
            options={
                'puzzle': episode['puzzle'],
                'mirror_poses': episode['mirror_poses'],
            },
        )
        rng = np.random.default_rng(action_seed + index)
        episode_frames = [env.frame()] if record else []
        total = 0.0
        invalid = 0
        while True:
            if model is None:
                action = rng.uniform(-1, 1, env.action_space.shape).astype(np.float32)
            else:
                action = model.predict(obs, deterministic=True)[0]
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            invalid += not info['action_valid']
            if record:
                episode_frames.append(env.frame())
            if terminated or truncated:
                break
        rows.append({
            'episode': index,
            'scene_fingerprint': info['scene_fingerprint'],
            'return': total,
            'solved': int(terminated),
            'steps': env.steps,
            'solve_steps': env.steps if terminated else '',
            'miss_distance': info['miss_distance'],
            'truncated': int(truncated),
            'invalid_actions': invalid,
        })
        if record:
            frames.append(episode_frames)
    return rows, frames


def summarize(rows):
    successes = [row['steps'] for row in rows if row['solved']]
    return {
        'episodes': len(rows),
        'solve_rate': float(np.mean([row['solved'] for row in rows])),
        'mean_return': float(np.mean([row['return'] for row in rows])),
        'mean_episode_steps': float(np.mean([row['steps'] for row in rows])),
        'mean_solve_steps': float(np.mean(successes)) if successes else None,
        'mean_miss_distance': float(np.mean([row['miss_distance'] for row in rows])),
    }


def train(args):
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    puzzle, data = load_splits(args.splits)
    sizes = args.sizes.split(',')
    seeds = [int(seed) for seed in args.seeds.split(',')]
    if len(sizes) != len(set(sizes)) or len(seeds) != len(set(seeds)):
        raise ValueError('Sizes and seeds must be distinct')
    for size in sizes:
        is_finite_size = size != 'uniform'
        size_value = int(size) if is_finite_size else None
        if is_finite_size and (size_value < 1 or size_value > len(data['train'])):
            raise ValueError('Finite diversity must be between 1 and the prepared training bank size')
    invalid_batch_settings = (
        args.rollout_steps < 2
        or args.timesteps < 1
        or args.timesteps % args.rollout_steps != 0
        or args.batch_size < 2
        or args.rollout_steps % args.batch_size != 0
    )
    if invalid_batch_settings:
        raise ValueError('Use positive timesteps divisible by rollout-steps, and rollout-steps divisible by batch-size >= 2')
    if args.eval_interval < 1:
        raise ValueError('eval-interval must be positive')
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    # Each run gets the exact split data alongside its saved model.
    class ValidationCallback(BaseCallback):
        def __init__(self, evaluation_env, run_dir):
            super().__init__()
            self.env = evaluation_env
            self.run_dir = run_dir
            self.best = (-1, float('-inf'))
            self.history = []
            self.last = 0

        def evaluate(self):
            rows, _ = rollout(self.env, data['validation'], self.model)
            stats = summarize(rows)
            score = (stats['solve_rate'], stats['mean_return'])
            improved = score > self.best
            self.history.append({
                'environment_steps': self.num_timesteps,
                **stats,
                'best_so_far': improved,
            })
            csv_rows(self.run_dir / 'validation.csv', self.history)
            if improved:
                self.best = score
                self.model.save(self.run_dir / 'best')
                write_json(
                    self.run_dir / 'best.json',
                    {'environment_steps': self.num_timesteps, **stats},
                )

        def _on_training_start(self):
            self.evaluate()

        def _on_step(self):
            interval_elapsed = self.num_timesteps - self.last >= args.eval_interval
            training_incomplete = self.num_timesteps < args.timesteps
            if interval_elapsed and training_incomplete:
                self.evaluate()
                self.last = self.num_timesteps
            return True

        def _on_training_end(self):
            # PPO optimizes after collecting a rollout. Measure the final weights
            # after that last optimization, rather than inside its collection.
            self.evaluate()
    for size in sizes:
        bank = None if size == 'uniform' else data['train'][:int(size)]
        for seed in seeds:
            bank_indices = None
            bank_subset_seed = None
            if size != 'uniform':
                if args.bank_sampling == 'random':
                    bank_subset_seed = (
                        args.bank_seed + int(size) * 10007 + seed * 1009
                    ) % (2**32)
                    bank_rng = np.random.default_rng(bank_subset_seed)
                    bank_indices = sorted(
                        int(index) for index in bank_rng.choice(
                            len(data['train']), size=int(size), replace=False
                        )
                    )
                    bank = [data['train'][index] for index in bank_indices]
                else:
                    bank_indices = list(range(int(size)))
            run_dir = root / f'starts-{size}' / f'seed-{seed}'
            if run_dir.exists():
                raise ValueError(f'{run_dir} exists. Choose a fresh output directory.')
            run_dir.mkdir(parents=True)
            env_kwargs = {
                'max_steps': args.horizon,
                'gamma': 0.99,
                'shaping_scale': args.shaping_scale,
                'max_move': 0.05,
                'max_rotation': float(np.pi / 12),
                'step_cost': 0.01,
                'success_reward': 10.0,
                'invalid_cost': args.invalid_cost,
                'max_reflections': 32,
            }
            ppo_config = {
                'n_steps': args.rollout_steps,
                'batch_size': args.batch_size,
                'learning_rate': 3e-4,
                'gamma': 0.99,
                'n_epochs': 10,
                'device': 'cpu',
            }
            config = {
                'size': size,
                'seed': seed,
                'bank_sampling': args.bank_sampling,
                'bank_subset_seed': bank_subset_seed,
                'requested_timesteps': args.timesteps,
                'env': env_kwargs,
                'split_sha256': split_digest(args.splits),
                'ppo': ppo_config,
                'selection': 'maximum validation solve rate; ties use higher mean return; exact ties keep earliest',
                'software': {
                    name: importlib.metadata.version(name)
                    for name in ['numpy', 'gymnasium', 'stable-baselines3', 'torch']
                },
                'environment_source_sha256': hashlib.sha256(
                    (Path(__file__).resolve().parent / 'optics_env.py').read_bytes()
                ).hexdigest(),
            }
            write_json(run_dir / 'config.json', config)
            if bank_indices is not None:
                write_json(run_dir / 'training_bank_indices.json', bank_indices)
            write_json(run_dir / 'splits.json', data)
            training_env = ContinuousOpticsEnv(
                puzzle,
                start_poses=bank,
                **env_kwargs,
            )
            env = Monitor(
                training_env,
                str(run_dir / 'training.monitor.csv'),
                info_keywords=('solved', 'miss_distance'),
            )
            eval_env = ContinuousOpticsEnv(puzzle, **env_kwargs)
            model = PPO('MlpPolicy', env, seed=seed, verbose=1, **ppo_config)
            callback = ValidationCallback(eval_env, run_dir)
            started = time.perf_counter()
            try:
                model.learn(total_timesteps=args.timesteps,callback=callback)
                model.save(run_dir / 'final')
                write_json(
                    run_dir / 'runtime.json',
                    {
                        'environment_steps': model.num_timesteps,
                        'seconds_including_validation': time.perf_counter() - started,
                    },
                )
            except Exception as error:
                write_json(
                    run_dir / 'failure.json',
                    {
                        'error': str(error),
                        'environment_steps': model.num_timesteps,
                        'seconds_including_validation': time.perf_counter() - started,
                    },
                )
                raise
            finally:
                env.close()
                eval_env.close()
    print(f'Training complete. Run evaluate --runs {root} to measure selected policies on test starts.')


def train_scenes(args):
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor

    generator, data = load_scene_splits(args.splits)
    seeds = [int(seed) for seed in args.seeds.split(',')]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError('Training seeds must be nonempty and distinct')
    invalid_batch_settings = (
        args.rollout_steps < 2
        or args.timesteps < 1
        or args.timesteps % args.rollout_steps != 0
        or args.batch_size < 2
        or args.rollout_steps % args.batch_size != 0
    )
    if invalid_batch_settings:
        raise ValueError('Use positive timesteps divisible by rollout-steps, and rollout-steps divisible by batch-size >= 2')
    if args.eval_interval < 1:
        raise ValueError('eval-interval must be positive')

    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    stage_dir = root / f'boxes-{generator.box_count}-mirrors-{generator.mirror_count}'

    class ValidationCallback(BaseCallback):
        def __init__(self, evaluation_env, run_dir):
            super().__init__()
            self.env = evaluation_env
            self.run_dir = run_dir
            self.best = (-1, float('-inf'))
            self.history = []
            self.last = 0

        def evaluate(self):
            rows, _ = rollout_scenes(self.env, data['validation'], self.model)
            stats = summarize(rows)
            score = (stats['solve_rate'], stats['mean_return'])
            improved = score > self.best
            self.history.append({
                'environment_steps': self.num_timesteps,
                **stats,
                'best_so_far': improved,
            })
            csv_rows(self.run_dir / 'validation.csv', self.history)
            if improved:
                self.best = score
                self.model.save(self.run_dir / 'best')
                write_json(
                    self.run_dir / 'best.json',
                    {'environment_steps': self.num_timesteps, **stats},
                )

        def _on_training_start(self):
            self.evaluate()

        def _on_step(self):
            interval_elapsed = self.num_timesteps - self.last >= args.eval_interval
            training_incomplete = self.num_timesteps < args.timesteps
            if interval_elapsed and training_incomplete:
                self.evaluate()
                self.last = self.num_timesteps
            return True

        def _on_training_end(self):
            self.evaluate()

    env_kwargs = {
        'max_steps': args.horizon,
        'gamma': 0.99,
        'shaping_scale': args.shaping_scale,
        'max_move': 0.05,
        'max_rotation': float(np.pi / 12),
        'step_cost': 0.01,
        'success_reward': 10.0,
        'invalid_cost': 0.1,
        'max_reflections': 32,
    }
    ppo_config = {
        'n_steps': args.rollout_steps,
        'batch_size': args.batch_size,
        'learning_rate': 3e-4,
        'gamma': 0.99,
        'n_epochs': 10,
        'device': 'cpu',
    }
    source_hash = hashlib.sha256()
    for source_name in ('optics_env.py', 'optics_generation.py', 'optics_experiment.py'):
        source_hash.update((Path(__file__).resolve().parent / source_name).read_bytes())
    for seed in seeds:
        run_dir = stage_dir / f'seed-{seed}'
        if run_dir.exists():
            raise ValueError(f'{run_dir} exists. Choose a fresh output directory.')
        run_dir.mkdir(parents=True)
        template = generator(np.random.default_rng(seed + 1_000_003))
        config = {
            'mode': 'randomized_scenes',
            'boxes': generator.box_count,
            'mirrors': generator.mirror_count,
            'seed': seed,
            'requested_timesteps': args.timesteps,
            'scene_generator': asdict(generator),
            'env': env_kwargs,
            'split_sha256': split_digest(args.splits),
            'ppo': ppo_config,
            'selection': 'maximum validation solve rate; ties use higher mean return; exact ties keep earliest',
            'software': {
                name: importlib.metadata.version(name)
                for name in ['numpy', 'gymnasium', 'stable-baselines3', 'torch']
            },
            'experiment_source_sha256': source_hash.hexdigest(),
        }
        write_json(run_dir / 'config.json', config)
        write_json(run_dir / 'splits.json', data)
        training_env = ContinuousOpticsEnv(
            template,
            scene_generator=generator,
            **env_kwargs,
        )
        env = Monitor(
            training_env,
            str(run_dir / 'training.monitor.csv'),
            info_keywords=('solved', 'miss_distance', 'scene_fingerprint'),
        )
        evaluation_template = puzzle_from_data(data['validation'][0]['puzzle'])
        evaluation_env = ContinuousOpticsEnv(evaluation_template, **env_kwargs)
        model = PPO('MlpPolicy', env, seed=seed, verbose=1, **ppo_config)
        callback = ValidationCallback(evaluation_env, run_dir)
        started = time.perf_counter()
        try:
            model.learn(total_timesteps=args.timesteps, callback=callback)
            model.save(run_dir / 'final')
            write_json(
                run_dir / 'runtime.json',
                {
                    'environment_steps': model.num_timesteps,
                    'seconds_including_validation': time.perf_counter() - started,
                },
            )
        except Exception as error:
            write_json(
                run_dir / 'failure.json',
                {
                    'error': str(error),
                    'environment_steps': model.num_timesteps,
                    'seconds_including_validation': time.perf_counter() - started,
                },
            )
            raise
        finally:
            env.close()
            evaluation_env.close()
    print(f'Training complete. Run evaluate-scenes --runs {root} to measure held-out scenes.')


def evaluate_scenes(args):
    from stable_baselines3 import PPO

    root = Path(args.runs)
    summaries = []
    source_hash = hashlib.sha256()
    for source_name in ('optics_env.py', 'optics_generation.py', 'optics_experiment.py'):
        source_hash.update((Path(__file__).resolve().parent / source_name).read_bytes())
    config_paths = sorted(root.glob('boxes-*-mirrors-*/seed-*/config.json'))
    for config_path in config_paths:
        run = config_path.parent
        config = json.loads(config_path.read_text())
        if config.get('mode') != 'randomized_scenes':
            continue
        generator, data = load_scene_splits(run / 'splits.json')
        if config.get('experiment_source_sha256') != source_hash.hexdigest():
            raise ValueError('Environment or generator code changed since training')
        if split_digest(run / 'splits.json') != config['split_sha256']:
            raise ValueError('Saved scene splits changed since training')
        output = run / 'test_evaluation'
        if output.exists():
            raise ValueError(f'{output} already exists; preserve the original test evaluation')
        if not (run / 'best.zip').exists():
            print(f'Skipping unfinished run {run}')
            continue
        model = PPO.load(run / 'best.zip', device='cpu')
        first_puzzle = puzzle_from_data(data['validation'][0]['puzzle'])
        env = ContinuousOpticsEnv(first_puzzle, **config['env'])
        output.mkdir()
        for policy_name, policy in [('random', None), ('ppo', model)]:
            for split in ('validation', 'test'):
                rows, _ = rollout_scenes(
                    env,
                    data[split],
                    policy,
                    action_seed=90000 + 10000 * config['seed'],
                )
                csv_rows(output / f'{policy_name}-{split}.csv', rows)
                summaries.append({
                    'condition': f"boxes-{generator.box_count}-mirrors-{generator.mirror_count}",
                    'boxes': generator.box_count,
                    'mirrors': generator.mirror_count,
                    'training_seed': config['seed'],
                    'policy': policy_name,
                    'split': split,
                    **summarize(rows),
                })
        env.close()
    if not summaries:
        raise ValueError(f'No randomized-scene training runs found under {root}')
    csv_rows(root / 'summary.csv', summaries)
    write_json(root / 'summary.json', summaries)
    print(f'Saved randomized-scene results to {root / "summary.csv"}')


def evaluate(args):
    from stable_baselines3 import PPO
    root = Path(args.runs)
    summaries = []
    for config_path in sorted(root.glob('starts-*/seed-*/config.json')):
        run = config_path.parent
        config = json.loads(config_path.read_text())
        puzzle, data = load_splits(run / 'splits.json')
        environment_hash = hashlib.sha256(
            (Path(__file__).resolve().parent / 'optics_env.py').read_bytes()
        ).hexdigest()
        if config.get('environment_source_sha256') != environment_hash:
            raise ValueError('Environment code changed since training; preserve the run and use its original dynamics')
        if split_digest(run / 'splits.json') != config['split_sha256']:
            # JSON is serialized consistently when copied during training.
            raise ValueError('Saved split data changed since training')
        output = run / 'test_evaluation'
        if output.exists():
            raise ValueError(f'{output} already exists; preserve the original test evaluation')
        if not (run / 'best.zip').exists():
            print(f'Skipping unfinished run {run}')
            continue
        model = PPO.load(run / 'best.zip', device='cpu')
        env = ContinuousOpticsEnv(puzzle, **config['env'])
        if config['size'] == 'uniform':
            train_bank = data['train']
        else:
            train_bank = data['train'][:int(config['size'])]
        output.mkdir()
        policies = [('random', None), ('ppo', model)]
        if config['size'] == 'uniform':
            train_split_name = 'train_reference'
        else:
            train_split_name = 'train'
        splits = [
            (train_split_name, train_bank),
            ('validation', data['validation']),
            ('test', data['test']),
        ]
        for policy_name, policy in policies:
            for split, bank in splits:
                rows, _ = rollout(
                    env,
                    bank,
                    policy,
                    action_seed=90000 + 10000 * config['seed'],
                )
                csv_rows(output / f'{policy_name}-{split}.csv', rows)
                summaries.append({
                    'condition': config['size'],
                    'training_seed': config['seed'],
                    'policy': policy_name,
                    'split': split,
                    **summarize(rows),
                })
        env.close()
    if not summaries:
        raise ValueError('No trained runs found')
    csv_rows(root / 'summary.csv', summaries)
    write_json(root / 'summary.json', summaries)
    print(f'Saved per-episode scores and {root / "summary.csv"}. Test data did not select checkpoints.')


def render(args):
    scenes = False
    if args.run:
        from stable_baselines3 import PPO
        run = Path(args.run)
        config = json.loads((run / 'config.json').read_text())
        model = PPO.load(run / 'best.zip', device='cpu')
        if config.get('mode') == 'randomized_scenes':
            _, data = load_scene_splits(run / 'splits.json')
            if args.split == 'train':
                raise ValueError('Randomized-scene runs generate training scenes online; render validation or test')
            episode = data[args.split][args.index]
            puzzle = puzzle_from_data(episode['puzzle'])
            env = ContinuousOpticsEnv(puzzle, **config['env'])
            scenes = True
        else:
            puzzle, data = load_splits(run / 'splits.json')
            env = ContinuousOpticsEnv(puzzle, **config['env'])
            pose = data[args.split][args.index]
    else:
        model = None
        env = ContinuousOpticsEnv(puzzle_named(args.puzzle))
        env.reset(seed=args.seed)
        pose = env.mirror_poses.copy()
    if scenes:
        rows, frames = rollout_scenes(env, [episode], model, record=True)
    else:
        rows, frames = rollout(env, [pose], model, record=True)
    policy_name = 'PPO' if model else 'uniform random policy'
    save_playback(
        args.output,
        env.puzzle,
        frames[0],
        title=f'{env.puzzle.name} / {policy_name}',
    )
    write_json(
        Path(args.output).with_suffix('.json'),
        {'puzzle': asdict(env.puzzle), 'metrics': rows[0], 'frames': frames[0]},
    )
    Path(args.output).with_suffix('.svg').write_text(env.render())
    print(f'Saved {args.output}; solved={rows[0]["solved"]}, steps={rows[0]["steps"]}')


def plot(args):
    import matplotlib.pyplot as plt
    root = Path(args.runs)
    summary_path = root / 'summary.csv'
    rows = list(csv.DictReader(summary_path.open()))
    if rows and 'boxes' in rows[0]:
        conditions = sorted(
            {(int(row['boxes']), int(row['mirrors'])) for row in rows},
            key=lambda counts: (counts[0], counts[1]),
        )
        fig, ax = plt.subplots(figsize=(9, 5))
        x = np.arange(len(conditions))
        for policy, style in [('ppo', '-o'), ('random', '--o')]:
            groups = [
                [
                    float(row['solve_rate'])
                    for row in rows
                    if int(row['boxes']) == box_count
                    and int(row['mirrors']) == mirror_count
                    and row['policy'] == policy
                    and row['split'] == 'test'
                ]
                for box_count, mirror_count in conditions
            ]
            means = [float(np.mean(group)) for group in groups]
            low = [float(np.min(group)) for group in groups]
            high = [float(np.max(group)) for group in groups]
            ax.plot(x, means, style, label=policy)
            ax.fill_between(x, low, high, alpha=0.15)
        ax.set_xticks(
            x,
            [f'{boxes} box / {mirrors} mirrors' for boxes, mirrors in conditions],
        )
        ax.set(
            title='Held-out solve rate by randomized scene complexity',
            ylabel='Solve rate',
            ylim=(-0.03, 1.03),
        )
        ax.grid(alpha=0.2)
        ax.legend()
        fig.tight_layout()
        output = root / 'scene_progression_solve_rates.png'
        fig.savefig(output, dpi=180)
        plt.close(fig)
        print(output)
        return
    conditions = sorted(
        {row['condition'] for row in rows},
        key=lambda condition: float('inf') if condition == 'uniform' else int(condition),
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    policies = [('ppo', '-o'), ('random', '--o')]
    for policy, style in policies:
        for ax, split in zip(axes, ['train', 'test']):
            groups = []
            for condition in conditions:
                group = [
                    float(row['solve_rate'])
                    for row in rows
                    if row['condition'] == condition
                    and row['policy'] == policy
                    and (
                        row['split'] == split
                        or split == 'train' and row['split'] == 'train_reference'
                    )
                ]
                groups.append(group)
            means = [np.mean(group) for group in groups]
            low_values = [np.min(group) for group in groups]
            high_values = [np.max(group) for group in groups]
            x_values = np.arange(len(conditions))
            ax.plot(x_values, means, style, label=policy)
            ax.fill_between(x_values, low_values, high_values, alpha=.15)
            ax.set_xticks(x_values, conditions)
            ax.set(
                title=f'{split.title()} starts',
                xlabel='Number of distinct training starts',
                ylabel='Solve rate',
                ylim=(-.03, 1.03),
            )
            ax.legend()
            ax.grid(alpha=.2)
    fig.tight_layout()
    solve_rates_path = root / 'solve_rates.png'
    fig.savefig(solve_rates_path, dpi=180)
    plt.close(fig)
    print(solve_rates_path)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for condition in conditions:
        training_returns = []
        validation_rates = []
        step_grids = []
        runs = sorted((root / f'starts-{condition}').glob('seed-*'))
        for run in runs:
            with (run / 'validation.csv').open() as source:
                checkpoints = list(csv.DictReader(source))
            steps = np.array([int(row['environment_steps']) for row in checkpoints])
            validation_rates.append(
                [float(row['solve_rate']) for row in checkpoints]
            )
            step_grids.append(steps)
            with (run / 'training.monitor.csv').open() as source:
                episodes = list(
                    csv.DictReader(
                        line for line in source if not line.startswith('#')
                    )
                )
            episode_ends = np.cumsum([int(row['l']) for row in episodes])
            rewards = np.array([float(row['r']) for row in episodes])
            means = []
            for t in steps[1:]:
                episode_count = int(np.searchsorted(episode_ends, t, side='right'))
                if episode_count:
                    start = max(0, episode_count - 20)
                    mean_return = float(np.mean(rewards[start:episode_count]))
                else:
                    mean_return = np.nan
                means.append(mean_return)
            training_returns.append(means)
        if not all(
            np.array_equal(step_grids[0], grid)
            for grid in step_grids
        ):
            raise ValueError('Runs have different evaluation checkpoints; compare equal budgets and intervals')
        plot_data = [
            (axes[0], np.asarray(training_returns), step_grids[0][1:]),
            (axes[1], np.asarray(validation_rates), step_grids[0]),
        ]
        for ax, values, x_values in plot_data:
            ax.plot(
                x_values,
                np.mean(values, axis=0),
                label=f'{condition} starts',
            )
            ax.fill_between(
                x_values,
                np.min(values, axis=0),
                np.max(values, axis=0),
                alpha=.15,
            )
            ax.set_xlabel('Training environment steps')
            ax.grid(alpha=.2)
            ax.legend()
    axes[0].set(
        title='Sampled training policy',
        ylabel='Return: latest 20 completed episodes',
    )
    axes[1].set(
        title='Frozen validation policy',
        ylabel='Solve rate',
        ylim=(-.03, 1.03),
    )
    fig.tight_layout()
    learning_curves_path = root / 'learning_curves.png'
    fig.savefig(learning_curves_path, dpi=180)
    plt.close(fig)
    print(learning_curves_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)

    prepare_parser = subparsers.add_parser(
        'prepare',
        help='Save disjoint unsolved pose banks',
    )
    prepare_parser.add_argument('--puzzle', default='single')
    prepare_parser.add_argument('--seed', type=int, default=2026)
    prepare_parser.add_argument('--train-count', type=int, default=128)
    prepare_parser.add_argument('--validation-count', type=int, default=16)
    prepare_parser.add_argument('--test-count', type=int, default=64)
    prepare_parser.add_argument('--output', default='experiments/single-splits.json')
    prepare_parser.set_defaults(func=prepare)

    prepare_scenes_parser = subparsers.add_parser(
        'prepare-scenes',
        help='Prepare fixed validation and test banks of randomized scenes',
    )
    prepare_scenes_parser.add_argument('--boxes', type=int, required=True)
    prepare_scenes_parser.add_argument('--mirrors', type=int, required=True)
    prepare_scenes_parser.add_argument('--seed', type=int, default=2026)
    prepare_scenes_parser.add_argument('--validation-count', type=int, default=32)
    prepare_scenes_parser.add_argument('--test-count', type=int, default=128)
    prepare_scenes_parser.add_argument('--output', required=True)
    prepare_scenes_parser.set_defaults(func=prepare_scenes)

    train_parser = subparsers.add_parser(
        'train',
        help='Train fixed-bank diversity conditions and optionally online uniform starts',
    )
    train_parser.add_argument('--splits', default='experiments/single-splits.json')
    train_parser.add_argument('--sizes', default='1,16,128')
    train_parser.add_argument('--seeds', default='0,1,2')
    train_parser.add_argument('--timesteps', type=int, default=131072)
    train_parser.add_argument('--rollout-steps', type=int, default=1024)
    train_parser.add_argument('--batch-size', type=int, default=64)
    train_parser.add_argument('--eval-interval', type=int, default=16384)
    train_parser.add_argument('--horizon', type=int, default=100)
    train_parser.add_argument('--shaping-scale', type=float, default=1.0)
    train_parser.add_argument('--invalid-cost', type=float, default=0.1)
    train_parser.add_argument('--bank-sampling', choices=('prefix', 'random'), default='prefix')
    train_parser.add_argument('--bank-seed', type=int, default=61000)
    train_parser.add_argument('--output', default='experiments/runs')
    train_parser.set_defaults(func=train)

    train_scenes_parser = subparsers.add_parser(
        'train-scenes',
        help='Train PPO while generating a fresh scene at every episode reset',
    )
    train_scenes_parser.add_argument('--splits', required=True)
    train_scenes_parser.add_argument('--seeds', default='0,1,2')
    train_scenes_parser.add_argument('--timesteps', type=int, default=131072)
    train_scenes_parser.add_argument('--rollout-steps', type=int, default=1024)
    train_scenes_parser.add_argument('--batch-size', type=int, default=64)
    train_scenes_parser.add_argument('--eval-interval', type=int, default=16384)
    train_scenes_parser.add_argument('--horizon', type=int, default=100)
    train_scenes_parser.add_argument('--shaping-scale', type=float, default=1.0)
    train_scenes_parser.add_argument('--output', default='experiments/runs-progression')
    train_scenes_parser.set_defaults(func=train_scenes)

    evaluate_parser = subparsers.add_parser(
        'evaluate',
        help='Evaluate each chosen checkpoint and random baseline once on held-out poses',
    )
    evaluate_parser.add_argument('--runs', default='experiments/runs')
    evaluate_parser.set_defaults(func=evaluate)

    evaluate_scenes_parser = subparsers.add_parser(
        'evaluate-scenes',
        help='Evaluate randomized-scene checkpoints on frozen validation and test banks',
    )
    evaluate_scenes_parser.add_argument('--runs', default='experiments/runs-progression')
    evaluate_scenes_parser.set_defaults(func=evaluate_scenes)

    render_parser = subparsers.add_parser(
        'render',
        help='Export standalone HTML playback, SVG and rollout JSON',
    )
    render_parser.add_argument('--run')
    render_parser.add_argument(
        '--split',
        choices=['train', 'validation', 'test'],
        default='test',
    )
    render_parser.add_argument('--index', type=int, default=0)
    render_parser.add_argument('--puzzle', default='single')
    render_parser.add_argument('--seed', type=int, default=0)
    render_parser.add_argument('--output', default='artifacts/playback.html')
    render_parser.set_defaults(func=render)

    plot_parser = subparsers.add_parser(
        'plot',
        help='Plot training-start versus test solve rates across training seeds',
    )
    plot_parser.add_argument('--runs', default='experiments/runs')
    plot_parser.set_defaults(func=plot)

    args = parser.parse_args(argv)
    args.func(args)

if __name__=='__main__':
    main()
