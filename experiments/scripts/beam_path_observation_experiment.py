"""Train one-box/one-mirror PPO models with the current beam path in observation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from _project import source_path
from optics_env import ContinuousOpticsEnv
from optics_experiment import load_scene_splits, puzzle_from_data, rollout_scenes, summarize

PATH_SLOTS = 8
FEATURES_PER_SEGMENT = 9
PPO_CONFIG = {
    'n_steps': 1024,
    'batch_size': 64,
    'learning_rate': 3e-4,
    'gamma': 0.99,
    'n_epochs': 10,
    'device': 'cpu',
}
ENV_CONFIG = {
    'max_steps': 100,
    'gamma': 0.99,
    'shaping_scale': 1.0,
    'max_move': 0.05,
    'max_rotation': math.pi / 12,
    'step_cost': 0.01,
    'success_reward': 10.0,
    'invalid_cost': 0.01,
    'max_reflections': 32,
}


class BeamPathObservationEnv(ContinuousOpticsEnv):
    """Keep the original vector and append a padded encoding of the ray trace."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._base_observation_space = self.observation_space
        extra_size = PATH_SLOTS * FEATURES_PER_SEGMENT + 1  # final value marks truncation
        low = np.concatenate((self._base_observation_space.low, np.zeros(extra_size, dtype=np.float32)))
        high = np.concatenate((self._base_observation_space.high, np.ones(extra_size, dtype=np.float32)))
        self.observation_space = gym.spaces.Box(low, high, dtype=np.float32)

    def _obs(self):
        base = super()._obs()
        trace = getattr(self, 'trace', None)
        path = np.zeros(PATH_SLOTS * FEATURES_PER_SEGMENT + 1, dtype=np.float32)
        if trace is None:
            return np.concatenate((base, path))

        stop_types = {'target': 1, 'obstacle': 2, 'boundary': 3, 'reflection_limit': 3}
        segments = trace['segments']
        hits = trace['hits']
        for index, segment in enumerate(segments[:PATH_SLOTS]):
            offset = index * FEATURES_PER_SEGMENT
            path[offset:offset + 4] = np.asarray(segment, dtype=np.float32).reshape(4)
            path[offset + 4] = 1.0  # active segment
            if index < len(hits):
                path[offset + 5] = 1.0  # this segment ends at a mirror
            else:
                kind = stop_types.get(trace['stop'], 3)
                path[offset + 5 + kind] = 1.0
        path[-1] = float(len(segments) > PATH_SLOTS)
        return np.concatenate((base, path))


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(scenes, model, seed):
    template = puzzle_from_data(scenes[0]['puzzle'])
    env = BeamPathObservationEnv(template, **ENV_CONFIG)
    try:
        return rollout_scenes(env, scenes, model, action_seed=90000 + seed * 10000)[0]
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--splits', default='experiments/scenes-b1-m1.json')
    parser.add_argument('--baseline-runs', default='experiments/runs-progression')
    parser.add_argument('--output', default='experiments/runs-beam-path-observation')
    parser.add_argument('--seeds', default='0,1,2,3,4')
    parser.add_argument('--timesteps', type=int, default=131072)
    parser.add_argument('--eval-interval', type=int, default=16384)
    args = parser.parse_args()

    generator, data = load_scene_splits(args.splits)
    if generator.box_count != 1 or generator.mirror_count != 1:
        parser.error('This first comparison is specifically for one box and one mirror')
    seeds = [int(value) for value in args.seeds.split(',')]
    if not seeds or len(seeds) != len(set(seeds)):
        parser.error('Use a nonempty list of distinct seeds')
    if args.timesteps < PPO_CONFIG['n_steps'] or args.timesteps % PPO_CONFIG['n_steps']:
        parser.error('timesteps must be a positive multiple of 1024')
    if args.eval_interval < 1:
        parser.error('eval-interval must be positive')

    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / 'splits.json', data)
    split_hash = hashlib.sha256((root / 'splits.json').read_bytes()).hexdigest()
    source_files = [
        'experiments/scripts/beam_path_observation_experiment.py',
        'experiments/scripts/_project.py',
        'src/optics_env.py',
        'src/optics_generation.py',
        'src/optics_experiment.py',
    ]
    write_json(root / 'manifest.json', {
        'format': 'beam-path-observation-ablation-v1',
        'condition': 'one box, one mirror, fresh box layout each episode; source and goal fixed as in the original progression run',
        'observation': {
            'base': 'existing normalized source, target, mirror, obstacle, and remaining-time vector',
            'beam_path': f'first {PATH_SLOTS} traced segments; each has start/end xy, active mask, and one-hot endpoint type (mirror, target, obstacle, or boundary/reflection limit); final overflow flag',
            'reward_unchanged': True,
        },
        'environment': ENV_CONFIG,
        'ppo': PPO_CONFIG,
        'seeds': seeds,
        'timesteps_per_model': args.timesteps,
        'validation_interval': args.eval_interval,
        'validation_count': len(data['validation']),
        'test_count': len(data['test']),
        'split_sha256': split_hash,
        'prior_baseline': {
            'run': str(Path(args.baseline_runs) / 'boxes-1-mirrors-1'),
            'reported_mean_test_solve_rate_percent': 79.1,
            'seeds': [0, 1, 2, 3, 4],
        },
        'source_sha256': {
            name: hashlib.sha256(source_path(name).read_bytes()).hexdigest()
            for name in source_files
        },
    })

    all_test_rows = []
    for seed in seeds:
        run = root / 'boxes-1-mirrors-1' / f'seed-{seed}'
        run.mkdir(parents=True)
        template = generator(np.random.default_rng(seed + 1_000_003))
        train_env = Monitor(
            BeamPathObservationEnv(template, scene_generator=generator, **ENV_CONFIG),
            str(run / 'training.monitor.csv'),
            info_keywords=('solved', 'miss_distance', 'scene_fingerprint'),
        )
        model = PPO('MlpPolicy', train_env, seed=seed, verbose=1, **PPO_CONFIG)

        class Validation(BaseCallback):
            def __init__(self):
                super().__init__()
                self.best = (-1.0, float('-inf'))
                self.history = []
                self.last = 0

            def evaluate(self):
                stats = summarize(evaluate(data['validation'], self.model, seed))
                self.history.append({'environment_steps': self.num_timesteps, **stats})
                write_csv(run / 'validation.csv', self.history)
                score = (stats['solve_rate'], stats['mean_return'])
                if score > self.best:
                    self.best = score
                    self.model.save(run / 'best')
                    write_json(run / 'best.json', {'environment_steps': self.num_timesteps, **stats})
                print(f'beam_path seed={seed} steps={self.num_timesteps} '
                      f'validation={stats["solve_rate"]:.3f}', flush=True)

            def _on_training_start(self):
                self.evaluate()

            def _on_step(self):
                if self.num_timesteps - self.last >= args.eval_interval and self.num_timesteps < args.timesteps:
                    self.evaluate()
                    self.last = self.num_timesteps
                return True

            def _on_training_end(self):
                self.evaluate()

        started = time.perf_counter()
        try:
            model.learn(total_timesteps=args.timesteps, callback=Validation())
            model.save(run / 'final')
            best = PPO.load(run / 'best.zip', device='cpu')
            rows = evaluate(data['test'], best, seed)
            write_csv(run / 'ppo-test.csv', rows)
            stats = summarize(rows)
            all_test_rows.append({'condition': 'beam_path', 'seed': seed, 'policy': 'ppo', 'split': 'test', **stats})
            write_json(root / 'summary.json', all_test_rows)
            write_csv(root / 'summary.csv', all_test_rows)
            write_json(run / 'runtime.json', {
                'environment_steps': model.num_timesteps,
                'seconds': time.perf_counter() - started,
            })
            print(f'beam_path seed={seed} test={stats["solve_rate"]:.3f}', flush=True)
        except Exception as error:
            write_json(run / 'failure.json', {
                'error': str(error),
                'environment_steps': model.num_timesteps,
                'seconds': time.perf_counter() - started,
            })
            raise
        finally:
            train_env.close()

    prior = json.loads((Path(args.baseline_runs) / 'summary.json').read_text())
    baseline_rows = [
        row for row in prior
        if row.get('condition') == 'boxes-1-mirrors-1'
        and row.get('policy') == 'ppo'
        and row.get('split') == 'test'
        and row.get('training_seed') in seeds
    ]
    if baseline_rows:
        base = [float(row['solve_rate']) for row in baseline_rows]
        enhanced = [float(row['solve_rate']) for row in all_test_rows]
        paired = {int(row['training_seed']): float(row['solve_rate']) for row in baseline_rows}
        differences = [row['solve_rate'] - paired[row['seed']] for row in all_test_rows if row['seed'] in paired]
        write_json(root / 'comparison.json', {
            'baseline_run': str(Path(args.baseline_runs) / 'boxes-1-mirrors-1'),
            'baseline_test_mean': float(np.mean(base)),
            'beam_path_test_mean': float(np.mean(enhanced)),
            'mean_paired_difference': float(np.mean(differences)) if differences else None,
            'paired_differences_by_seed': {str(row['seed']): row['solve_rate'] - paired[row['seed']]
                                           for row in all_test_rows if row['seed'] in paired},
            'baseline_seed_count': len(base),
            'beam_path_seed_count': len(enhanced),
        })
    print(f'Finished beam-path observation run: {root}', flush=True)


if __name__ == '__main__':
    main()
