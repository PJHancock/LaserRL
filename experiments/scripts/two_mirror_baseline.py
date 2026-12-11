"""Compare four independent PPO models on fixed-geometry two-mirror tasks."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from _project import source_path
from optics_env import ContinuousOpticsEnv, Puzzle
from optics_experiment import rollout, summarize

PUZZLE = Puzzle(name='two-mirror-no-obstacles', obstacles=(),
                solution=((0.30, 0.50, math.pi / 4),
                          (0.30, 0.80, (math.pi / 2 + math.atan2(0.02, 0.50)) / 2)))
FIXED_POSITIONS = ((0.30, 0.50), (0.30, 0.80))
FIXED_ANGLES = (0.0, 0.0)
CONDITIONS = {
    '1_fixed_position_fixed_angle': {'position': 'fixed', 'angle': 'fixed'},
    '2_fixed_position_random_angle': {'position': 'fixed', 'angle': 'random'},
    '3_random_position_fixed_angle': {'position': 'random', 'angle': 'fixed'},
    '4_random_position_random_angle': {'position': 'random', 'angle': 'random'},
}
ENV_CONFIG = dict(max_steps=100, gamma=0.99, shaping_scale=1.0, max_move=0.05,
                  max_rotation=math.pi/12, step_cost=0.01, success_reward=10.0,
                  invalid_cost=0.1, max_reflections=32)
PPO_CONFIG = dict(n_steps=1024, batch_size=64, learning_rate=3e-4, gamma=0.99,
                  n_epochs=10, device='cpu')


def sample_start(env, rng, condition):
    for _ in range(20000):
        xy = np.asarray(FIXED_POSITIONS) if condition['position'] == 'fixed' else rng.uniform(0, 1, size=(2, 2))
        angles = np.asarray(FIXED_ANGLES) if condition['angle'] == 'fixed' else rng.uniform(0, math.pi, size=2)
        try:
            pose = env.validate_poses(np.column_stack((xy, angles)))
        except ValueError:
            continue
        if not env.trace_beam(pose)['solved']:
            return pose
    raise RuntimeError('Could not sample a legal unsolved start')


class StartDistributionEnv(ContinuousOpticsEnv):
    def __init__(self, condition):
        super().__init__(PUZZLE, **ENV_CONFIG)
        self.condition = condition

    def reset(self, *, seed=None, options=None):
        # The fixed pose is legal and unsolved; use it to initialize Gym's RNG.
        super().reset(seed=seed, options={'mirror_poses': np.column_stack((FIXED_POSITIONS, FIXED_ANGLES))})
        pose = sample_start(self, self.np_random, self.condition)
        return super().reset(options={'mirror_poses': pose})


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def csv_write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bank(seed, count, condition):
    rng = np.random.default_rng(seed)
    env = ContinuousOpticsEnv(PUZZLE, **ENV_CONFIG)
    poses = [sample_start(env, rng, condition).tolist() for _ in range(count)]
    env.close()
    return poses


def evaluate(poses, model, seed):
    env = ContinuousOpticsEnv(PUZZLE, **ENV_CONFIG)
    try:
        return rollout(env, poses, model, action_seed=90000+seed*10000)[0]
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='experiments/runs-two-mirror-baseline')
    parser.add_argument('--seeds', default='0,1,2,3,4')
    parser.add_argument('--timesteps', type=int, default=131072)
    parser.add_argument('--eval-interval', type=int, default=16384)
    parser.add_argument('--step-cost', type=float, default=0.01)
    parser.add_argument('--banks-from', type=Path, help='Reuse the exact banks and puzzle from an earlier run')
    args = parser.parse_args()
    seeds = [int(x) for x in args.seeds.split(',')]
    if not seeds or len(seeds) != len(set(seeds)) or args.timesteps < 1024 or args.timesteps % 1024 or args.eval_interval < 1 or not math.isfinite(args.step_cost) or args.step_cost < 0:
        parser.error('Use distinct seeds and timesteps as a positive multiple of 1024')
    ENV_CONFIG['step_cost'] = args.step_cost
    if args.banks_from:
        source_manifest = json.loads((args.banks_from / 'manifest.json').read_text())
        source_banks = args.banks_from / 'banks.json'
        if (source_manifest['puzzle'] != json.loads(json.dumps(asdict(PUZZLE)))
                or source_manifest['conditions'] != CONDITIONS
                or hashlib.sha256(source_banks.read_bytes()).hexdigest() != source_manifest['bank_sha256']):
            raise ValueError('Source banks or puzzle do not match the recorded experiment')
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    if args.banks_from:
        shutil.copyfile(source_banks, root / 'banks.json')
        banks = json.loads((root / 'banks.json').read_text())
    else:
        banks = {}
        for i, (name, spec) in enumerate(CONDITIONS.items()):
            banks[name] = {'validation': bank(10000+i, 64, spec), 'test': bank(20000+i, 128, spec)}
        banks['common_random'] = bank(30000, 128, CONDITIONS['4_random_position_random_angle'])
        json_write(root / 'banks.json', banks)
    source_files = ['experiments/scripts/two_mirror_baseline.py', 'src/optics_env.py',
                    'src/optics_experiment.py']
    manifest = {'puzzle': asdict(PUZZLE), 'conditions': CONDITIONS,
                'fixed_positions': FIXED_POSITIONS, 'fixed_angles_radians': FIXED_ANGLES,
                'start_sampling': 'Independently sample each mirror position and/or angle; reject the entire pair if illegal or already solved.',
                'environment': ENV_CONFIG, 'ppo': PPO_CONFIG, 'seeds': seeds,
                'timesteps_per_model': args.timesteps, 'validation_interval': args.eval_interval,
                'validation_count': 64, 'test_count': 128, 'common_random_test_count': 128,
                'bank_seeds': {'validation': '10000 + condition index', 'test': '20000 + condition index', 'common_random': 30000},
                'banks_from': str(args.banks_from) if args.banks_from else None,
                'checkpoint_selection': 'highest validation solve rate; ties use higher mean return; exact ties keep earliest',
                'fixed_condition_note': 'Validation and test repeat the same training pose; they measure performance on that pose, not generalization.',
                'bank_sha256': hashlib.sha256((root/'banks.json').read_bytes()).hexdigest(),
                'source_sha256': {name: hashlib.sha256(source_path(name).read_bytes()).hexdigest()
                                  for name in source_files},
                'software': {name: importlib.metadata.version(name) for name in ['numpy', 'gymnasium', 'stable-baselines3', 'torch']}}
    json_write(root / 'manifest.json', manifest)
    summary = []
    for name, spec in CONDITIONS.items():
        for seed in seeds:
            run = root / name / f'seed-{seed}'
            run.mkdir(parents=True)
            env = Monitor(StartDistributionEnv(spec), str(run/'training.monitor.csv'), info_keywords=('solved', 'miss_distance'))
            model = PPO('MlpPolicy', env, seed=seed, verbose=0, **PPO_CONFIG)
            class Validation(BaseCallback):
                def __init__(self):
                    super().__init__(); self.best = (-1.0, float('-inf')); self.history = []; self.last = 0
                def evaluate(self):
                    stats = summarize(evaluate(banks[name]['validation'], self.model, seed))
                    self.history.append({'steps': self.num_timesteps, **stats})
                    csv_write(run/'validation.csv', self.history)
                    score = (stats['solve_rate'], stats['mean_return'])
                    if score > self.best:
                        self.best = score
                        self.model.save(run/'best')
                        json_write(run/'best.json', {'steps': self.num_timesteps, **stats})
                    print(f'{name} seed={seed} steps={self.num_timesteps} validation={stats["solve_rate"]:.3f}', flush=True)
                def _on_training_start(self): self.evaluate()
                def _on_step(self):
                    if self.num_timesteps - self.last >= args.eval_interval and self.num_timesteps < args.timesteps:
                        self.evaluate(); self.last = self.num_timesteps
                    return True
                def _on_training_end(self): self.evaluate()
            started = time.perf_counter()
            model.learn(total_timesteps=args.timesteps, callback=Validation())
            model.save(run/'final')
            best = PPO.load(run/'best.zip', device='cpu')
            for policy, candidate in [('ppo', best), ('random', None)]:
                for split, poses in [('validation', banks[name]['validation']), ('test', banks[name]['test']), ('common_random_test', banks['common_random'])]:
                    rows = evaluate(poses, candidate, seed)
                    csv_write(run/f'{policy}-{split}.csv', rows)
                    summary.append({'condition': name, 'seed': seed, 'policy': policy, 'split': split,
                                    **summarize(rows), 'mean_invalid_actions': float(np.mean([r['invalid_actions'] for r in rows]))})
            json_write(run/'runtime.json', {'environment_steps': model.num_timesteps, 'seconds': time.perf_counter()-started})
            csv_write(root/'summary.csv', summary)
            json_write(root/'summary.json', summary)
            env.close()
    print(f'Finished: {root}', flush=True)


if __name__ == '__main__':
    main()
