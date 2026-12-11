"""Compare distinct-mirror reflection bonuses for randomized two-mirror starts."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from _project import source_path
import two_mirror_baseline as baseline
from optics_env import ContinuousOpticsEnv

SETTINGS = {
    '0_control': {'reflection_bonus': 0.0},
    '1_bonus_0_1': {'reflection_bonus': 0.1},
    '2_bonus_0_5': {'reflection_bonus': 0.5},
    '3_bonus_1_0': {'reflection_bonus': 1.0},
}
CONDITION = '4_random_position_random_angle'


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rollout(poses, model, env_config, seed):
    env = ContinuousOpticsEnv(baseline.PUZZLE, **env_config)
    rows = []
    try:
        for index, pose in enumerate(poses):
            obs, _ = env.reset(seed=10000 + index, options={'mirror_poses': pose})
            start = env.mirror_poses.copy()
            rng = np.random.default_rng(90000 + seed*10000 + index)
            reward_sum = translation = rotation = penalty = 0.0
            invalid = 0
            reflection_reward = 0.0
            while True:
                action = (rng.uniform(-1, 1, env.action_space.shape).astype(np.float32)
                          if model is None else model.predict(obs, deterministic=True)[0])
                obs, reward, terminated, truncated, info = env.step(action)
                reward_sum += reward
                translation += info['translation']
                rotation += info['rotation']
                penalty += info['movement_penalty']
                invalid += not info['action_valid']
                reflection_reward += info['reflection_reward']
                if terminated or truncated:
                    break
            displacement = float(np.linalg.norm(env.mirror_poses[:, :2]-start[:, :2], axis=1).sum())
            angle_change = float(np.abs((env.mirror_poses[:, 2]-start[:, 2]+np.pi/2) % np.pi - np.pi/2).sum())
            rows.append({'episode': index, 'return': reward_sum, 'solved': int(terminated),
                         'steps': env.steps, 'solve_steps': env.steps if terminated else '',
                         'miss_distance': info['miss_distance'], 'truncated': int(truncated),
                         'invalid_actions': invalid, 'total_translation': translation,
                         'total_rotation_radians': rotation, 'movement_penalty': penalty,
                         'final_displacement': displacement, 'final_angle_change_radians': angle_change,
                         'reflections_final': len(info['reflection_hits']),
                         'mirrors_final': len(set(info['reflection_hits'])),
                         'mirrors_ever': len(info['reflected_mirrors']),
                         'reflection_reward': reflection_reward})
    finally:
        env.close()
    return rows


def summary(rows):
    solved = [row for row in rows if row['solved']]
    def average(key, subset):
        return float(np.mean([row[key] for row in subset])) if subset else None
    return {'episodes': len(rows), 'solve_rate': len(solved)/len(rows),
            'mean_return': average('return', rows), 'mean_episode_steps': average('steps', rows),
            'mean_solve_steps': average('steps', solved),
            'mean_translation': average('total_translation', rows),
            'mean_rotation_radians': average('total_rotation_radians', rows),
            'mean_translation_solved': average('total_translation', solved),
            'mean_rotation_radians_solved': average('total_rotation_radians', solved),
            'mean_final_displacement': average('final_displacement', rows),
            'mean_final_angle_change_radians': average('final_angle_change_radians', rows),
            'mean_invalid_actions': average('invalid_actions', rows),
            'mean_miss_distance': average('miss_distance', rows),
            'mean_mirrors_ever': average('mirrors_ever', rows),
            'both_mirrors_ever_rate': sum(r['mirrors_ever'] == 2 for r in rows)/len(rows),
            'both_mirrors_final_solved_rate': (sum(r['mirrors_final'] == 2 for r in solved)/len(solved) if solved else None),
            'mean_final_reflections_solved': average('reflections_final', solved)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='experiments/runs-reflection-bonuses')
    parser.add_argument('--banks-from', type=Path, default=Path('experiments/runs-movement-penalties'))
    parser.add_argument('--seeds', default='0,1,2,3,4')
    parser.add_argument('--timesteps', type=int, default=262144)
    parser.add_argument('--eval-interval', type=int, default=16384)
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(',')]
    if not seeds or len(seeds) != len(set(seeds)) or args.timesteps < 1024 or args.timesteps % 1024 or args.eval_interval < 1:
        parser.error('Use distinct seeds, positive eval interval and timesteps divisible by 1024')
    source_manifest = json.loads((args.banks_from / 'manifest.json').read_text())
    bank_bytes = (args.banks_from / 'banks.json').read_bytes()
    if hashlib.sha256(bank_bytes).hexdigest() != source_manifest['bank_sha256']:
        raise ValueError('Source banks do not match their recorded hash')
    if source_manifest['puzzle'] != json.loads(json.dumps(asdict(baseline.PUZZLE))):
        raise ValueError('Source banks use a different puzzle')
    source_banks = json.loads(bank_bytes)
    own = source_banks['4_high']
    common = source_banks['common_random']
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    # Format also supports policy_viewer without changing the original banks.
    viewer_banks = {name: own for name in SETTINGS}
    viewer_banks['common_random'] = common
    write_json(root/'banks.json', viewer_banks)
    common_env = dict(source_manifest['condition_environments']['4_high'])
    env_settings = {name: {**common_env, **costs} for name, costs in SETTINGS.items()}
    source_names = ['experiments/scripts/reflection_bonus_experiment.py',
                    'experiments/scripts/two_mirror_baseline.py', 'src/optics_env.py',
                    'src/optics_experiment.py']
    manifest = {'puzzle': asdict(baseline.PUZZLE), 'conditions': SETTINGS,
                'environment': common_env, 'condition_environments': env_settings,
                'ppo': baseline.PPO_CONFIG, 'training_condition': CONDITION,
                'seeds': seeds, 'timesteps_per_model': args.timesteps,
                'validation_interval': args.eval_interval, 'banks_from': str(args.banks_from),
                'source_bank_sha256': source_manifest['bank_sha256'],
                'bank_sha256': hashlib.sha256((root/'banks.json').read_bytes()).hexdigest(),
                'bonus_definition': 'Each distinct mirror earns its bonus once per episode when it first reflects the beam after an action; the bonus history is included in observations for bonus models.',
                'control_source': str(args.banks_from / '4_high'),
                'checkpoint_selection': 'highest validation solve rate, ties use higher mean penalized return, exact ties keep earliest',
                'source_sha256': {n: hashlib.sha256(source_path(n).read_bytes()).hexdigest()
                                  for n in source_names},
                'software': {n: importlib.metadata.version(n) for n in ['numpy','gymnasium','stable-baselines3','torch']}}
    write_json(root/'manifest.json', manifest)
    summary_rows = []
    for name, costs in SETTINGS.items():
        config = env_settings[name]
        baseline.ENV_CONFIG.clear()
        baseline.ENV_CONFIG.update(config)
        for seed in seeds:
            run = root/name/f'seed-{seed}'
            run.mkdir(parents=True)
            if name == '0_control':
                import shutil
                source_run = args.banks_from / '4_high' / f'seed-{seed}'
                for filename in ('best.zip', 'final.zip', 'best.json', 'runtime.json'):
                    shutil.copyfile(source_run / filename, run / filename)
                selected = PPO.load(run/'best.zip', device='cpu')
                for policy, candidate in [('ppo', selected), ('random', None)]:
                    for split, poses in [('validation', own['validation']), ('test', own['test']), ('common_random_test', common)]:
                        rows = rollout(poses, candidate, config, seed)
                        write_csv(run/f'{policy}-{split}.csv', rows)
                        summary_rows.append({'condition': name, 'seed': seed, 'policy': policy, 'split': split, **costs, **summary(rows)})
                write_csv(root/'summary.csv', summary_rows)
                write_json(root/'summary.json', summary_rows)
                print(f'{name} seed={seed} evaluated saved control', flush=True)
                continue
            env = Monitor(baseline.StartDistributionEnv(baseline.CONDITIONS[CONDITION]),
                          str(run/'training.monitor.csv'), info_keywords=('solved','miss_distance'))
            model = PPO('MlpPolicy', env, seed=seed, verbose=0, **baseline.PPO_CONFIG)
            class Validation(BaseCallback):
                def __init__(self):
                    super().__init__(); self.best=(-1.0, float('-inf')); self.history=[]; self.last=0
                def evaluate(self):
                    metrics=summary(rollout(own['validation'], self.model, config, seed))
                    self.history.append({'steps': self.num_timesteps, **metrics})
                    write_csv(run/'validation.csv', self.history)
                    score=(metrics['solve_rate'], metrics['mean_return'])
                    if score > self.best:
                        self.best=score; self.model.save(run/'best')
                        write_json(run/'best.json', {'steps': self.num_timesteps, **metrics})
                    print(f'{name} seed={seed} steps={self.num_timesteps} validation={metrics["solve_rate"]:.3f}', flush=True)
                def _on_training_start(self): self.evaluate()
                def _on_step(self):
                    if self.num_timesteps-self.last >= args.eval_interval and self.num_timesteps < args.timesteps:
                        self.evaluate(); self.last=self.num_timesteps
                    return True
                def _on_training_end(self): self.evaluate()
            started = time.perf_counter()
            model.learn(total_timesteps=args.timesteps, callback=Validation())
            model.save(run/'final')
            selected = PPO.load(run/'best.zip', device='cpu')
            for policy, candidate in [('ppo', selected), ('random', None)]:
                for split, poses in [('validation', own['validation']), ('test', own['test']), ('common_random_test', common)]:
                    rows = rollout(poses, candidate, config, seed)
                    write_csv(run/f'{policy}-{split}.csv', rows)
                    summary_rows.append({'condition': name, 'seed': seed, 'policy': policy, 'split': split,
                                         **costs, **summary(rows)})
            write_json(run/'runtime.json', {'environment_steps': model.num_timesteps, 'seconds': time.perf_counter()-started})
            write_csv(root/'summary.csv', summary_rows)
            write_json(root/'summary.json', summary_rows)
            env.close()
    print(f'Finished: {root}', flush=True)


if __name__ == '__main__':
    main()
