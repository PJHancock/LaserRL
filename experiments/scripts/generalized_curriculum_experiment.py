"""Compare one-shot PPO, a staged curriculum, and route-teacher warm starts.

The task has two movable mirrors and one randomized rectangular barrier. Every
layout is screened by a geometric argument against direct/one-reflection paths,
then checked for a legal, ray-traced two-reflection witness. Layouts in test
banks are held out from training. See the generated manifest for exact splits.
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

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from _project import source_path
from generalized_scene_generator import GeneralizedRequiredTwoSceneGenerator
from optics_env import ContinuousOpticsEnv
from optics_experiment import puzzle_from_data, rollout_scenes, summarize
from route_teacher_experiment import (PPO_CONFIG, ENV_CONFIG, SCALES, action_to,
    behavior_clone, route_to_witness, sample_legal)

CONDITIONS = ('one_shot', 'curriculum', 'route_bc_curriculum')
STAGES = ('fixed_near', 'random_endpoints_near', 'random_endpoints_random')


def near_witness(env, rng):
    for _ in range(10000):
        pose = np.asarray(env.puzzle.solution).copy()
        pose[:, :2] += rng.uniform(-.025, .025, size=(2, 2))
        pose[:, 2] += rng.uniform(-.16, .16, size=2)
        try:
            pose = env.validate_poses(pose)
        except ValueError:
            continue
        if not env.trace_beam(pose)['solved']:
            return pose
    raise RuntimeError('Could not sample an unsolved near-witness pose')


def build_bank(count, seed, randomized):
    rng = np.random.default_rng(seed)
    generator = GeneralizedRequiredTwoSceneGenerator(randomize_endpoints=randomized)
    bank, fingerprints = [], set()
    while len(bank) < count:
        puzzle = generator(rng)
        env = ContinuousOpticsEnv(puzzle, **ENV_CONFIG)
        fingerprint = puzzle.fingerprint
        if fingerprint in fingerprints:
            continue
        fingerprints.add(fingerprint)
        starts = {
            'near': near_witness(env, rng).tolist(),
            'random': sample_legal(env, rng).tolist(),
        }
        bank.append({'puzzle': asdict(puzzle), 'starts': starts,
                     'certificate': 'barrier height exceeds the maximum source-ray-to-target-circle crossing before the barrier'})
    return bank, generator


def build_demo_data(count, seed, max_attempt_factor=20):
    rng = np.random.default_rng(seed)
    observations, actions, lengths, saved_routes = [], [], [], []
    generator = GeneralizedRequiredTwoSceneGenerator(randomize_endpoints=True)
    attempts = 0
    while len(lengths) < count and attempts < count * max_attempt_factor:
        attempts += 1
        puzzle = generator(rng)
        env = ContinuousOpticsEnv(puzzle, **ENV_CONFIG)
        start = sample_legal(env, rng)
        route = route_to_witness(env, start, rng=rng, max_iterations=3500)
        if route is None or not route or len(route) > ENV_CONFIG['max_steps']:
            continue
        obs, _ = env.reset(seed=int(rng.integers(2**32-1)),
                           options={'puzzle': puzzle, 'mirror_poses': start})
        local_obs, local_actions = [], []
        for target in route:
            action = action_to(env.mirror_poses, target)
            local_obs.append(obs.copy()); local_actions.append(action)
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        if not info['solved']:
            continue
        observations.extend(local_obs); actions.extend(local_actions); lengths.append(len(route))
        saved_routes.append({'puzzle': asdict(puzzle), 'start': start.tolist(),
                             'route': [np.asarray(pose).tolist() for pose in route]})
        if len(lengths) % 10 == 0:
            print(f'route demonstrations {len(lengths)}/{count}', flush=True)
    if len(lengths) != count:
        raise RuntimeError(f'Only planned {len(lengths)}/{count} demonstrations in {attempts} attempts')
    return np.asarray(observations, np.float32), np.asarray(actions, np.float32), lengths, saved_routes


class GeneralizedTrainingEnv(ContinuousOpticsEnv):
    def __init__(self, banks, *, curriculum, **kwargs):
        self.banks, self.curriculum, self.stage = banks, curriculum, (0 if curriculum else 2)
        super().__init__(banks['randomized'][0]['_puzzle'], **kwargs)

    def set_stage(self, stage):
        self.stage = int(np.clip(stage, 0, 2))

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        stage = self.stage if self.curriculum else 2
        bank_name = 'fixed' if stage == 0 else 'randomized'
        bank = self.banks[bank_name]
        episode = bank[int(self.np_random.integers(len(bank)))]
        puzzle = episode['_puzzle']
        start_kind = 'random' if stage == 2 else 'near'
        starts = episode['starts']
        if start_kind == 'random':
            base = ContinuousOpticsEnv(puzzle, **ENV_CONFIG)
            pose = base.sample_poses(self.np_random)
        else:
            pose = starts['near']
        return super().reset(seed=int(self.np_random.integers(2**32-1)),
                             options={'puzzle': puzzle, 'mirror_poses': pose})


def prepare_bank(count, seed, randomized):
    bank, generator = build_bank(count, seed, randomized)
    for episode in bank:
        episode['_puzzle'] = puzzle_from_data(episode['puzzle'])
    return bank, generator


def evaluate(bank, model, seed):
    scenes = [{'puzzle': episode['puzzle'], 'mirror_poses': episode['starts']['random']}
              for episode in bank]
    env = ContinuousOpticsEnv(puzzle_from_data(scenes[0]['puzzle']), **ENV_CONFIG)
    try:
        return rollout_scenes(env, scenes, model, action_seed=91000 + seed * 1000)[0]
    finally:
        env.close()


def write_csv(path, rows):
    if rows:
        with Path(path).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='experiments/runs-generalized-curriculum-v1')
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--timesteps', type=int, default=262144)
    parser.add_argument('--demonstrations', type=int, default=96)
    parser.add_argument('--bc-epochs', type=int, default=40)
    parser.add_argument('--train-layouts', type=int, default=96)
    parser.add_argument('--validation-layouts', type=int, default=24)
    parser.add_argument('--test-layouts', type=int, default=64)
    parser.add_argument('--eval-interval', type=int, default=16384)
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(',')]
    if not seeds or len(set(seeds)) != len(seeds) or args.timesteps < 1024 or args.timesteps % 1024:
        parser.error('Use unique seeds and positive timesteps divisible by 1024')
    if min(args.demonstrations, args.bc_epochs, args.train_layouts,
           args.validation_layouts, args.test_layouts) < 1:
        parser.error('Demo, epoch, and bank counts must be positive')
    root = Path(args.output); root.mkdir(parents=True, exist_ok=False)

    fixed_train, fixed_gen = prepare_bank(args.train_layouts, 94001, False)
    random_train, random_gen = prepare_bank(args.train_layouts, 94002, True)
    validation_fixed, _ = prepare_bank(args.validation_layouts, 94003, False)
    validation_random, _ = prepare_bank(args.validation_layouts, 94004, True)
    validation_random_starts, _ = prepare_bank(args.validation_layouts, 94007, True)
    test_random, _ = prepare_bank(args.test_layouts, 94005, True)
    demos_obs, demos_act, demo_lengths, saved_routes = build_demo_data(args.demonstrations, 94006)
    np.savez_compressed(root / 'demonstrations.npz', observations=demos_obs, actions=demos_act)
    write_json(root / 'route-demonstrations.json', saved_routes)

    def clean(bank):
        return [{k: v for k, v in episode.items() if k != '_puzzle'} for episode in bank]
    bank_data = {'train_fixed': clean(fixed_train), 'train_randomized': clean(random_train),
                 'validation_fixed': clean(validation_fixed), 'validation_randomized': clean(validation_random),
                 'validation_randomized_random': clean(validation_random_starts),
                 'test_randomized': clean(test_random)}
    write_json(root / 'banks.json', bank_data)
    source_files = ['experiments/scripts/generalized_scene_generator.py',
                    'experiments/scripts/generalized_curriculum_experiment.py',
                    'experiments/scripts/route_teacher_experiment.py', 'src/optics_env.py',
                    'src/optics_generation.py', 'src/optics_experiment.py']
    manifest = {
        'format': 'generalized-two-mirror-curriculum-v1',
        'task': '2 mirrors, one randomized rectangular barrier, randomized edge source/heading and target',
        'conditions': {'one_shot': 'PPO trained from the start on random layouts and random legal poses',
                       'curriculum': 'PPO stages fixed endpoints/near starts, randomized endpoints/near starts, then randomized endpoints/random starts',
                       'route_bc_curriculum': 'RRT route demonstrations for BC initialization followed by the same PPO curriculum'},
        'curriculum_stages': [{'name': STAGES[0], 'start_fraction': 0.0},
                              {'name': STAGES[1], 'start_fraction': .33},
                              {'name': STAGES[2], 'start_fraction': .66}],
        'one_bounce_certificate': 'For every possible legal first mirror on the initial source ray before the barrier, the ray from that point to the highest point of the target circle crosses the barrier left face below the barrier top. Direct path is intercepted by the same barrier. Every accepted layout also has an env-validated two-reflection witness.',
        'generator_screening': {'fixed_layout_attempts': fixed_gen.layouts_examined,
                                'random_layout_attempts': random_gen.layouts_examined,
                                'layouts_rejected': fixed_gen.layouts_rejected + random_gen.layouts_rejected},
        'demonstrations': args.demonstrations, 'demonstration_steps': int(len(demos_act)),
        'mean_teacher_route_steps': float(np.mean(demo_lengths)),
        'budgets': {'ppo_steps_per_condition_seed': args.timesteps, 'seeds': seeds},
        'evaluation_banks': {'validation_fixed_near': args.validation_layouts,
                             'validation_randomized_near': args.validation_layouts,
                             'validation_randomized_random': args.validation_layouts,
                             'test_randomized_random': args.test_layouts},
        'ppo': PPO_CONFIG, 'environment': ENV_CONFIG,
        'software': {name: importlib.metadata.version(name) for name in
                     ['numpy', 'gymnasium', 'stable-baselines3', 'torch']},
        'source_sha256': {name: hashlib.sha256(source_path(name).read_bytes()).hexdigest()
                          for name in source_files},
        'banks_sha256': hashlib.sha256((root / 'banks.json').read_bytes()).hexdigest(),
    }
    write_json(root / 'manifest.json', manifest)

    summary, progress = [], []
    train_banks = {'fixed': fixed_train, 'randomized': random_train}
    for condition in CONDITIONS:
        for seed in seeds:
            run = root / condition / f'seed-{seed}'; run.mkdir(parents=True)
            env = Monitor(GeneralizedTrainingEnv(train_banks, curriculum=condition != 'one_shot',
                                                **ENV_CONFIG),
                          str(run / 'training.monitor.csv'), info_keywords=('solved', 'miss_distance'))
            model = PPO('MlpPolicy', env, seed=seed, verbose=0, **PPO_CONFIG)
            if condition == 'route_bc_curriculum':
                losses = behavior_clone(model, demos_obs, demos_act, args.bc_epochs,
                                        PPO_CONFIG['batch_size'], seed)
                write_csv(run / 'behavior-cloning.csv',
                          [{'epoch': i+1, 'mse': loss} for i, loss in enumerate(losses)])

            class Progress(BaseCallback):
                def __init__(self):
                    super().__init__(); self.last_eval = -1
                def record_progress(self):
                    self.last_eval = self.num_timesteps
                    for level, bank in [('fixed_near', validation_fixed),
                                        ('randomized_near', validation_random),
                                        ('randomized_random_validation', validation_random_starts)]:
                        rows = evaluate(bank, self.model, seed)
                        metrics = summarize(rows)
                        item = {'condition': condition, 'seed': seed,
                                'steps': self.num_timesteps, 'evaluation_level': level,
                                **metrics,
                                'mean_invalid_actions': float(np.mean([r['invalid_actions'] for r in rows]))}
                        progress.append(item)
                        write_csv(root / 'progress.csv', progress)
                        if level == 'randomized_random_validation':
                            validation = json.load((run / 'validation.json').open()) if (run / 'validation.json').exists() else []
                            validation.append(item); write_json(run / 'validation.json', validation)
                def _on_step(self):
                    fraction = self.num_timesteps / args.timesteps
                    stage = (2 if fraction >= 2/3 else 1 if fraction >= 1/3 else 0) if condition != 'one_shot' else 2
                    self.training_env.env_method('set_stage', stage)
                    if (self.num_timesteps - self.last_eval >= args.eval_interval
                            and self.num_timesteps < args.timesteps):
                        self.record_progress()
                    return True
                def _on_training_end(self):
                    self.record_progress()

            started = time.perf_counter()
            model.learn(total_timesteps=args.timesteps, callback=Progress())
            model.save(run / 'final')
            model.save(run / 'best')
            write_json(run / 'runtime.json', {'seconds_including_evaluation': time.perf_counter()-started,
                                               'environment_steps': model.num_timesteps})
            best = PPO.load(run / 'final.zip', device='cpu')
            rows = evaluate(test_random, best, seed)
            write_csv(run / 'test.csv', rows)
            result = {'condition': condition, 'seed': seed, **summarize(rows),
                      'mean_invalid_actions': float(np.mean([r['invalid_actions'] for r in rows]))}
            summary.append(result); write_csv(root / 'summary.csv', summary); write_json(root / 'summary.json', summary)
            env.close()
            print(f'{condition} seed={seed} test solve rate={result["solve_rate"]:.3f}', flush=True)
    print(f'Finished: {root}', flush=True)


if __name__ == '__main__':
    main()
