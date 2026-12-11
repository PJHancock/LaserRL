"""Compare one-shot PPO with a staged optics curriculum and witness shaping.

All training tasks use the same two-mirror / one-obstacle observation and action
spaces. The three task levels are: a one-reflection witness, a two-reflection
witness, and a certified layout that cannot be solved with one reflection.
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
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from _project import source_path
from optics_env import ContinuousOpticsEnv, Puzzle, ray_rectangle
from optics_experiment import layout_fingerprint, puzzle_from_data, rollout_scenes, summarize
from optics_generation import RandomSceneGenerator
from required_two_mirror_test import scene as required_two_scene

LEVEL_NAMES = {1: 'one_reflection', 2: 'two_reflection_witness', 3: 'two_reflections_required'}
PPO_CONFIG = {'n_steps': 1024, 'batch_size': 64, 'learning_rate': 3e-4,
              'gamma': .99, 'n_epochs': 10, 'device': 'cpu'}
ENV_CONFIG = {'max_steps': 100, 'gamma': .99, 'shaping_scale': 1.0,
              'max_move': .05, 'max_rotation': np.pi / 12,
              'step_cost': .01, 'success_reward': 10.0,
              'invalid_cost': .01, 'max_reflections': 32}
TOTAL_STEPS_DEFAULT = 262144
STAGE_BOUNDARIES = (65536, 131072)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def direct_ray_is_solved(puzzle):
    origin = np.asarray(puzzle.source, dtype=float)
    direction = np.array([np.cos(puzzle.source_angle), np.sin(puzzle.source_angle)])
    offset = origin - np.asarray(puzzle.target)
    b = float(np.dot(offset, direction))
    c = float(np.dot(offset, offset) - puzzle.target_radius ** 2)
    discriminant = b * b - c
    if discriminant < 0:
        return False
    target_t = -b - np.sqrt(discriminant)
    if target_t < 0:
        return False
    blocker_t = min((ray_rectangle(origin, direction, rect) for rect in puzzle.obstacles), default=np.inf)
    return target_t <= blocker_t


def one_reflection_scene(rng):
    generator = RandomSceneGenerator(box_count=1, mirror_count=1)
    for _ in range(500):
        single = generator(rng)
        if direct_ray_is_solved(single):
            continue
        for _ in range(1000):
            spare = (float(rng.uniform(.12, .88)), float(rng.uniform(.12, .88)),
                     float(rng.uniform(0, np.pi)))
            puzzle = Puzzle(name='one-reflection', source=single.source,
                            source_angle=single.source_angle, target=single.target,
                            target_radius=single.target_radius,
                            mirror_length=single.mirror_length,
                            solution=(single.solution[0], spare), obstacles=single.obstacles)
            try:
                env = ContinuousOpticsEnv(puzzle, **ENV_CONFIG)
                witness = env.validate_poses(puzzle.solution)
            except ValueError:
                continue
            trace = env.trace_beam(witness)
            if trace['solved'] and trace['hits'] == [0]:
                return puzzle
    raise RuntimeError('Could not construct a one-reflection scene')


def task_scene(level, rng):
    if level == 1:
        return one_reflection_scene(rng)
    if level == 2:
        return RandomSceneGenerator(box_count=1, mirror_count=2)(rng)
    if level == 3:
        return required_two_scene(rng)
    raise ValueError(f'Unknown task level: {level}')


def make_bank(level, count, seed):
    rng = np.random.default_rng(seed)
    rows, fingerprints = [], set()
    attempts = 0
    while len(rows) < count:
        attempts += 1
        if attempts > count * 20:
            raise RuntimeError(f'Could not build enough unique level-{level} scenes')
        puzzle = task_scene(level, rng)
        fingerprint = layout_fingerprint(puzzle)
        if fingerprint in fingerprints:
            continue
        fingerprints.add(fingerprint)
        env = ContinuousOpticsEnv(puzzle, **ENV_CONFIG)
        pose = env.sample_poses(rng)
        rows.append({'level': level, 'puzzle': asdict(puzzle), 'mirror_poses': pose.tolist()})
    return rows


class TaskMixEnv(gym.Env):
    """Fixed-space episodic task sampler with staged or one-shot task selection."""
    metadata = {'render_modes': []}

    def __init__(self, mode, heuristic=False, total_steps=TOTAL_STEPS_DEFAULT):
        super().__init__()
        self.mode, self.heuristic, self.total_steps = mode, heuristic, total_steps
        self.template = required_two_scene(np.random.default_rng(1))
        self.env = ContinuousOpticsEnv(self.template, **ENV_CONFIG)
        self.observation_space, self.action_space = self.env.observation_space, self.env.action_space
        self.transitions = 0
        self.level = 3
        self.active_witness_count = 2

    def _choose_level(self):
        if self.mode == 'one_shot':
            return int(self.np_random.choice([1, 2, 3], p=[.25, .25, .50]))
        if self.transitions < STAGE_BOUNDARIES[0]:
            return 1
        if self.transitions < STAGE_BOUNDARIES[1]:
            return 2
        return int(self.np_random.choice([1, 2, 3], p=[.25, .25, .50]))

    def _potential(self):
        solution = np.asarray(self.env.puzzle.solution, dtype=float)
        current = self.env.mirror_poses
        total = 0.0
        for i in range(self.active_witness_count):
            position_error = float(np.linalg.norm(current[i, :2] - solution[i, :2]))
            angle_delta = (current[i, 2] - solution[i, 2] + np.pi / 2) % np.pi - np.pi / 2
            total += position_error + .05 * abs(float(angle_delta))
        return -total

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.level = self._choose_level()
        self.active_witness_count = 1 if self.level == 1 else 2
        puzzle = task_scene(self.level, self.np_random)
        observation, info = self.env.reset(
            seed=int(self.np_random.integers(0, 2**32 - 1)),
            options={'puzzle': puzzle},
        )
        info['level'] = self.level
        return observation, info

    def step(self, action):
        old_potential = self._potential() if self.heuristic else 0.0
        observation, reward, terminated, truncated, info = self.env.step(action)
        if self.heuristic:
            new_potential = 0.0 if terminated else self._potential()
            reward += ENV_CONFIG['gamma'] * new_potential - old_potential
        self.transitions += 1
        info['level'] = self.level
        return observation, reward, terminated, truncated, info

    def close(self):
        self.env.close()


def evaluate_bank(bank, model, seed):
    puzzle = puzzle_from_data(bank[0]['puzzle'])
    env = ContinuousOpticsEnv(puzzle, **ENV_CONFIG)
    try:
        rows, _ = rollout_scenes(env, bank, model, action_seed=90000 + seed * 1000)
        return rows
    finally:
        env.close()


def bank_stats(bank, model, seed):
    rows = evaluate_bank(bank, model, seed)
    return {**summarize(rows),
            'mean_invalid_actions': float(np.mean([row['invalid_actions'] for row in rows]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='experiments/runs-curriculum-study')
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--timesteps', type=int, default=TOTAL_STEPS_DEFAULT)
    parser.add_argument('--validation-count', type=int, default=32)
    parser.add_argument('--test-count', type=int, default=64)
    parser.add_argument('--eval-interval', type=int, default=16384)
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(',')]
    if (not seeds or len(set(seeds)) != len(seeds) or args.timesteps < 2048
            or args.timesteps % 1024 or args.timesteps < STAGE_BOUNDARIES[1]
            or args.validation_count < 2 or args.test_count < 2 or args.eval_interval < 1024):
        parser.error('Use distinct seeds, timesteps divisible by 1024 and >=131072, and valid bank sizes')
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)

    banks = {'validation': {}, 'test': {}}
    for level in LEVEL_NAMES:
        banks['validation'][str(level)] = make_bank(level, args.validation_count, 61000 + level)
        banks['test'][str(level)] = make_bank(level, args.test_count, 62000 + level)
    write_json(root / 'banks.json', banks)
    source_files = ['experiments/scripts/curriculum_experiment.py', 'src/optics_env.py',
                    'src/optics_generation.py', 'experiments/scripts/required_two_mirror_test.py',
                    'src/optics_experiment.py']
    manifest = {
        'format': 'curriculum-study-v1', 'levels': LEVEL_NAMES,
        'level_definitions': {
            '1': 'one-reflection witness; direct beam is verified not to solve',
            '2': 'two-reflection witness from the randomized scene generator; minimum count is not certified',
            '3': 'geometrically certified scene requiring both mirrors',
        },
        'conditions': {
            'one_shot': 'from step zero, sample levels 1/2/3 with probabilities .25/.25/.50; random legal starts',
            'curriculum': '0-65536 level 1; 65536-131072 level 2; final phase mixture .25/.25/.50; random legal starts',
            'curriculum_witness_potential': 'same task schedule plus potential shaping toward the verified witness',
        },
        'heuristic': 'Phi=-sum(position_error + 0.05*shortest_angle_error) over required witness mirrors; add gamma*Phi(next)-Phi(current); terminal Phi=0; witness excluded from observation',
        'training_budget_per_model': args.timesteps, 'seeds': seeds,
        'ppo': PPO_CONFIG, 'environment': ENV_CONFIG,
        'stage_boundaries': [min(x, args.timesteps) for x in STAGE_BOUNDARIES],
        'validation_count_per_level': args.validation_count, 'test_count_per_level': args.test_count,
        'selection': 'checkpoints retained every evaluation interval; final checkpoint reported alongside stage checkpoints',
        'software': {name: importlib.metadata.version(name) for name in
                     ['numpy', 'gymnasium', 'stable-baselines3', 'torch']},
        'source_sha256': {name: hashlib.sha256(source_path(name).read_bytes()).hexdigest()
                          for name in source_files},
        'test_note': 'Fresh layout seeds, but one policy rollout per test scene; interpret small differences cautiously.',
    }
    write_json(root / 'manifest.json', manifest)

    conditions = [('one_shot', False), ('curriculum', False), ('curriculum_witness_potential', True)]
    all_metrics = []
    for condition, heuristic in conditions:
        for seed in seeds:
            run = root / condition / f'seed-{seed}'
            run.mkdir(parents=True)
            env = Monitor(TaskMixEnv(condition if condition == 'one_shot' else 'curriculum',
                                     heuristic=heuristic, total_steps=args.timesteps),
                          str(run / 'training.monitor.csv'), info_keywords=('solved', 'miss_distance', 'level'))
            model = PPO('MlpPolicy', env, seed=seed, verbose=0, **PPO_CONFIG)
            history = []

            class Validation(BaseCallback):
                def __init__(self):
                    super().__init__()
                    self.last = 0

                def evaluate(self, checkpoint_name=None):
                    row = {'steps': self.num_timesteps, 'stage':
                           (1 if self.num_timesteps <= STAGE_BOUNDARIES[0] else
                            2 if self.num_timesteps <= STAGE_BOUNDARIES[1] else 3)}
                    rates = []
                    for level in LEVEL_NAMES:
                        stats = bank_stats(banks['validation'][str(level)], self.model, seed)
                        rates.append(stats['solve_rate'])
                        row[f'level_{level}_solve_rate'] = stats['solve_rate']
                        row[f'level_{level}_mean_return'] = stats['mean_return']
                        row[f'level_{level}_mean_miss_distance'] = stats['mean_miss_distance']
                    row['macro_solve_rate'] = float(np.mean(rates))
                    history.append(row)
                    write_csv(run / 'validation.csv', history)
                    if checkpoint_name:
                        self.model.save(run / checkpoint_name)
                    self.model.save(run / f'checkpoint-{self.num_timesteps}')
                    print(f'{condition} seed={seed} steps={self.num_timesteps} '
                          f'levels={[round(v, 3) for v in rates]}', flush=True)

                def _on_training_start(self):
                    self.evaluate('stage-0')

                def _on_step(self):
                    stage_names = {STAGE_BOUNDARIES[0]: 'stage-1', STAGE_BOUNDARIES[1]: 'stage-2'}
                    if self.num_timesteps in stage_names:
                        self.evaluate(stage_names[self.num_timesteps])
                    if self.num_timesteps - self.last >= args.eval_interval and self.num_timesteps < args.timesteps:
                        self.evaluate()
                        self.last = self.num_timesteps
                    return True

                def _on_training_end(self):
                    self.evaluate('final')

            started = time.perf_counter()
            model.learn(total_timesteps=args.timesteps, callback=Validation())
            write_json(run / 'runtime.json', {'environment_steps': model.num_timesteps,
                                               'seconds': time.perf_counter() - started})
            for checkpoint in ['stage-0', 'stage-1', 'stage-2', 'final']:
                path = run / f'{checkpoint}.zip'
                if not path.is_file():
                    continue
                candidate = PPO.load(path, device='cpu')
                for level in LEVEL_NAMES:
                    stats = bank_stats(banks['test'][str(level)], candidate, seed)
                    all_metrics.append({'condition': condition, 'seed': seed,
                                        'checkpoint': checkpoint, 'level': level,
                                        **stats})
                write_csv(root / 'test-summary.csv', all_metrics)
                write_json(root / 'test-summary.json', all_metrics)
            env.close()
    print(f'Finished experiment: {root}', flush=True)


if __name__ == '__main__':
    main()
