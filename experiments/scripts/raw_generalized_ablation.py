"""Train the raw-coordinate arm matched to canonicalized generalized DAgger."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from _project import source_path
from canonicalized_generalized_dagger import (
    RandomizedCanonicalTrainEnv, stats,
)
from optics_env import ContinuousOpticsEnv
from optics_experiment import puzzle_from_data, rollout_scenes
from route_teacher_experiment import PPO_CONFIG, behavior_clone, write_csv, write_json
from symmetry import inverse_transform_action, transform_observation


def evaluate(scenes, model, seed):
    env = ContinuousOpticsEnv(puzzle_from_data(scenes[0]['puzzle']), **ENV_CONFIG)
    try:
        return rollout_scenes(env, scenes, model,
                              action_seed=711000 + seed * 1000)[0]
    finally:
        env.close()


from route_teacher_experiment import ENV_CONFIG


def write_episode_rows(path, rows, seed):
    write_csv(path, [{'seed': seed, **row} for row in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--canonical-run', type=Path,
                        default=Path('experiments/runs-canonical-generalized-dagger-v1'))
    parser.add_argument('--source-run', type=Path,
                        default=Path('experiments/runs-route-teacher-dagger-v2'))
    parser.add_argument('--output', type=Path,
                        default=Path('experiments/runs-raw-generalized-dagger-v1'))
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--steps', type=int, default=524288)
    parser.add_argument('--eval-interval', type=int, default=32768)
    parser.add_argument('--correction-epochs', type=int, default=15)
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(',')]
    if (not seeds or len(set(seeds)) != len(seeds) or args.steps < 1024
            or args.steps % 1024 or args.correction_epochs < 1
            or args.eval_interval < 1):
        parser.error('Use unique seeds, positive correction epochs/eval interval, and steps divisible by 1024')
    canonical_root = args.canonical_run
    banks = json.loads((canonical_root / 'banks.json').read_text())
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(canonical_root / 'banks.json', output / 'banks.json')
    manifest = {
        'format': 'raw-generalized-ablation-v1',
        'task': 'same randomized certified layouts, starts, validation/test banks, and D4 orientations as canonicalized generalized DAgger',
        'representation': 'raw world-coordinate observations and actions; no canonicalizing wrapper',
        'paired_canonical_run': str(canonical_root),
        'initial_checkpoint_run': str(args.source_run),
        'demonstrations': 'the exact saved generalized DAgger correction states/actions per seed, transformed from canonical coordinates into uniformly sampled D4 world orientations; labels and counts are otherwise unchanged',
        'ppo_training': 'fresh certified generalized layout and unsolved random legal mirror start on each reset; random D4 orientation; raw observation/action coordinates',
        'training_steps': {'initial_phase_per_seed': args.steps,
                           'continuation_1_per_seed': args.steps,
                           'continuation_2_per_seed': {'seed-2': args.steps}},
        'seeds': seeds,
        'validation_base_layouts': len(banks['validation']) // 8,
        'test_base_layouts': len(banks['test']) // 8,
        'symmetries_per_layout': 8,
        'checkpoint_selection': 'Highest solve rate on the paired validation bank; test scenes do not select checkpoints.',
        'correction_epochs_per_round': args.correction_epochs,
        'ppo': PPO_CONFIG,
        'environment': ENV_CONFIG,
        'software': {name: importlib.metadata.version(name) for name in
                     ['numpy', 'gymnasium', 'stable-baselines3', 'torch']},
        'source_sha256': {name: hashlib.sha256(source_path(name).read_bytes()).hexdigest()
                          for name in ['experiments/scripts/raw_generalized_ablation.py',
                                       'experiments/scripts/canonicalized_generalized_dagger.py',
                                       'experiments/scripts/generalized_scene_generator.py',
                                       'experiments/scripts/route_teacher_experiment.py',
                                       'src/symmetry.py', 'src/optics_env.py']},
        'banks_sha256': hashlib.sha256((output / 'banks.json').read_bytes()).hexdigest(),
    }
    write_json(output / 'manifest.json', manifest)

    combined_summary, all_progress = [], []
    for seed in seeds:
        run = output / 'raw_generalized_dagger' / f'seed-{seed}'
        run.mkdir(parents=True)
        source_model = PPO.load(args.source_run / 'dagger_ppo' / f'seed-{seed}' / 'best.zip',
                                device='cpu')
        corrections_root = canonical_root / 'canonical_dagger_ppo' / f'seed-{seed}'
        obs_all, actions_all = [], []
        rng = np.random.default_rng(99100 + seed)
        transform_manifest = []
        for round_index in range(1, 4):
            data = np.load(corrections_root / f'dagger-round-{round_index}' / 'corrections.npz')
            canonical_obs = data['observations']
            canonical_actions = data['actions']
            transform_ids = np.arange(len(canonical_obs), dtype=np.int64) % 8
            rng.shuffle(transform_ids)
            raw_obs, raw_actions = [], []
            for observation, action, transform_id in zip(canonical_obs, canonical_actions,
                                                         transform_ids):
                raw_obs.append(transform_observation(observation, int(transform_id), 2, 1))
                raw_actions.append(inverse_transform_action(action, int(transform_id)))
            raw_obs = np.asarray(raw_obs, dtype=np.float32)
            raw_actions = np.asarray(raw_actions, dtype=np.float32)
            obs_all.extend(raw_obs)
            actions_all.extend(raw_actions)
            transform_manifest.extend(transform_ids.tolist())
            round_dir = run / f'dagger-round-{round_index}'
            round_dir.mkdir()
            np.savez_compressed(round_dir / 'corrections.npz',
                                observations=raw_obs, actions=raw_actions,
                                transform_ids=transform_ids)
            behavior_clone(source_model, np.asarray(obs_all, np.float32),
                           np.asarray(actions_all, np.float32), args.correction_epochs,
                           PPO_CONFIG['batch_size'], seed + round_index + 301)
            print(f'raw DAgger seed={seed} round={round_index} '
                  f'labels={len(raw_obs)} aggregate={len(obs_all)}', flush=True)
        write_json(run / 'correction-transform-summary.json', {
            'labels': len(transform_manifest),
            'counts_by_transform': [transform_manifest.count(index) for index in range(8)],
            'note': 'Each canonical teacher state/action is represented once, under a balanced D4 world transform.'})

        initial_validation = evaluate(banks['validation'], source_model, seed)
        write_episode_rows(run / 'post-BC-initial-validation.csv', initial_validation, seed)
        best_rate = -1.0

        def train_phase(model, phase_index):
            nonlocal best_rate
            training_env = Monitor(RandomizedCanonicalTrainEnv(**ENV_CONFIG),
                                   str(run / f'training-phase-{phase_index}.monitor.csv'),
                                   info_keywords=('solved', 'miss_distance'))
            model.set_env(training_env)
            starting_timesteps = model.num_timesteps

            class Progress(BaseCallback):
                def __init__(self):
                    super().__init__(); self.last_eval = -1

                def evaluate_checkpoint(self):
                    nonlocal best_rate
                    rows = evaluate(banks['validation'], self.model, seed)
                    record = {'condition': 'raw_generalized_dagger', 'seed': seed,
                              'phase': phase_index,
                              'phase_steps': self.num_timesteps - starting_timesteps,
                              'cumulative_phase_steps': (phase_index - 1) * args.steps
                                                        + self.num_timesteps - starting_timesteps,
                              'environment_steps': self.num_timesteps,
                              **stats(rows)}
                    all_progress.append(record)
                    write_csv(output / 'progress.csv', all_progress)
                    local = [row for row in all_progress if int(row['seed']) == seed]
                    write_csv(run / 'validation.csv', local)
                    self.last_eval = self.num_timesteps - starting_timesteps
                    if record['solve_rate'] > best_rate:
                        best_rate = record['solve_rate']
                        self.model.save(run / 'best')
                        write_json(run / 'best-checkpoint.json', record)
                    print(f'raw validation seed={seed} phase={phase_index} '
                          f'steps={record["phase_steps"]} '
                          f'solve={record["solve_rate"]:.3f} best={best_rate:.3f}', flush=True)

                def _on_step(self):
                    relative = self.num_timesteps - starting_timesteps
                    if relative - self.last_eval >= args.eval_interval and relative < args.steps:
                        self.evaluate_checkpoint()
                    return True

                def _on_training_end(self):
                    self.evaluate_checkpoint()

            started = time.perf_counter()
            model.learn(total_timesteps=args.steps, callback=Progress(),
                        reset_num_timesteps=False, progress_bar=False)
            model.save(run / f'phase-{phase_index}-final')
            model.save(run / 'final')
            write_json(run / f'phase-{phase_index}-runtime.json', {
                'seconds_including_validation': time.perf_counter() - started,
                'steps': args.steps})
            training_env.close()

        train_phase(source_model, 1)
        for phase_index in (2, 3):
            if phase_index == 3 and seed != 2:
                continue
            source_model = PPO.load(run / 'best.zip', device='cpu')
            train_phase(source_model, phase_index)

        best = PPO.load(run / 'best.zip', device='cpu')
        rows = evaluate(banks['test'], best, seed)
        write_episode_rows(run / 'test-episodes.csv', rows, seed)
        result = {'condition': 'raw_generalized_dagger', 'seed': seed, **stats(rows)}
        combined_summary.append(result)
        write_csv(output / 'summary.csv', combined_summary)
        write_json(output / 'summary.json', combined_summary)
        print(f'raw held-out test seed={seed} '
              f'solve={result["solve_rate"]:.3f}', flush=True)
    print(f'Finished raw-coordinate ablation: {output}', flush=True)


if __name__ == '__main__':
    main()
