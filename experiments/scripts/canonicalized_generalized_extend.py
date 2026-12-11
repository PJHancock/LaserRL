"""Evaluate narrow-family transfer and extend canonical generalized DAgger."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from _project import source_path  # noqa: F401
from canonicalized_generalized_dagger import (
    RandomizedCanonicalTrainEnv, evaluate, stats,
)
from route_teacher_experiment import ENV_CONFIG, PPO_CONFIG, write_csv, write_json
from symmetry import CanonicalizedEnv


def read_rows(path):
    return list(csv.DictReader(Path(path).open(newline=''))) if Path(path).is_file() else []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path,
                        default=Path('experiments/runs-canonical-generalized-dagger-v1'))
    parser.add_argument('--source-run', type=Path,
                        default=Path('experiments/runs-route-teacher-dagger-v2'))
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--additional-steps', type=int, default=524288)
    parser.add_argument('--eval-interval', type=int, default=32768)
    parser.add_argument('--skip-baseline', action='store_true',
                        help='Reuse baseline evaluations already present in the run directory')
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(',')]
    if args.additional_steps < 1024 or args.additional_steps % 1024:
        parser.error('additional steps must be positive and divisible by 1024')
    root = args.run
    banks = json.loads((root / 'banks.json').read_text())
    validation, test = banks['validation'], banks['test']
    base_run = root / 'canonical_dagger_ppo'
    manifest_path = root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['conditions'] = {
        'initial_dagger': 'narrow-family route-teacher DAgger checkpoint before generalized fine-tuning',
        'canonical_generalized_dagger': 'canonicalized generalized DAgger and PPO policy'}
    extension_steps_by_seed = manifest.get('extension_steps_by_seed', {})
    previous_extension_steps = int(manifest.get('extension_steps_per_seed', 0))
    for seed in seeds:
        extension_steps_by_seed[str(seed)] = int(extension_steps_by_seed.get(
            str(seed), previous_extension_steps)
                                                 + args.additional_steps)
    manifest['extension_steps_by_seed'] = extension_steps_by_seed
    write_json(manifest_path, manifest)
    for seed in seeds:
        target = root / 'initial_dagger' / f'seed-{seed}'
        target.mkdir(parents=True, exist_ok=True)
        source = args.source_run / 'dagger_ppo' / f'seed-{seed}'
        for checkpoint in ('best.zip', 'final.zip'):
            if (source / checkpoint).is_file():
                shutil.copyfile(source / checkpoint, target / checkpoint)

    # Baseline transfer is measured once on the exact same held-out bank.
    baseline_rows = read_rows(root / 'initial-dagger-test-episodes.csv')
    baseline_summary = read_rows(root / 'initial-dagger-test-summary.csv')
    if not args.skip_baseline:
        baseline_rows = [row for row in baseline_rows if int(row['seed']) not in seeds]
        baseline_summary = [row for row in baseline_summary if int(row['seed']) not in seeds]
        for seed in seeds:
            model_path = args.source_run / 'dagger_ppo' / f'seed-{seed}' / 'best.zip'
            model = PPO.load(model_path, device='cpu')
            rows = evaluate(test, model, seed)
            run = base_run / f'seed-{seed}'
            write_csv(run / 'initial-dagger-test-episodes.csv', rows)
            baseline_rows.extend([{'method': 'initial_dagger', 'seed': seed, **row} for row in rows])
            baseline_summary.append({'method': 'initial_dagger', 'seed': seed, **stats(rows)})
            print(f'initial DAgger test seed={seed} solve={stats(rows)["solve_rate"]:.3f}', flush=True)
    write_csv(root / 'initial-dagger-test-episodes.csv', baseline_rows)
    write_csv(root / 'initial-dagger-test-summary.csv', baseline_summary)

    extension_progress = read_rows(root / 'extension-progress.csv')
    extension_summary = [row for row in read_rows(root / 'extended-test-summary.csv')
                         if int(row['seed']) not in seeds]
    extended_episode_rows = [row for row in read_rows(root / 'extended-test-episodes.csv')
                             if int(row['seed']) not in seeds]
    for seed in seeds:
        run = base_run / f'seed-{seed}'
        model = PPO.load(run / 'best.zip', device='cpu')
        starting_timesteps = model.num_timesteps
        initial_best = json.loads((run / 'best-checkpoint.json').read_text())
        best_rate = float(initial_best['solve_rate'])
        env = Monitor(CanonicalizedEnv(RandomizedCanonicalTrainEnv(**ENV_CONFIG)),
                      str(run / 'extension-training.monitor.csv'),
                      info_keywords=('solved', 'miss_distance'))
        model.set_env(env)
        last_eval = 0

        class Progress(BaseCallback):
            def __init__(self):
                super().__init__()

            def record_eval(self):
                nonlocal best_rate, last_eval
                rows = evaluate(validation, self.model, seed)
                result = {'method': 'canonical_generalized_dagger_extended',
                          'seed': seed,
                          'additional_steps': self.num_timesteps - starting_timesteps,
                          'total_steps': self.num_timesteps, **stats(rows)}
                extension_progress.append(result)
                write_csv(root / 'extension-progress.csv', extension_progress)
                last_eval = self.num_timesteps - starting_timesteps
                if result['solve_rate'] > best_rate:
                    best_rate = result['solve_rate']
                    self.model.save(run / 'best')
                    write_json(run / 'best-checkpoint.json', result)
                print(f'extension validation seed={seed} '
                      f'steps={result["additional_steps"]} '
                      f'solve={result["solve_rate"]:.3f} '
                      f'best={best_rate:.3f}', flush=True)

            def _on_step(self):
                relative = self.num_timesteps - starting_timesteps
                if relative - last_eval >= args.eval_interval and relative < args.additional_steps:
                    self.record_eval()
                return True

            def _on_training_end(self):
                self.record_eval()

        started = time.perf_counter()
        model.learn(total_timesteps=args.additional_steps, callback=Progress(),
                    reset_num_timesteps=False, progress_bar=False)
        model.save(run / 'extension-final')
        model.save(run / 'final')
        write_json(run / 'extension-runtime.json', {
            'seconds_including_validation': time.perf_counter() - started,
            'additional_steps': args.additional_steps,
            'starting_timesteps': starting_timesteps,
        })
        selected = PPO.load(run / 'best.zip', device='cpu')
        rows = evaluate(test, selected, seed)
        write_csv(run / 'test-episodes.csv', rows)
        result = {'method': 'canonical_generalized_dagger_extended',
                  'seed': seed, **stats(rows)}
        extension_summary.append(result)
        write_csv(root / 'extended-test-summary.csv', extension_summary)
        extended_episode_rows.extend([{'seed': seed, **row} for row in rows])
        write_csv(root / 'extended-test-episodes.csv', extended_episode_rows)
        env.close()
        print(f'extended held-out test seed={seed} '
              f'solve={result["solve_rate"]:.3f}', flush=True)

    # Refresh the primary summary with comparable test-set rows only.
    selected_rows = []
    for seed in (0, 1, 2):
        run = base_run / f'seed-{seed}'
        rows = read_rows(run / 'test-episodes.csv')
        selected_rows.extend([{'method': 'canonical_generalized_dagger_extended',
                               'seed': seed, **row} for row in rows])
    write_csv(root / 'selected-test-episodes.csv', baseline_rows + selected_rows)
    write_json(root / 'comparison.json', {
        'initial_dagger_test': baseline_summary,
        'canonicalized_generalized_dagger_test': extension_summary,
        'note': '64 independently sampled held-out layouts, each evaluated across all eight board symmetries (512 episodes per seed).',
    })
    print(f'Finished extension: {root}', flush=True)


if __name__ == '__main__':
    main()
