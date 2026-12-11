"""Continue saved DAgger PPO policies to check whether more RL training helps."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from route_teacher_dagger_experiment import (
    ENV_CONFIG, PPO_CONFIG, RandomBarrierEnv, evaluate, load_rows,
    summarize_rows, write_csv, write_json,
)
from route_teacher_experiment import scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path,
                        default=Path('experiments/runs-route-teacher-dagger-v2'))
    parser.add_argument('--additional-steps', type=int, default=524288)
    parser.add_argument('--eval-interval', type=int, default=32768)
    args = parser.parse_args()
    root = args.runs
    manifest = json.loads((root / 'manifest.json').read_text())
    banks = json.loads((root / 'banks.json').read_text())
    seeds = manifest['seeds']
    if args.additional_steps < 1024 or args.additional_steps % 1024:
        parser.error('Additional PPO steps must be divisible by 1024')

    extension_rows = []
    summaries = []
    test_rows = []
    confirmation_rows = []
    for seed in seeds:
        run = root / 'dagger_ppo' / f'seed-{seed}'
        env = Monitor(RandomBarrierEnv(
            scene(np.random.default_rng(seed + 1)), **ENV_CONFIG),
            str(run / 'extension-training.monitor.csv'),
            info_keywords=('solved', 'miss_distance'))
        model = PPO.load(run / 'final.zip', env=env, device='cpu')
        old_best = PPO.load(run / 'best.zip', device='cpu')
        baseline_val = summarize_rows(evaluate(banks['matched_validation'], old_best, seed))
        initial_val = summarize_rows(evaluate(banks['matched_validation'], model, seed))
        best_score = (baseline_val['solve_rate'], baseline_val['mean_return'])
        previous_steps = int(model.num_timesteps)
        history = []

        class Validation(BaseCallback):
            def __init__(self):
                super().__init__()
                self.best = best_score
                self.last = previous_steps

            def evaluate_now(self):
                rows = evaluate(banks['matched_validation'], self.model, seed)
                stats = summarize_rows(rows)
                row = {'steps': self.num_timesteps, **stats}
                history.append(row)
                score = (stats['solve_rate'], stats['mean_return'])
                if score > self.best:
                    self.best = score
                    self.model.save(run / 'best')
                print(f'DAgger continuation seed={seed} steps={self.num_timesteps} '
                      f'validation={stats["solve_rate"]:.3f}', flush=True)

            def _on_training_start(self):
                self.last = self.num_timesteps

            def _on_step(self):
                if self.num_timesteps - self.last >= args.eval_interval:
                    self.evaluate_now()
                    self.last = self.num_timesteps
                return True

            def _on_training_end(self):
                self.evaluate_now()

        started = time.perf_counter()
        model.learn(total_timesteps=args.additional_steps, callback=Validation(),
                    reset_num_timesteps=False)
        model.save(run / 'final')
        extension = {
            'seed': seed, 'starting_steps': previous_steps,
            'additional_steps': int(model.num_timesteps - previous_steps),
            'total_steps': int(model.num_timesteps),
            'best_before_extension_validation': baseline_val,
            'final_before_extension_validation': initial_val,
            'extension_validation': history,
            'seconds': time.perf_counter() - started,
        }
        write_json(run / 'extension.json', extension)
        extension_rows.append({'seed': seed, 'starting_steps': previous_steps,
                               'total_steps': int(model.num_timesteps),
                               'best_before_extension': baseline_val['solve_rate'],
                               'continued_model_at_start': initial_val['solve_rate'],
                               'best_extension_rate': max(
                                   [baseline_val['solve_rate']] +
                                   [row['solve_rate'] for row in history])})
        old_history = load_rows(run / 'validation.csv')
        write_csv(run / 'validation.csv', old_history + history)
        chosen = PPO.load(run / 'best.zip', device='cpu')
        matched = evaluate(banks['matched_test'], chosen, seed)
        fresh = evaluate(banks['fresh_confirmation'], chosen, seed)
        write_csv(run / 'test.csv', matched)
        write_csv(run / 'confirmation-test.csv', fresh)
        summaries.append({'condition': 'dagger_ppo', 'seed': seed, **summarize_rows(matched)})
        test_rows.extend({'condition': 'dagger_ppo', 'seed': seed,
                          'split': 'matched_test', **row} for row in matched)
        confirmation_rows.extend({'condition': 'dagger_ppo', 'seed': seed,
                                  'split': 'fresh_confirmation', **row} for row in fresh)
        env.close()

        # Preserve the original reference model results on both fixed banks.
        for condition in ('ppo', 'route_bc_ppo'):
            original_test = load_rows(
                Path(manifest['source_run']) / condition / f'seed-{seed}' / 'test.csv')
            test_rows.extend({'condition': f'reference_{condition}', 'seed': seed,
                              'split': 'matched_test', **row} for row in original_test)
            original_confirmation = [row for row in load_rows(root / 'confirmation-episodes.csv')
                                     if row['condition'] == f'reference_{condition}'
                                     and int(row['seed']) == seed]
            confirmation_rows.extend(original_confirmation)

        print(f'Finished extended DAgger seed={seed}', flush=True)

    write_csv(root / 'extension-summary.csv', extension_rows)
    write_csv(root / 'summary.csv', summaries)
    write_json(root / 'summary.json', summaries)
    write_csv(root / 'test-episodes.csv', test_rows)
    write_csv(root / 'confirmation-episodes.csv', confirmation_rows)

    # Recompute paired fresh-bank per-seed summaries, preserving the references.
    by_method = []
    for condition in ('reference_ppo', 'reference_route_bc_ppo', 'dagger_ppo'):
        for seed in seeds:
            rows = [row for row in confirmation_rows
                    if row['condition'] == condition and int(row['seed']) == seed]
            if rows:
                by_method.append({'condition': condition, 'seed': seed,
                    'episodes': len(rows),
                    'solve_rate': sum(int(row['solved']) for row in rows) / len(rows),
                    'mean_invalid_actions': float(np.mean(
                        [float(row['invalid_actions']) for row in rows]))})
    write_csv(root / 'confirmation-summary.csv', by_method)
    write_json(root / 'confirmation-summary.json', by_method)
    manifest['training_budget_per_seed'] = max(
        row['total_steps'] for row in extension_rows)
    manifest['continued_training'] = {
        'additional_steps_per_seed': args.additional_steps,
        'note': 'Continued from saved final checkpoint; validation-selected best retained across both phases.',
    }
    write_json(root / 'manifest.json', manifest)
    print(f'Finished DAgger extension: {root}', flush=True)


if __name__ == '__main__':
    main()
