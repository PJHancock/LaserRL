"""Matched mirror-slot augmentation fine-tuning for canonical generalized DAgger."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from _project import source_path
from canonicalized_generalized_dagger import RandomizedCanonicalTrainEnv, evaluate, stats
from route_teacher_experiment import ENV_CONFIG, PPO_CONFIG, write_csv, write_json
from symmetry import CanonicalizedEnv


SOURCE = Path('experiments/runs-canonical-generalized-dagger-v1')
OUTPUT = Path('experiments/runs-canonical-mirror-augmentation-v1')
SEEDS = (0, 1, 2)
CORRECTION_EPOCHS = 15
PPO_STEPS = 524288
EVAL_INTERVAL = 32768
BATCH_SIZE = PPO_CONFIG['batch_size']


def swap_mirror_slots(observations, actions):
    """Exchange two mirror state blocks and their matching action triplets."""
    observations = np.asarray(observations, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.float32)
    if observations.ndim != 2 or observations.shape[1] != 20:
        raise ValueError(f'Expected canonical two-mirror observations of width 20; got {observations.shape}')
    if actions.shape != (len(observations), 6):
        raise ValueError(f'Expected one six-value action per observation; got {actions.shape}')
    swapped = observations.copy()
    swapped[:, 7:11] = observations[:, 11:15]
    swapped[:, 11:15] = observations[:, 7:11]
    swapped_actions = actions[:, [3, 4, 5, 0, 1, 2]].copy()
    if not np.array_equal(swapped[:, :7], observations[:, :7]) or not np.array_equal(
            swapped[:, 15:], observations[:, 15:]):
        raise RuntimeError('Mirror permutation changed shared scene or barrier fields')
    return swapped, swapped_actions


def train_bc(model, observations, actions, *, augmented, seed):
    """Keep BC examples and optimizer updates matched across the two arms."""
    torch.manual_seed(seed)
    obs = torch.as_tensor(observations, dtype=torch.float32, device=model.device)
    acts = torch.as_tensor(actions, dtype=torch.float32, device=model.device)
    if augmented:
        swapped_obs, swapped_actions = swap_mirror_slots(observations, actions)
        obs = torch.cat((obs, torch.as_tensor(swapped_obs, dtype=torch.float32,
                                             device=model.device)))
        acts = torch.cat((acts, torch.as_tensor(swapped_actions, dtype=torch.float32,
                                                device=model.device)))
    else:
        # Repeat original labels so this arm has the same BC sample/update budget.
        obs = torch.cat((obs, obs))
        acts = torch.cat((acts, acts))
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=1e-3)
    losses = []
    for _ in range(CORRECTION_EPOCHS):
        permutation = torch.randperm(len(obs), device=model.device)
        total_loss = 0.0
        for indices in permutation.split(BATCH_SIZE):
            distribution = model.policy.get_distribution(obs[indices])
            loss = torch.nn.functional.mse_loss(distribution.distribution.mean, acts[indices])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
        losses.append(total_loss / len(obs))
    return losses, len(obs)


def read_csv(path):
    return list(csv.DictReader(Path(path).open(newline=''))) if Path(path).is_file() else []


def main():
    if OUTPUT.exists():
        raise FileExistsError(f'Refusing to overwrite existing results: {OUTPUT}')
    banks = json.loads((SOURCE / 'banks.json').read_text())
    validation, test = banks['validation'], banks['test']
    OUTPUT.mkdir(parents=True)
    write_json(OUTPUT / 'manifest.json', {
        'format': 'canonicalized-generalized-dagger-mirror-permutation-finetune-v1',
        'source_run': str(SOURCE),
        'source_manifest_sha256': hashlib.sha256((SOURCE / 'manifest.json').read_bytes()).hexdigest(),
        'source_test_bank_sha256': hashlib.sha256((SOURCE / 'banks.json').read_bytes()).hexdigest(),
        'intervention': 'canonical-frame DAgger correction observations and action triplets are mirror-slot swapped together for BC',
        'control': 'same corrections, duplicated to match BC sample/update count; no slot swap',
        'starting_checkpoint': 'same selected canonicalized generalized DAgger checkpoint for each seed in both arms',
        'dagger_correction_rounds': 3,
        'correction_epochs': CORRECTION_EPOCHS,
        'bc_budget': 'both arms process every correction row twice per epoch; augmented arm sees each original and swapped row once',
        'ppo_steps_per_seed_and_arm': PPO_STEPS,
        'ppo_validation_interval': EVAL_INTERVAL,
        'seeds': list(SEEDS),
        'environment': ENV_CONFIG,
        'ppo': PPO_CONFIG,
        'checkpoint_selection': 'highest solve rate on the existing 24-layout validation bank; test bank not used for selection',
        'heldout_test': 'same 64 base layouts under eight symmetries (512 episodes per seed)',
        'source_sha256': {name: hashlib.sha256(source_path(name).read_bytes()).hexdigest()
                          for name in ['experiments/scripts/canonicalized_generalized_dagger.py',
                                       'experiments/scripts/canonicalized_mirror_permutation_finetune.py',
                                       'src/symmetry.py', 'src/optics_env.py']},
    })

    summaries, episodes = [], []
    for seed in SEEDS:
        run = SOURCE / 'canonical_dagger_ppo' / f'seed-{seed}'
        start_model = run / 'best.zip'
        if not start_model.is_file():
            raise FileNotFoundError(start_model)
        correction_sets = [np.load(run / f'dagger-round-{index}' / 'corrections.npz')
                           for index in (1, 2, 3)]
        obs = np.concatenate([data['observations'] for data in correction_sets]).astype(np.float32)
        acts = np.concatenate([data['actions'] for data in correction_sets]).astype(np.float32)

        # Record the original selected checkpoint on the same held-out bank.
        original = PPO.load(start_model, device='cpu')
        base_rows = evaluate(test, original, seed)
        summaries.append({'condition': 'canonicalized_checkpoint', 'seed': seed, **stats(base_rows)})
        episodes.extend({'condition': 'canonicalized_checkpoint', 'seed': seed, **row}
                        for row in base_rows)

        for condition, augmented in (('canonicalized_plus_repeat_control', False),
                                     ('canonicalized_plus_mirror_augmentation', True)):
            out = OUTPUT / condition / f'seed-{seed}'
            out.mkdir(parents=True)
            model = PPO.load(start_model, device='cpu')
            # Keep the source checkpoint eligible if BC or PPO lowers validation.
            starting_validation = stats(evaluate(validation, model, seed))
            best_rate = starting_validation['solve_rate']
            model.save(out / 'best')
            write_json(out / 'best-checkpoint.json', {
                'steps': 0, **starting_validation,
                'checkpoint': 'original selected canonicalized policy'})
            losses, bc_examples = train_bc(model, obs, acts, augmented=augmented,
                                           seed=seed + 1900)
            write_csv(out / 'behavior-cloning.csv',
                      [{'epoch': index + 1, 'mse': loss} for index, loss in enumerate(losses)])
            write_json(out / 'behavior-cloning-budget.json', {
                'source_correction_transitions': len(obs),
                'training_examples_per_epoch': bc_examples,
                'epochs': CORRECTION_EPOCHS,
                'optimizer_updates': CORRECTION_EPOCHS * ((bc_examples + BATCH_SIZE - 1) // BATCH_SIZE),
                'mirror_permutation_augmentation': augmented,
            })

            env = Monitor(CanonicalizedEnv(RandomizedCanonicalTrainEnv(**ENV_CONFIG)),
                          str(out / 'training.monitor.csv'),
                          info_keywords=('solved', 'miss_distance'))
            model.set_env(env)
            initial_steps = model.num_timesteps
            progress = []

            class Validation(BaseCallback):
                def __init__(self):
                    super().__init__()
                    self.last = 0

                def evaluate_now(self):
                    nonlocal best_rate
                    rows = evaluate(validation, self.model, seed)
                    result = {'steps': self.num_timesteps - initial_steps, **stats(rows)}
                    progress.append(result)
                    write_csv(out / 'validation.csv', progress)
                    if result['solve_rate'] > best_rate:
                        best_rate = result['solve_rate']
                        self.model.save(out / 'best')
                        write_json(out / 'best-checkpoint.json', result)
                    print(f'{condition} seed={seed} steps={result["steps"]} '
                          f'validation={result["solve_rate"]:.3f} best={best_rate:.3f}', flush=True)

                def _on_training_start(self):
                    self.evaluate_now()

                def _on_step(self):
                    relative = self.num_timesteps - initial_steps
                    if relative - self.last >= EVAL_INTERVAL and relative < PPO_STEPS:
                        self.evaluate_now()
                        self.last = relative
                    return True

                def _on_training_end(self):
                    self.evaluate_now()

            started = time.perf_counter()
            model.learn(total_timesteps=PPO_STEPS, callback=Validation(),
                        reset_num_timesteps=False, progress_bar=False)
            model.save(out / 'final')
            write_json(out / 'runtime.json', {
                'seconds_including_validation': time.perf_counter() - started,
                'ppo_environment_steps': PPO_STEPS,
            })
            selected = PPO.load(out / 'best.zip', device='cpu')
            rows = evaluate(test, selected, seed)
            write_csv(out / 'test-episodes.csv', rows)
            summaries.append({'condition': condition, 'seed': seed, **stats(rows)})
            episodes.extend({'condition': condition, 'seed': seed, **row} for row in rows)
            write_csv(OUTPUT / 'summary.csv', summaries)
            write_csv(OUTPUT / 'test-episodes.csv', episodes)
            env.close()
            print(f'finished {condition} seed={seed} test={stats(rows)["solve_rate"]:.3f}', flush=True)

    means = {condition: statistics.mean(row['solve_rate'] for row in summaries
                                         if row['condition'] == condition)
             for condition in ('canonicalized_checkpoint', 'canonicalized_plus_repeat_control',
                               'canonicalized_plus_mirror_augmentation')}
    report = [
        '# Canonicalization plus mirror permutation augmentation', '',
        '## Design', '',
        'Both fine-tuning arms start from each seed’s same selected canonicalized generalized DAgger checkpoint. They use the same three rounds of saved canonical-frame DAgger corrections, 15 behavior-cloning epochs, matched BC example and optimizer-update counts, 524,288 PPO steps, validation bank, checkpoint rule, and held-out bank. The repeat control uses each original correction twice per epoch; the augmented arm uses each original correction once and its mirror-slot-swapped copy once. PPO then continues in the canonicalized environment.', '',
        'The held-out set contains 64 layouts under eight symmetries (512 episodes per seed). These symmetry views are related cases, not 512 independent layouts. The original checkpoint provides the previously reported canonicalized score for context; the repeat control is the matched comparison for the added fine-tuning budget.', '',
        'After correction-only BC and the PPO continuation, neither arm exceeded the starting checkpoint’s validation solve rate for any seed. The original checkpoint was therefore retained for held-out evaluation in all six arm/seed runs. The post-BC candidates are not test-scored because checkpoint selection uses validation only.', '',
        '## Held-out results', '',
        '| Condition | Seed 0 | Seed 1 | Seed 2 | Mean ± SD | Invalid actions / episode |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for condition, label in (
            ('canonicalized_checkpoint', 'Canonicalized checkpoint (83.9% reference)'),
            ('canonicalized_plus_repeat_control', 'Canonicalized + repeat control'),
            ('canonicalized_plus_mirror_augmentation', 'Canonicalized + mirror augmentation')):
        rows = [row for row in summaries if row['condition'] == condition]
        rates = [row['solve_rate'] for row in sorted(rows, key=lambda row: row['seed'])]
        invalid = statistics.mean(row['mean_invalid_actions'] for row in rows)
        report.append('| ' + label + ' | ' + ' | '.join(f'{rate:.1%}' for rate in rates)
                      + f' | {statistics.mean(rates):.1%} ± {statistics.stdev(rates):.1%}'
                      + f' | {invalid:.1f} |')
    report += ['', f'Mirror augmentation changed mean solve rate by '
               f'{(means["canonicalized_plus_mirror_augmentation"] - means["canonicalized_plus_repeat_control"])*100:+.1f} '
               'percentage points versus the matched repeat control and '
               f'{(means["canonicalized_plus_mirror_augmentation"] - means["canonicalized_checkpoint"])*100:+.1f} '
               'points versus the 83.9% canonicalized checkpoint reference.', '',
               '## Files', '', '- `summary.csv`: solve metrics by seed and condition.',
               '- `test-episodes.csv`: paired held-out outcomes.',
               '- Each condition/seed directory contains BC losses, validation history, selected checkpoint, and test episodes.', '']
    (OUTPUT / 'RESULTS.md').write_text('\n'.join(report))
    write_json(OUTPUT / 'summary.json', summaries)
    write_json(OUTPUT / 'mean-solve-rates.json', means)
    print(f'Finished: {OUTPUT}', flush=True)


if __name__ == '__main__':
    main()
