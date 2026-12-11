"""Test explicit mirror-slot permutation augmentation on flexible-planner demos."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import statistics
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from _project import source_path
from optics_env import ContinuousOpticsEnv
from route_teacher_experiment import ENV_CONFIG, PPO_CONFIG, RandomBarrierEnv, scene
from switched_mirror_policy_experiment import (
    BC_BATCH_SIZE, BC_EPOCHS, BC_REFERENCE_TRANSITIONS, PPO_TIMESTEPS,
    TRAINING_SEEDS, VALIDATION_INTERVAL, evaluate, summarize_rows, write_csv,
)


SOURCE_POLICY_RUN = Path('experiments/runs-switched-mirror-policy-v1')
FIXED_RUN = Path('experiments/runs-route-teacher-v2')
OUTPUT = Path('experiments/runs-switched-mirror-augmentation-v1')
SOURCE_RUN = Path('experiments/runs-route-teacher-v2')


def augment_by_mirror_swap(observations, actions):
    if observations.ndim != 2 or observations.shape[1] != 20:
        raise ValueError(f'Expected 20 observation features; got {observations.shape}')
    if actions.ndim != 2 or actions.shape[1] != 6:
        raise ValueError(f'Expected 6 action values; got {actions.shape}')
    swapped_obs = observations.copy()
    # _obs layout: 7 shared scene fields, 4 fields per mirror, then obstacle
    # geometry and remaining-step fraction. Exchange only the mirror blocks.
    swapped_obs[:, 7:11] = observations[:, 11:15]
    swapped_obs[:, 11:15] = observations[:, 7:11]
    swapped_actions = actions[:, [3, 4, 5, 0, 1, 2]].copy()
    if not (np.array_equal(swapped_obs[:, :7], observations[:, :7])
            and np.array_equal(swapped_obs[:, 15:], observations[:, 15:])):
        raise RuntimeError('Permutation changed non-mirror observation features')
    return (np.concatenate((observations, swapped_obs), axis=0),
            np.concatenate((actions, swapped_actions), axis=0))


def behavior_clone_fixed_budget(model, observations, actions, *, seed):
    """Match the fixed-order baseline's BC epochs, slots, and optimizer updates."""
    import torch

    torch.manual_seed(seed)
    obs = torch.as_tensor(observations, dtype=torch.float32, device=model.device)
    acts = torch.as_tensor(actions, dtype=torch.float32, device=model.device)
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=1e-3)
    losses, updates = [], 0
    examples_processed = 0
    for _epoch in range(BC_EPOCHS):
        indices = torch.randperm(len(obs), device=model.device)[:BC_REFERENCE_TRANSITIONS]
        total_loss, total_count = 0.0, 0
        for batch in indices.split(BC_BATCH_SIZE):
            distribution = model.policy.get_distribution(obs[batch])
            mean = distribution.distribution.mean
            loss = torch.nn.functional.mse_loss(mean, acts[batch])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch)
            total_count += len(batch)
            updates += 1
        examples_processed += total_count
        losses.append(total_loss / total_count)
    return losses, {
        'epochs': BC_EPOCHS,
        'sample_slots_per_epoch': BC_REFERENCE_TRANSITIONS,
        'optimizer_updates': updates,
        'examples_processed': examples_processed,
        'unique_augmented_transitions': len(obs),
        'mean_exposure_per_augmented_transition': examples_processed / len(obs),
        'sampling': 'one random permutation subset of 8,940 transitions per epoch; no replacement within an epoch',
    }


def paired_solve_pattern(episodes, condition_a, condition_b):
    a = {(int(row['seed']), int(row['episode'])): int(row['solved'])
         for row in episodes if row['condition'] == condition_a}
    b = {(int(row['seed']), int(row['episode'])): int(row['solved'])
         for row in episodes if row['condition'] == condition_b}
    shared = a.keys() & b.keys()
    return {
        'paired_episodes': len(shared),
        'both_solved': sum(a[key] and b[key] for key in shared),
        'a_only': sum(a[key] and not b[key] for key in shared),
        'b_only': sum(b[key] and not a[key] for key in shared),
        'neither_solved': sum(not a[key] and not b[key] for key in shared),
    }


def main():
    if OUTPUT.exists():
        raise FileExistsError(f'Refusing to overwrite existing results: {OUTPUT}')
    training_archive = SOURCE_POLICY_RUN / 'flexible-demonstrations.npz'
    if not training_archive.is_file():
        raise FileNotFoundError(training_archive)
    source_data = np.load(training_archive)
    original_obs = source_data['observations'].astype(np.float32, copy=False)
    original_actions = source_data['actions'].astype(np.float32, copy=False)
    augmented_obs, augmented_actions = augment_by_mirror_swap(original_obs, original_actions)

    source_banks = json.loads((SOURCE_RUN / 'banks.json').read_text())
    validation_scenes = source_banks['validation']['random_start']
    test_scenes = source_banks['test']['random_start']
    OUTPUT.mkdir(parents=True)
    np.savez_compressed(OUTPUT / 'augmented-demonstrations.npz',
                        observations=augmented_obs, actions=augmented_actions)
    (OUTPUT / 'augmentation.json').write_text(json.dumps({
        'original_transitions': len(original_actions),
        'augmented_transitions': len(augmented_actions),
        'observation_mirror_blocks': {'mirror_1': [7, 10], 'mirror_2': [11, 14]},
        'action_blocks': {'mirror_1': [0, 2], 'mirror_2': [3, 5]},
        'policy': 'append the slot-swapped copy of every flexible-planner transition; keep shared scene and obstacle fields unchanged',
        'ppo_environment': 'unchanged; augmentation is used only for behavior cloning',
    }, indent=2) + '\n')

    manifest = {
        'format': 'switched-mirror-permutation-augmentation-policy-test-v1',
        'source_flexible_policy_run': str(SOURCE_POLICY_RUN),
        'source_flexible_manifest_sha256': hashlib.sha256(
            (SOURCE_POLICY_RUN / 'manifest.json').read_bytes()).hexdigest(),
        'source_flexible_demonstrations_sha256': hashlib.sha256(training_archive.read_bytes()).hexdigest(),
        'source_test_bank_sha256': hashlib.sha256((SOURCE_RUN / 'banks.json').read_bytes()).hexdigest(),
        'conditions': {
            'fixed_assignment_reference': 'saved route-teacher-v2 best checkpoints',
            'flexible_no_augmentation': 'saved flexible-planner policy checkpoints from switched-mirror-policy-v1',
            'flexible_with_permutation_augmentation': 'new policy trained from flexible-planner routes plus mirror-slot-swapped BC examples',
        },
        'seeds': list(TRAINING_SEEDS),
        'ppo_timesteps_per_seed': PPO_TIMESTEPS,
        'bc_epochs': BC_EPOCHS,
        'bc_batch_size': BC_BATCH_SIZE,
        'bc_sample_slots_per_epoch': BC_REFERENCE_TRANSITIONS,
        'bc_optimizer_updates_per_seed': BC_EPOCHS * ((BC_REFERENCE_TRANSITIONS + BC_BATCH_SIZE - 1) // BC_BATCH_SIZE),
        'original_flexible_transitions': int(len(original_actions)),
        'augmented_transitions': int(len(augmented_actions)),
        'environment': ENV_CONFIG,
        'ppo': PPO_CONFIG,
        'validation_interval': VALIDATION_INTERVAL,
        'test_split_used_for_checkpoint_selection': False,
        'heldout_evaluation': 'Same 64 puzzle/start pairs and action seeds as previous fixed and flexible policy evaluations.',
        'source_sha256': {
            name: hashlib.sha256(source_path(name).read_bytes()).hexdigest()
            for name in ['experiments/scripts/route_teacher_experiment.py',
                         'experiments/scripts/switched_mirror_policy_experiment.py',
                         'experiments/scripts/switched_mirror_augmentation_experiment.py',
                         'src/optics_env.py', 'src/optics_experiment.py']
        },
    }
    (OUTPUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

    summary_rows, episode_rows = [], []
    conditions = [
        ('fixed_assignment_reference', FIXED_RUN / 'route_bc_ppo'),
        ('flexible_no_augmentation', SOURCE_POLICY_RUN / 'flexible_route_bc_ppo'),
    ]
    for condition, model_root in conditions:
        for seed in TRAINING_SEEDS:
            model = PPO.load(model_root / f'seed-{seed}' / 'best.zip', device='cpu')
            rows = evaluate(test_scenes, model, seed)
            summary_rows.append({'condition': condition, 'seed': seed,
                                 **summarize_rows(rows)})
            episode_rows.extend({'condition': condition, 'seed': seed, **row} for row in rows)

    for seed in TRAINING_SEEDS:
        run_dir = OUTPUT / 'flexible_augmented_route_bc_ppo' / f'seed-{seed}'
        run_dir.mkdir(parents=True)
        train_env = Monitor(
            RandomBarrierEnv(scene(np.random.default_rng(seed + 1)), **ENV_CONFIG),
            str(run_dir / 'training.monitor.csv'),
            info_keywords=('solved', 'miss_distance'),
        )
        model = PPO('MlpPolicy', train_env, seed=seed, verbose=0, **PPO_CONFIG)
        losses, bc_stats = behavior_clone_fixed_budget(
            model, augmented_obs, augmented_actions, seed=seed,
        )
        write_csv(run_dir / 'behavior-cloning.csv',
                  [{'epoch': index + 1, 'mse': loss} for index, loss in enumerate(losses)])
        (run_dir / 'behavior-cloning-budget.json').write_text(json.dumps(bc_stats, indent=2) + '\n')

        class Validation(BaseCallback):
            def __init__(self):
                super().__init__()
                self.best = (-1.0, float('-inf'))
                self.history = []
                self.last = 0

            def evaluate_now(self):
                rows = evaluate(validation_scenes, self.model, seed)
                stats = summarize_rows(rows)
                self.history.append({'steps': self.num_timesteps, **stats})
                write_csv(run_dir / 'validation.csv', self.history)
                score = (stats['solve_rate'], stats['mean_return'])
                if score > self.best:
                    self.best = score
                    self.model.save(run_dir / 'best')
                print(f'flexible_augmented seed={seed} steps={self.num_timesteps} '
                      f'validation={stats["solve_rate"]:.3f}', flush=True)

            def _on_training_start(self):
                self.evaluate_now()

            def _on_step(self):
                if (self.num_timesteps - self.last >= VALIDATION_INTERVAL
                        and self.num_timesteps < PPO_TIMESTEPS):
                    self.evaluate_now()
                    self.last = self.num_timesteps
                return True

            def _on_training_end(self):
                self.evaluate_now()

        started = time.perf_counter()
        model.learn(total_timesteps=PPO_TIMESTEPS, callback=Validation())
        model.save(run_dir / 'final')
        (run_dir / 'runtime.json').write_text(json.dumps({
            'environment_steps': model.num_timesteps,
            'seconds_including_validation': time.perf_counter() - started,
        }, indent=2) + '\n')
        selected = PPO.load(run_dir / 'best.zip', device='cpu')
        rows = evaluate(test_scenes, selected, seed)
        write_csv(run_dir / 'test.csv', rows)
        summary_rows.append({'condition': 'flexible_with_permutation_augmentation',
                             'seed': seed, **summarize_rows(rows)})
        episode_rows.extend({'condition': 'flexible_with_permutation_augmentation',
                             'seed': seed, **row} for row in rows)
        write_csv(OUTPUT / 'summary.csv', summary_rows)
        write_csv(OUTPUT / 'test-episodes.csv', episode_rows)
        train_env.close()
        print(f'finished augmented policy seed {seed}', flush=True)

    (OUTPUT / 'summary.json').write_text(json.dumps(summary_rows, indent=2) + '\n')
    paired = {
        'augmented_vs_fixed': paired_solve_pattern(
            episode_rows, 'fixed_assignment_reference', 'flexible_with_permutation_augmentation'),
        'augmented_vs_flexible_no_augmentation': paired_solve_pattern(
            episode_rows, 'flexible_no_augmentation', 'flexible_with_permutation_augmentation'),
    }
    (OUTPUT / 'paired-solve-pattern.json').write_text(json.dumps(paired, indent=2) + '\n')

    def condition_rows(name):
        return [row for row in summary_rows if row['condition'] == name]

    def mean_metric(name, metric):
        return statistics.mean(row[metric] for row in condition_rows(name))

    names = [
        ('fixed_assignment_reference', 'Fixed assignment · reference'),
        ('flexible_no_augmentation', 'Flexible planner · no augmentation'),
        ('flexible_with_permutation_augmentation', 'Flexible planner · permutation augmentation'),
    ]
    report = [
        '# Mirror permutation augmentation policy test',
        '',
        '## Design',
        '',
        'This follow-up takes the flexible-planner demonstrations from switched-mirror-policy-v1 and appends a mirror-slot-swapped copy of every state-action pair for behavior cloning. The two mirror observation blocks (features 7–10 and 11–14) and action triplets (0–2 and 3–5) are exchanged together. Shared puzzle fields, obstacle fields, PPO training environment, and evaluation remain unchanged.',
        '',
        f'The three conditions use seeds {", ".join(map(str, TRAINING_SEEDS))}, {BC_EPOCHS} BC epochs, {BC_REFERENCE_TRANSITIONS:,} sample slots per epoch, {PPO_TIMESTEPS:,} PPO environment steps, the same validation/checkpoint rule, and the same 64 held-out puzzle/start pairs with matched action seeds. Because the augmented corpus is larger than the fixed BC slot budget, each epoch samples a shuffled subset without replacement.',
        '',
        '## Held-out test',
        '',
        '| Policy | Seed 0 | Seed 1 | Seed 2 | Mean solve rate | Mean invalid actions / episode |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for condition, label in names:
        rows = condition_rows(condition)
        by_seed = {row['seed']: row for row in rows}
        rates = [by_seed[seed]['solve_rate'] for seed in TRAINING_SEEDS]
        invalids = [by_seed[seed]['mean_invalid_actions'] for seed in TRAINING_SEEDS]
        report.append('| ' + label + ' | '
                      + ' | '.join(f'{rate:.1%}' for rate in rates)
                      + f' | {statistics.mean(rates):.1%} ± {statistics.pstdev(rates):.1%}'
                      + f' | {statistics.mean(invalids):.1f} |')
    report += [
        '',
        f'Permutation augmentation changed mean solve rate by {(mean_metric("flexible_with_permutation_augmentation", "solve_rate")-mean_metric("flexible_no_augmentation", "solve_rate"))*100:+.1f} percentage points relative to flexible planning without augmentation, and by {(mean_metric("flexible_with_permutation_augmentation", "solve_rate")-mean_metric("fixed_assignment_reference", "solve_rate"))*100:+.1f} points relative to the fixed-assignment reference. It changed mean invalid actions by {mean_metric("flexible_with_permutation_augmentation", "mean_invalid_actions")-mean_metric("flexible_no_augmentation", "mean_invalid_actions"):+.1f} per episode relative to flexible planning without augmentation.',
        '',
        f'Across the {paired["augmented_vs_flexible_no_augmentation"]["paired_episodes"]} paired seed-scene outcomes, the no-augmentation and augmented policies both solved {paired["augmented_vs_flexible_no_augmentation"]["both_solved"]}; no-augmentation alone solved {paired["augmented_vs_flexible_no_augmentation"]["a_only"]}, augmentation alone solved {paired["augmented_vs_flexible_no_augmentation"]["b_only"]}, and neither solved {paired["augmented_vs_flexible_no_augmentation"]["neither_solved"]}. This is exploratory with three seeds and does not establish a general performance effect.',
        '',
        '## Files',
        '',
        '- `summary.csv` and `summary.json`: test metrics by condition and seed.',
        '- `test-episodes.csv`: per-scene results for paired comparisons.',
        '- `paired-solve-pattern.json`: solve overlap across paired outcomes.',
        '- `augmented-demonstrations.npz`: BC data after mirror-slot augmentation.',
        '- `manifest.json` and `augmentation.json`: exact settings and feature/action mapping.',
        '',
    ]
    (OUTPUT / 'RESULTS.md').write_text('\n'.join(report))
    manifest['results'] = {
        name: {'mean_solve_rate': mean_metric(name, 'solve_rate'),
               'mean_invalid_actions': mean_metric(name, 'mean_invalid_actions')}
        for name, _label in names
    }
    (OUTPUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(paired, indent=2))
    print(f'Finished mirror permutation augmentation experiment: {OUTPUT}', flush=True)


if __name__ == '__main__':
    main()
