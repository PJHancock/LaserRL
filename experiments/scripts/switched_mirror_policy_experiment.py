"""Train and evaluate route-BC + PPO from an RRT planner with either witness order.

The original route-teacher demonstration corpus is deterministically rebuilt
and checked against the saved arrays. The flexible planner then plans to either
permutation for those exact same 256 puzzle/start pairs.
"""
from __future__ import annotations

import csv
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics
import time

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from _project import source_path
from optics_env import ContinuousOpticsEnv
from optics_experiment import rollout_scenes, summarize
from route_teacher_experiment import (
    ENV_CONFIG, PPO_CONFIG, RandomBarrierEnv, action_to, route_to_witness,
    sample_legal, scene,
)
from switched_mirror_identity_multigoal_test import (
    PLANNER_MAX_ITERATIONS, route_to_either_witness,
)


SOURCE_RUN = Path('experiments/runs-route-teacher-v2')
OUTPUT = Path('experiments/runs-switched-mirror-policy-v1')
DEMONSTRATION_COUNT = 256
DEMONSTRATION_SEED = 73001
FLEXIBLE_PLANNER_SEED_BASE = 823001
TRAINING_SEEDS = (0, 1, 2)
PPO_TIMESTEPS = 262144
BC_EPOCHS = 60
BC_BATCH_SIZE = PPO_CONFIG['batch_size']
BC_REFERENCE_TRANSITIONS = 8940
VALIDATION_INTERVAL = 32768


def record_route(env, puzzle, start, route, reset_seed):
    observation, _ = env.reset(seed=reset_seed,
                               options={'puzzle': puzzle, 'mirror_poses': start})
    observations, actions = [], []
    solved = False
    for target in route:
        action = action_to(env.mirror_poses, target)
        observations.append(observation.copy())
        actions.append(action)
        observation, _, terminated, truncated, info = env.step(action)
        if not info['action_valid']:
            raise RuntimeError('Planner demonstration contains a rejected action')
        if terminated or truncated:
            solved = bool(info['solved'])
            break
    return (observations, actions, solved,
            len(route), int(info['steps']) if route else 0)


def make_paired_training_data(source_archive):
    """Rebuild the exact fixed-order corpus and plan both orders from its starts."""
    rng = np.random.default_rng(DEMONSTRATION_SEED)
    template = scene(rng)
    collection_env = ContinuousOpticsEnv(template, **ENV_CONFIG)
    fixed_obs, fixed_actions = [], []
    flexible_obs, flexible_actions = [], []
    records = []
    failures = 0
    attempts = 0

    while len(records) < DEMONSTRATION_COUNT and attempts < DEMONSTRATION_COUNT * 10:
        attempts += 1
        puzzle = scene(rng)
        planner_env = ContinuousOpticsEnv(puzzle, **ENV_CONFIG)
        start = sample_legal(planner_env, rng)
        if planner_env.trace_beam(start)['solved']:
            planner_env.close()
            continue

        fixed_route = route_to_witness(planner_env, start, rng=rng,
                                       max_iterations=PLANNER_MAX_ITERATIONS)
        if fixed_route is None or not fixed_route or len(fixed_route) > ENV_CONFIG['max_steps']:
            failures += 1
            planner_env.close()
            continue

        # Consume the original reset seed at the same point as route-teacher-v2
        # so the following fixed-order training scenes and starts are identical.
        reset_seed = int(rng.integers(2**32 - 1))
        fixed_rows = record_route(collection_env, puzzle, start, fixed_route, reset_seed)
        if not fixed_rows[2]:
            failures += 1
            planner_env.close()
            continue

        goals = [np.asarray(puzzle.solution, dtype=float),
                 np.asarray(puzzle.solution, dtype=float)[::-1].copy()]
        flexible_route = None
        flexible_seed = FLEXIBLE_PLANNER_SEED_BASE + len(records)
        retry_seeds = []
        for retry in range(4):
            trial_seed = flexible_seed + retry * 100000
            candidate = route_to_either_witness(
                planner_env, start, goals, rng=np.random.default_rng(trial_seed),
                max_iterations=PLANNER_MAX_ITERATIONS,
            )
            if candidate is not None and 0 < len(candidate) <= ENV_CONFIG['max_steps']:
                flexible_route = candidate
                flexible_seed = trial_seed
                break
            retry_seeds.append(trial_seed)
        if flexible_route is None:
            raise RuntimeError(
                f'Flexible planner failed all paired attempts for training demonstration {len(records)}'
            )

        flexible_rows = record_route(collection_env, puzzle, start,
                                     flexible_route, reset_seed)
        if not flexible_rows[2]:
            raise RuntimeError(f'Flexible demonstration {len(records)} did not solve on replay')
        fixed_obs.extend(fixed_rows[0])
        fixed_actions.extend(fixed_rows[1])
        flexible_obs.extend(flexible_rows[0])
        flexible_actions.extend(flexible_rows[1])
        swapped = np.allclose(flexible_route[-1], goals[1], atol=1e-7)
        records.append({
            'index': len(records),
            'puzzle': asdict(puzzle),
            'start': np.asarray(start).tolist(),
            'fixed_route': [np.asarray(pose).tolist() for pose in fixed_route],
            'flexible_route': [np.asarray(pose).tolist() for pose in flexible_route],
            'flexible_goal_order': 'switched' if swapped else 'fixed',
            'fixed_length': len(fixed_route),
            'flexible_length': len(flexible_route),
            'flexible_planner_seed': flexible_seed,
            'flexible_retry_seeds': retry_seeds,
        })
        planner_env.close()
        if len(records) % 32 == 0:
            print(f'paired training demonstrations {len(records)}/{DEMONSTRATION_COUNT}', flush=True)

    collection_env.close()
    if len(records) != DEMONSTRATION_COUNT:
        raise RuntimeError(f'Only made {len(records)} paired demos after {attempts} attempts')

    fixed_obs = np.asarray(fixed_obs, dtype=np.float32)
    fixed_actions = np.asarray(fixed_actions, dtype=np.float32)
    flexible_obs = np.asarray(flexible_obs, dtype=np.float32)
    flexible_actions = np.asarray(flexible_actions, dtype=np.float32)
    archived = np.load(source_archive)
    source_obs, source_actions = archived['observations'], archived['actions']
    if (not np.array_equal(fixed_obs, source_obs)
            or not np.array_equal(fixed_actions, source_actions)):
        raise RuntimeError('Rebuilt fixed-order corpus does not exactly match route-teacher-v2')
    return fixed_obs, fixed_actions, flexible_obs, flexible_actions, records, failures


def behavior_clone_fixed_budget(model, observations, actions, *, seed):
    """Use the same 60 passes, examples per pass, and minibatches as the baseline."""
    torch.manual_seed(seed)
    obs = torch.as_tensor(observations, dtype=torch.float32, device=model.device)
    acts = torch.as_tensor(actions, dtype=torch.float32, device=model.device)
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=1e-3)
    losses = []
    seen_examples = 0
    updates = 0
    for epoch in range(BC_EPOCHS):
        indices = []
        while len(indices) < BC_REFERENCE_TRANSITIONS:
            permutation = torch.randperm(len(obs), device=model.device).tolist()
            indices.extend(permutation[:BC_REFERENCE_TRANSITIONS - len(indices)])
        epoch_indices = torch.as_tensor(indices, dtype=torch.long, device=model.device)
        total_loss, total_count = 0.0, 0
        for batch_indices in epoch_indices.split(BC_BATCH_SIZE):
            distribution = model.policy.get_distribution(obs[batch_indices])
            mean = distribution.distribution.mean
            loss = torch.nn.functional.mse_loss(mean, acts[batch_indices])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch_indices)
            total_count += len(batch_indices)
            updates += 1
        seen_examples += total_count
        losses.append(total_loss / total_count)
    return losses, {'epochs': BC_EPOCHS, 'reference_examples_per_epoch': BC_REFERENCE_TRANSITIONS,
                    'optimizer_updates': updates, 'examples_processed': seen_examples,
                    'unique_flexible_transitions': len(obs),
                    'effective_reuse_ratio': seen_examples / len(obs)}


def evaluate(scenes, model, seed):
    env = ContinuousOpticsEnv(__import__('optics_experiment').puzzle_from_data(scenes[0]['puzzle']),
                              **ENV_CONFIG)
    try:
        return rollout_scenes(env, scenes, model,
                              action_seed=810000 + seed * 1000)[0]
    finally:
        env.close()


def summarize_rows(rows):
    return {**summarize(rows),
            'mean_invalid_actions': float(np.mean([row['invalid_actions'] for row in rows]))}


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    if OUTPUT.exists():
        raise FileExistsError(f'Refusing to overwrite existing results: {OUTPUT}')
    source_manifest_path = SOURCE_RUN / 'manifest.json'
    source_manifest = json.loads(source_manifest_path.read_text())
    source_archive = SOURCE_RUN / 'demonstrations.npz'
    fixed_obs, fixed_actions, flex_obs, flex_actions, records, demo_failures = (
        make_paired_training_data(source_archive)
    )
    source_banks = json.loads((SOURCE_RUN / 'banks.json').read_text())
    validation_scenes = source_banks['validation']['random_start']
    test_scenes = source_banks['test']['random_start']
    OUTPUT.mkdir(parents=True)
    np.savez_compressed(OUTPUT / 'flexible-demonstrations.npz',
                        observations=flex_obs, actions=flex_actions)
    (OUTPUT / 'paired-training-routes.json').write_text(
        json.dumps(records, indent=2, allow_nan=False) + '\n'
    )

    manifest = {
        'format': 'switched-mirror-identity-policy-test-v1',
        'source_run': str(SOURCE_RUN),
        'source_manifest_sha256': hashlib.sha256(source_manifest_path.read_bytes()).hexdigest(),
        'source_demonstrations_sha256': hashlib.sha256(source_archive.read_bytes()).hexdigest(),
        'source_test_bank_sha256': hashlib.sha256((SOURCE_RUN / 'banks.json').read_bytes()).hexdigest(),
        'source_fixed_corpus_rebuilt_exactly': True,
        'training_demonstrations': DEMONSTRATION_COUNT,
        'fixed_transitions': int(len(fixed_actions)),
        'flexible_transitions': int(len(flex_actions)),
        'fixed_mean_route_length': statistics.mean(len(row['fixed_route']) for row in records),
        'flexible_mean_route_length': statistics.mean(len(row['flexible_route']) for row in records),
        'flexible_selected_goal_orders': {
            name: sum(row['flexible_goal_order'] == name for row in records)
            for name in ('fixed', 'switched')
        },
        'flexible_planner_retries': sum(len(row['flexible_retry_seeds']) for row in records),
        'fixed_demo_generation_failures': demo_failures,
        'bc_epochs': BC_EPOCHS,
        'bc_batch_size': BC_BATCH_SIZE,
        'bc_examples_per_epoch_matched_to_fixed_baseline': BC_REFERENCE_TRANSITIONS,
        'ppo_timesteps_per_seed': PPO_TIMESTEPS,
        'validation_interval': VALIDATION_INTERVAL,
        'seeds': list(TRAINING_SEEDS),
        'environment': ENV_CONFIG,
        'ppo': PPO_CONFIG,
        'planner': {
            'method': 'single multi-root goal tree containing original and switched witness assignments',
            'max_iterations': PLANNER_MAX_ITERATIONS,
            'shortcut_attempts': 200,
            'per_demo_seed_base': FLEXIBLE_PLANNER_SEED_BASE,
        },
        'paired_policy_test': 'Saved route-teacher-v2 fixed-assignment best checkpoints and newly trained flexible-assignment policies are evaluated on the exact same 64 held-out puzzles and starts with matched action seeds.',
        'test_split_not_used_for_checkpoint_selection': True,
        'source_sha256': {
            name: hashlib.sha256(source_path(name).read_bytes()).hexdigest()
            for name in ['experiments/scripts/route_teacher_experiment.py',
                         'experiments/scripts/switched_mirror_identity_multigoal_test.py',
                         'experiments/scripts/switched_mirror_policy_experiment.py',
                         'src/optics_env.py', 'src/optics_experiment.py']
        },
        'original_training_budget': source_manifest.get('training_budget_per_model'),
        'original_training_seeds': source_manifest.get('seeds'),
    }
    (OUTPUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

    summary_rows, episode_rows = [], []
    # Re-evaluate the existing fixed-assignment policies with the exact paired
    # bank and stochastic action seeds used for the new flexible policies.
    for seed in TRAINING_SEEDS:
        reference_dir = SOURCE_RUN / 'route_bc_ppo' / f'seed-{seed}'
        reference_model = PPO.load(reference_dir / 'best.zip', device='cpu')
        reference_rows = evaluate(test_scenes, reference_model, seed)
        summary_rows.append({'condition': 'fixed_assignment_reference', 'seed': seed,
                             **summarize_rows(reference_rows)})
        episode_rows.extend({'condition': 'fixed_assignment_reference', 'seed': seed, **row}
                            for row in reference_rows)

    for seed in TRAINING_SEEDS:
        run_dir = OUTPUT / 'flexible_route_bc_ppo' / f'seed-{seed}'
        run_dir.mkdir(parents=True)
        train_env = Monitor(
            RandomBarrierEnv(scene(np.random.default_rng(seed + 1)), **ENV_CONFIG),
            str(run_dir / 'training.monitor.csv'),
            info_keywords=('solved', 'miss_distance'),
        )
        model = PPO('MlpPolicy', train_env, seed=seed, verbose=0, **PPO_CONFIG)
        losses, bc_stats = behavior_clone_fixed_budget(
            model, flex_obs, flex_actions, seed=seed,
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
                print(f'flexible_route_bc_ppo seed={seed} steps={self.num_timesteps} '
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
        test_rows = evaluate(test_scenes, selected, seed)
        write_csv(run_dir / 'test.csv', test_rows)
        summary_rows.append({'condition': 'flexible_assignment_policy', 'seed': seed,
                             **summarize_rows(test_rows)})
        episode_rows.extend({'condition': 'flexible_assignment_policy', 'seed': seed, **row}
                            for row in test_rows)
        write_csv(OUTPUT / 'summary.csv', summary_rows)
        write_csv(OUTPUT / 'test-episodes.csv', episode_rows)
        train_env.close()
        print(f'finished flexible policy seed {seed}', flush=True)

    (OUTPUT / 'summary.json').write_text(json.dumps(summary_rows, indent=2) + '\n')
    base = [row for row in summary_rows if row['condition'] == 'fixed_assignment_reference']
    flexible = [row for row in summary_rows if row['condition'] == 'flexible_assignment_policy']
    mean_base = statistics.mean(row['solve_rate'] for row in base)
    mean_flexible = statistics.mean(row['solve_rate'] for row in flexible)
    mean_base_invalid = statistics.mean(row['mean_invalid_actions'] for row in base)
    mean_flexible_invalid = statistics.mean(row['mean_invalid_actions'] for row in flexible)
    report = [
        '# Switched mirror identity: learned policy test',
        '',
        '## Design',
        '',
        'This test builds on the route-teacher-v2 behavior-cloning + PPO experiment. It deterministically rebuilt the fixed-order 256-route demonstration corpus and confirmed that its observations and actions exactly match the saved source archive. The flexible planner then generated routes to either witness permutation from the exact same 256 puzzle/start pairs.',
        '',
        f'Both policies use seeds {", ".join(map(str, TRAINING_SEEDS))}, {PPO_TIMESTEPS:,} PPO environment steps per seed, the same PPO configuration, validation bank, checkpoint-selection rule, 64-scene held-out test bank, and matched evaluation action seeds. Behavior cloning used {BC_EPOCHS} epochs and the same {BC_REFERENCE_TRANSITIONS:,} sample slots per epoch and batch size for both conditions. Flexible route transitions were resampled to match the fixed baseline BC update budget.',
        '',
        '## Held-out test',
        '',
        '| Policy | Seed 0 | Seed 1 | Seed 2 | Mean solve rate | Mean invalid actions / episode |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for condition, label in [('fixed_assignment_reference', 'Fixed witness order · saved baseline'),
                             ('flexible_assignment_policy', 'Either witness order · new policy')]:
        rows = [row for row in summary_rows if row['condition'] == condition]
        by_seed = {row['seed']: row for row in rows}
        rates = [by_seed[seed]['solve_rate'] for seed in TRAINING_SEEDS]
        invalids = [by_seed[seed]['mean_invalid_actions'] for seed in TRAINING_SEEDS]
        report.append('| ' + label + ' | '
                      + ' | '.join(f'{rate:.1%}' for rate in rates)
                      + f' | {statistics.mean(rates):.1%} ± {statistics.pstdev(rates):.1%}'
                      + f' | {statistics.mean(invalids):.1f} |')
    report += [
        '',
        f'Paired-seed mean solve-rate change was {(mean_flexible - mean_base)*100:+.1f} percentage points. Mean invalid actions changed by {mean_flexible_invalid - mean_base_invalid:+.1f} per episode. The evaluation is exploratory (three seeds) and tests this fixed certified barrier family only.',
        '',
        '## Demonstration data',
        '',
        f'The fixed corpus has {len(fixed_actions):,} transitions; the flexible planner corpus has {len(flex_actions):,}. The flexible planner selected the original witness order in {manifest["flexible_selected_goal_orders"]["fixed"]} demonstrations and the switched order in {manifest["flexible_selected_goal_orders"]["switched"]}. BC minibatch updates and PPO steps were matched to the fixed baseline.',
        '',
        'This tests the learned policy resulting from flexible planner demonstrations. It does not add explicit mirror permutation augmentation, so any remaining label preference is left for a separate ablation.',
        '',
        '## Files',
        '',
        '- `summary.csv` and `summary.json`: held-out results by condition and seed.',
        '- `test-episodes.csv`: paired per-scene outcomes.',
        '- `paired-training-routes.json`: same training puzzles/starts and the two teacher routes.',
        '- `flexible-demonstrations.npz`: observation/action corpus used for BC.',
        '- `manifest.json`: source hashes, matched settings, and planner configuration.',
        '',
    ]
    (OUTPUT / 'RESULTS.md').write_text('\n'.join(report))
    manifest['results'] = {'fixed_mean_solve_rate': mean_base,
                           'flexible_mean_solve_rate': mean_flexible,
                           'fixed_mean_invalid_actions': mean_base_invalid,
                           'flexible_mean_invalid_actions': mean_flexible_invalid}
    (OUTPUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Finished switched mirror policy experiment: {OUTPUT}', flush=True)


if __name__ == '__main__':
    main()
