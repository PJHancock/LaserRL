"""Plan legal mirror routes, behavior-clone them, then fine-tune PPO.

The teacher is a bidirectional RRT planner in joint mirror-pose space. It plans
between an unsolved start and the scene's verified two-mirror witness, checking
every discrete control-step pose with the environment's exact clearance rules.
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
from optics_env import ContinuousOpticsEnv
from optics_experiment import puzzle_from_data, rollout_scenes, summarize
from required_two_mirror_test import make_banks, scene

ENV_CONFIG = {'max_steps': 100, 'gamma': .99, 'shaping_scale': 1.0,
              'max_move': .05, 'max_rotation': np.pi / 12,
              'step_cost': .01, 'success_reward': 10.0,
              'invalid_cost': .01, 'max_reflections': 32}
PPO_CONFIG = {'n_steps': 1024, 'batch_size': 64, 'learning_rate': 3e-4,
              'gamma': .99, 'n_epochs': 10, 'device': 'cpu'}
SCALES = np.array([.05, .05, np.pi / 12], dtype=float)


def delta(from_pose, to_pose):
    result = np.asarray(to_pose, dtype=float) - np.asarray(from_pose, dtype=float)
    result[:, 2] = (result[:, 2] + np.pi / 2) % np.pi - np.pi / 2
    return result


def distance(a, b):
    return float(np.linalg.norm((delta(a, b) / SCALES).ravel()))


def edge_states(env, start, end):
    """Return legal per-action states along a straight joint-pose edge, else None."""
    start = np.asarray(start, dtype=float)
    difference = delta(start, end)
    action_count = int(np.ceil(np.max(np.abs(difference) / SCALES)))
    if action_count == 0:
        return []
    result = []
    for step in range(1, action_count + 1):
        candidate = start + difference * (step / action_count)
        candidate[:, 2] %= np.pi
        try:
            candidate = env.validate_poses(candidate)
        except ValueError:
            return None
        result.append(candidate)
    return result


def partial_steer(env, start, target, max_actions=4):
    """Advance toward target by up to max_actions legal environment steps."""
    start = np.asarray(start, dtype=float)
    difference = delta(start, target)
    extent = float(np.max(np.abs(difference) / SCALES))
    if extent < 1e-10:
        return []
    alpha = min(1.0, max_actions / extent)
    endpoint = start + alpha * difference
    endpoint[:, 2] %= np.pi
    count = int(np.ceil(np.max(np.abs(delta(start, endpoint)) / SCALES)))
    route = []
    current = start
    for step in range(1, count + 1):
        candidate = start + delta(start, endpoint) * (step / count)
        candidate[:, 2] %= np.pi
        try:
            candidate = env.validate_poses(candidate)
        except ValueError:
            break
        route.append(candidate)
        current = candidate
    return route


class Tree:
    def __init__(self, root):
        self.nodes = [np.asarray(root, dtype=float).copy()]
        self.parents = [-1]

    def nearest(self, pose):
        # Vectorize the same wrapped-angle distance used by `distance`; RRT
        # invokes this for every tree expansion, so Python iteration dominates
        # when replanning from learner-visited states.
        difference = np.asarray(self.nodes) - np.asarray(pose, dtype=float)
        difference[..., 2] = (difference[..., 2] + np.pi / 2) % np.pi - np.pi / 2
        scaled = difference / SCALES
        return int(np.argmin(np.sum(scaled * scaled, axis=(1, 2))))

    def add(self, pose, parent):
        self.nodes.append(np.asarray(pose, dtype=float).copy())
        self.parents.append(parent)
        return len(self.nodes) - 1

    def path(self, index):
        result = []
        while index >= 0:
            result.append(self.nodes[index])
            index = self.parents[index]
        return list(reversed(result))


def sample_legal(env, rng, attempts=1000):
    for _ in range(attempts):
        pose = rng.uniform([.05, .05, 0], [.95, .95, np.pi], size=(2, 3))
        try:
            return env.validate_poses(pose)
        except ValueError:
            pass
    raise RuntimeError('Could not sample a legal joint mirror pose')


def shortcut_route(env, start, route, rng, attempts=200):
    """Replace long legal subpaths with shorter collision-free joint motions."""
    chain = [np.asarray(start, dtype=float).copy()] + [np.asarray(pose, dtype=float).copy()
                                                       for pose in route]
    for _ in range(attempts):
        if len(chain) < 3:
            break
        first = int(rng.integers(0, len(chain) - 2))
        last = int(rng.integers(first + 2, len(chain)))
        direct = edge_states(env, chain[first], chain[last])
        if direct is not None and len(direct) < last - first:
            chain = chain[:first + 1] + direct + chain[last + 1:]
    return chain[1:]


def route_to_witness(env, start, goal=None, rng=None, max_iterations=2500):
    """Return per-action joint poses from start to witness, or None if not found."""
    rng = rng or np.random.default_rng()
    start = env.validate_poses(start)
    goal = env.validate_poses(env.puzzle.solution if goal is None else goal)
    if env.trace_beam(goal)['solved'] is False:
        raise ValueError('Route target must be a solving witness')
    direct = edge_states(env, start, goal)
    if direct is not None:
        return direct

    start_tree, goal_tree = Tree(start), Tree(goal)
    for _ in range(max_iterations):
        target = goal if rng.random() < .15 else sample_legal(env, rng)
        start_index = start_tree.nearest(target)
        extension = partial_steer(env, start_tree.nodes[start_index], target)
        if not extension:
            continue
        meeting = extension[-1]
        start_index = start_tree.add(meeting, start_index)

        goal_index = goal_tree.nearest(meeting)
        current_index = goal_index
        reached = False
        for _ in range(100):
            link = partial_steer(env, goal_tree.nodes[current_index], meeting)
            if not link:
                break
            current_index = goal_tree.add(link[-1], current_index)
            if distance(goal_tree.nodes[current_index], meeting) < 1e-7:
                reached = True
                break
        if reached:
            left = start_tree.path(start_index)
            right = list(reversed(goal_tree.path(current_index)))
            coarse = left + right[1:]
            route = []
            valid_connection = True
            for a, b in zip(coarse[:-1], coarse[1:]):
                segment = edge_states(env, a, b)
                if segment is None:
                    valid_connection = False
                    break
                route.extend(segment)
            if not valid_connection:
                continue
            if route and np.allclose(route[-1], goal, atol=1e-7):
                return shortcut_route(env, start, route, rng)
            if not route and np.allclose(start, goal, atol=1e-7):
                return []
            raise RuntimeError('Planner route did not end at witness')
    return None


def action_to(current, target):
    return np.clip((delta(current, target) / SCALES).reshape(-1), -1, 1).astype(np.float32)


def replay_route(env, start, route, seed=0):
    obs, info = env.reset(seed=seed, options={'mirror_poses': start})
    invalid = 0
    for target in route:
        obs, _, terminated, truncated, info = env.step(action_to(env.mirror_poses, target))
        invalid += int(not info['action_valid'])
        if terminated or truncated:
            break
    return bool(info['solved']), int(info['steps']), invalid


def build_demonstrations(count, seed, max_route_steps=100, max_attempts_per_demo=10):
    rng = np.random.default_rng(seed)
    observations, actions, lengths, failures = [], [], [], 0
    template = scene(rng)
    env = ContinuousOpticsEnv(template, **ENV_CONFIG)
    made = 0
    attempts = 0
    while made < count and attempts < count * max_attempts_per_demo:
        attempts += 1
        puzzle = scene(rng)
        planner_env = ContinuousOpticsEnv(puzzle, **ENV_CONFIG)
        start = sample_legal(planner_env, rng)
        if planner_env.trace_beam(start)['solved']:
            continue
        route = route_to_witness(planner_env, start, rng=rng)
        if route is None or not route or len(route) > max_route_steps:
            failures += 1
            continue
        obs, _ = env.reset(seed=int(rng.integers(2**32 - 1)),
                           options={'puzzle': puzzle, 'mirror_poses': start})
        for target in route:
            action = action_to(env.mirror_poses, target)
            observations.append(obs.copy())
            actions.append(action)
            obs, _, terminated, truncated, info = env.step(action)
            if not info['action_valid']:
                raise RuntimeError('Demonstration action was rejected by the environment')
            if terminated or truncated:
                break
        if not info['solved']:
            failures += 1
            observations = observations[:-len(route)]
            actions = actions[:-len(route)]
            continue
        lengths.append(len(route))
        made += 1
        if made % 25 == 0:
            print(f'planner demonstrations {made}/{count}; failures={failures}', flush=True)
    env.close()
    if made < count:
        raise RuntimeError(f'Only planned {made}/{count} demos after {attempts} attempts')
    return np.asarray(observations, dtype=np.float32), np.asarray(actions, dtype=np.float32), lengths, failures


def behavior_clone(model, observations, actions, epochs, batch_size, seed):
    torch.manual_seed(seed)
    obs = torch.as_tensor(observations, dtype=torch.float32, device=model.device)
    acts = torch.as_tensor(actions, dtype=torch.float32, device=model.device)
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=1e-3)
    losses = []
    for epoch in range(epochs):
        permutation = torch.randperm(len(obs), device=model.device)
        total_loss, total_count = 0.0, 0
        for indices in permutation.split(batch_size):
            distribution = model.policy.get_distribution(obs[indices])
            mean = distribution.distribution.mean
            loss = torch.nn.functional.mse_loss(mean, acts[indices])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
            total_count += len(indices)
        losses.append(total_loss / total_count)
    return losses


class RandomBarrierEnv(ContinuousOpticsEnv):
    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        puzzle = scene(self.np_random)
        return super().reset(seed=int(self.np_random.integers(2**32 - 1)),
                             options={'puzzle': puzzle})


def evaluate(scenes, model, seed):
    env = ContinuousOpticsEnv(puzzle_from_data(scenes[0]['puzzle']), **ENV_CONFIG)
    try:
        return rollout_scenes(env, scenes, model, action_seed=810000 + seed * 1000)[0]
    finally:
        env.close()


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='experiments/runs-route-teacher')
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--timesteps', type=int, default=262144)
    parser.add_argument('--demonstrations', type=int, default=256)
    parser.add_argument('--bc-epochs', type=int, default=60)
    parser.add_argument('--validation-count', type=int, default=32)
    parser.add_argument('--test-count', type=int, default=64)
    parser.add_argument('--eval-interval', type=int, default=16384)
    args = parser.parse_args()
    seeds = [int(item) for item in args.seeds.split(',')]
    if (not seeds or len(set(seeds)) != len(seeds) or args.timesteps < 1024
            or args.timesteps % 1024 or args.demonstrations < 1 or args.bc_epochs < 1):
        parser.error('Use unique seeds, timesteps divisible by 1024, and positive demo/epoch values')
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)

    train_obs, train_actions, route_lengths, planner_failures = build_demonstrations(
        args.demonstrations, 73001)
    np.savez_compressed(root / 'demonstrations.npz', observations=train_obs, actions=train_actions)
    banks = make_banks(73101, 73201, args.test_count)
    validation = make_banks(73301, 73401, args.validation_count)
    write_json(root / 'banks.json', {'validation': validation, 'test': banks})
    teacher_metrics = []
    # Measure whether the route planner itself can connect the held-out random starts.
    planner_rng = np.random.default_rng(73501)
    for index, episode in enumerate(banks['random_start']):
        puzzle = puzzle_from_data(episode['puzzle'])
        env = ContinuousOpticsEnv(puzzle, **ENV_CONFIG)
        start = np.asarray(episode['mirror_poses'], dtype=float)
        route = route_to_witness(env, start, rng=planner_rng)
        replay_solved, replay_steps, replay_invalid = (
            replay_route(env, start, route, seed=76000 + index) if route is not None
            else (False, 0, 0)
        )
        teacher_metrics.append({'episode': index, 'planned': int(route is not None),
                                'steps': len(route) if route is not None else '',
                                'within_horizon': int(route is not None and len(route) <= ENV_CONFIG['max_steps']),
                                'replay_solved': int(replay_solved),
                                'replay_steps': replay_steps,
                                'replay_invalid_actions': replay_invalid})
    write_csv(root / 'route-teacher-coverage.csv', teacher_metrics)

    source_files = ['experiments/scripts/route_teacher_experiment.py',
                    'experiments/scripts/required_two_mirror_test.py', 'src/optics_env.py',
                    'src/optics_experiment.py']
    manifest = {
        'format': 'route-teacher-bc-ppo-v1',
        'task': 'randomized certified scenes requiring both mirrors',
        'conditions': {'ppo': 'PPO trained from scratch on random legal starts',
                       'route_bc_ppo': 'behavior cloning on collision-free planner routes, then PPO fine-tuning'},
        'teacher': 'RRT-Connect in joint mirror pose space; verified witness is goal; all discrete intermediate poses checked with env.validate_poses',
        'planner_demo_count': args.demonstrations, 'planner_demo_failures': planner_failures,
        'demonstration_steps': len(train_actions), 'demo_route_steps_mean': float(np.mean(route_lengths)),
        'behavior_cloning_epochs': args.bc_epochs, 'training_budget_per_model': args.timesteps,
        'seeds': seeds, 'ppo': PPO_CONFIG, 'environment': ENV_CONFIG,
        'validation_count': args.validation_count, 'test_count': args.test_count,
        'software': {name: importlib.metadata.version(name) for name in
                     ['numpy', 'gymnasium', 'stable-baselines3', 'torch']},
        'source_sha256': {name: hashlib.sha256(source_path(name).read_bytes()).hexdigest()
                          for name in source_files},
        'test_note': 'New held-out barrier layouts, one random legal start per layout; same banks for both policies.',
    }
    write_json(root / 'manifest.json', manifest)

    summaries, validations = [], []
    for condition in ('ppo', 'route_bc_ppo'):
        for seed in seeds:
            run = root / condition / f'seed-{seed}'
            run.mkdir(parents=True)
            env = Monitor(RandomBarrierEnv(scene(np.random.default_rng(seed + 1)), **ENV_CONFIG),
                          str(run / 'training.monitor.csv'),
                          info_keywords=('solved', 'miss_distance'))
            model = PPO('MlpPolicy', env, seed=seed, verbose=0, **PPO_CONFIG)
            if condition == 'route_bc_ppo':
                loss_curve = behavior_clone(model, train_obs, train_actions,
                                            args.bc_epochs, PPO_CONFIG['batch_size'], seed)
                write_csv(run / 'behavior-cloning.csv',
                          [{'epoch': i + 1, 'mse': loss} for i, loss in enumerate(loss_curve)])

            class Validation(BaseCallback):
                def __init__(self):
                    super().__init__(); self.best = (-1.0, float('-inf')); self.history = []; self.last = 0

                def evaluate_now(self):
                    rows = evaluate(validation['random_start'], self.model, seed)
                    stats = {**summarize(rows),
                             'mean_invalid_actions': float(np.mean([r['invalid_actions'] for r in rows]))}
                    self.history.append({'steps': self.num_timesteps, **stats})
                    validations.extend({'condition': condition, 'seed': seed, **row}
                                       for row in self.history[-1:])
                    write_csv(run / 'validation.csv', self.history)
                    score = (stats['solve_rate'], stats['mean_return'])
                    if score > self.best:
                        self.best = score; self.model.save(run / 'best')
                    print(f'{condition} seed={seed} steps={self.num_timesteps} '
                          f'validation={stats["solve_rate"]:.3f}', flush=True)

                def _on_training_start(self): self.evaluate_now()
                def _on_step(self):
                    if self.num_timesteps - self.last >= args.eval_interval and self.num_timesteps < args.timesteps:
                        self.evaluate_now(); self.last = self.num_timesteps
                    return True
                def _on_training_end(self): self.evaluate_now()

            started = time.perf_counter()
            model.learn(total_timesteps=args.timesteps, callback=Validation())
            model.save(run / 'final')
            write_json(run / 'runtime.json', {'environment_steps': model.num_timesteps,
                                               'seconds_including_validation': time.perf_counter() - started})
            best_model = PPO.load(run / 'best.zip', device='cpu')
            rows = evaluate(banks['random_start'], best_model, seed)
            write_csv(run / 'test.csv', rows)
            summaries.append({'condition': condition, 'seed': seed, **summarize(rows),
                              'mean_invalid_actions': float(np.mean([r['invalid_actions'] for r in rows]))})
            write_csv(root / 'summary.csv', summaries)
            write_json(root / 'summary.json', summaries)
            env.close()
    print(f'Finished route teacher experiment: {root}', flush=True)


if __name__ == '__main__':
    main()
