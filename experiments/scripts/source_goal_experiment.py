"""Train four single-mirror policies on fixed or randomized source and goal."""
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

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from _project import source_path
from optics_env import ContinuousOpticsEnv, Puzzle
from optics_experiment import rollout_scenes, summarize

CONDITIONS = {
    '1_fixed_source_fixed_goal': {'source': 'fixed', 'goal': 'fixed'},
    '2_fixed_source_random_goal': {'source': 'fixed', 'goal': 'random'},
    '3_random_source_fixed_goal': {'source': 'random', 'goal': 'fixed'},
    '4_random_source_random_goal': {'source': 'random', 'goal': 'random'},
}
FIXED_START = [[.55, .50, 0.0]]
FIXED_SOURCE = (.08, .50)
FIXED_GOAL = (.80, .82)
REFERENCE = Puzzle(name='source-goal-single-mirror', obstacles=())
ENV = dict(max_steps=100, gamma=.99, shaping_scale=1.0, max_move=.05,
           max_rotation=math.pi/12, step_cost=.1, success_reward=10.,
           invalid_cost=.1, max_reflections=32, translation_cost=2., rotation_cost=.4,
           reflection_bonus=0.)
PPO_CONFIG = dict(n_steps=1024, batch_size=64, learning_rate=3e-4,
                  gamma=.99, n_epochs=10, device='cpu')


def sample_scene(rng, condition):
    """Sample legal unsolved starts and verify a movable-mirror solution."""
    for _ in range(1000):
        if condition['source'] == 'fixed':
            source, source_angle = FIXED_SOURCE, 0.0
        else:
            wall = int(rng.integers(4))
            v = float(rng.uniform(.1, .9))
            source, source_angle = (((0., v), 0.), ((1., v), math.pi),
                                    ((v, 0.), math.pi/2), ((v, 1.), -math.pi/2))[wall]
        target = FIXED_GOAL if condition['goal'] == 'fixed' else tuple(rng.uniform(.06, .94, size=2))
        direction = np.array([math.cos(source_angle), math.sin(source_angle)])
        source_point = np.asarray(source)
        for _ in range(64):
            # The wall source has one board-width of ray; the fixed source has .92.
            max_distance = (.92 if condition['source'] == 'fixed' else 1.) - .12
            bounce = source_point + rng.uniform(.22, max_distance)*direction
            out = np.asarray(target) - bounce
            outgoing = math.atan2(out[1], out[0])
            turn = (outgoing - source_angle + math.pi) % (2*math.pi) - math.pi
            if abs(turn) < .22 or abs(abs(turn)-math.pi) < .12:
                continue
            angle = (source_angle + turn/2) % math.pi
            try:
                puzzle = Puzzle(name='source-goal-single-mirror', source=source,
                                source_angle=source_angle, target=target, obstacles=(),
                                solution=((float(bounce[0]), float(bounce[1]), angle),))
                env = ContinuousOpticsEnv(puzzle, **ENV)
                env.validate_poses(puzzle.solution)
                env.validate_poses(FIXED_START)
                witness = env.trace_beam(puzzle.solution)
                if witness['solved'] and witness['hits'] == [0] and not env.trace_beam(FIXED_START)['solved']:
                    return puzzle
            except ValueError:
                continue
    raise RuntimeError('Could not sample a legal, solvable scene')


class SourceGoalEnv(ContinuousOpticsEnv):
    def __init__(self, condition):
        super().__init__(REFERENCE, **ENV)
        self.condition = condition

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        puzzle = sample_scene(self.np_random, self.condition)
        return super().reset(options={'puzzle': puzzle, 'mirror_poses': FIXED_START})


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def save_csv(path, rows):
    with path.open('w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def make_bank(seed, count, spec):
    rng=np.random.default_rng(seed)
    return [{'puzzle': asdict(sample_scene(rng, spec)), 'mirror_poses': FIXED_START} for _ in range(count)]


def evaluate(scenes, model, seed):
    env=ContinuousOpticsEnv(REFERENCE, **ENV)
    try:
        return rollout_scenes(env, scenes, model, action_seed=90000+seed*10000)[0]
    finally:
        env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='experiments/runs-single-source-goal')
    parser.add_argument('--seeds', default='0,1,2,3,4')
    parser.add_argument('--timesteps', type=int, default=262144)
    parser.add_argument('--eval-interval', type=int, default=16384)
    parser.add_argument('--step-cost', type=float, default=ENV['step_cost'])
    parser.add_argument('--translation-cost', type=float, default=ENV['translation_cost'])
    parser.add_argument('--rotation-cost', type=float, default=ENV['rotation_cost'])
    args=parser.parse_args()
    seeds=[int(s) for s in args.seeds.split(',')]
    if not seeds or len(set(seeds)) != len(seeds) or args.timesteps < 1024 or args.timesteps % 1024 or args.eval_interval < 1:
        parser.error('Use distinct seeds, steps divisible by 1024, and a positive evaluation interval')
    costs = [args.step_cost, args.translation_cost, args.rotation_cost]
    if not np.all(np.isfinite(costs)) or min(costs) < 0:
        parser.error('Step and movement costs must be finite and nonnegative')
    ENV.update(step_cost=args.step_cost, translation_cost=args.translation_cost,
               rotation_cost=args.rotation_cost)
    root=Path(args.output); root.mkdir(parents=True, exist_ok=False)
    banks={}
    for i,(name,spec) in enumerate(CONDITIONS.items()):
        banks[name]={'validation': make_bank(51000+i,64,spec), 'test': make_bank(52000+i,128,spec)}
    banks['common_random']=make_bank(53000,128,CONDITIONS['4_random_source_random_goal'])
    save_json(root/'banks.json',banks)
    files=['experiments/scripts/source_goal_experiment.py','src/optics_env.py',
           'src/optics_experiment.py']
    manifest={'format':'source-goal-scenes-v1','puzzle':asdict(REFERENCE),'conditions':CONDITIONS,
              'fixed_mirror_start':FIXED_START,'fixed_source':FIXED_SOURCE,'fixed_goal':FIXED_GOAL,
              'source_sampling':'uniform wall then uniform position [0.1, 0.9], pointing straight inward',
              'goal_sampling':'uniform coordinates [0.06, 0.94], subject to legality, unsolved start, and witness',
              'generator':'64 random witness positions per sampled layout; reject layouts without a verified one-reflection witness or with illegal/solved fixed start',
              'environment':ENV,'ppo':PPO_CONFIG,'seeds':seeds,'timesteps_per_model':args.timesteps,
              'reward_comparison':'Reward costs are configurable; all other environment and PPO settings are held fixed.',
              'validation_interval':args.eval_interval,'bank_seeds':{'validation':'51000 + condition index','test':'52000 + condition index','common_random':53000},
              'validation_count':64,'test_count':128,'common_random_test_count':128,
              'fixed_fixed_note':'identical source, goal, and mirror start in every episode; own test is not a generalization test',
              'selection':'highest validation solve rate; ties use higher mean return, exact ties retain earliest',
              'bank_sha256':hashlib.sha256((root/'banks.json').read_bytes()).hexdigest(),
              'source_sha256':{n:hashlib.sha256(source_path(n).read_bytes()).hexdigest()
                               for n in files},
              'software':{n:importlib.metadata.version(n) for n in ['numpy','gymnasium','stable-baselines3','torch']}}
    save_json(root/'manifest.json',manifest)
    summaries=[]
    for name,spec in CONDITIONS.items():
        for seed in seeds:
            run=root/name/f'seed-{seed}'; run.mkdir(parents=True)
            env=Monitor(SourceGoalEnv(spec),str(run/'training.monitor.csv'),info_keywords=('solved','miss_distance'))
            model=PPO('MlpPolicy',env,seed=seed,verbose=0,**PPO_CONFIG)
            class Validation(BaseCallback):
                def __init__(self):
                    super().__init__(); self.best=(-1.,float('-inf')); self.history=[]; self.last=0
                def evaluate(self):
                    stats=summarize(evaluate(banks[name]['validation'],self.model,seed))
                    self.history.append({'steps':self.num_timesteps,**stats}); save_csv(run/'validation.csv',self.history)
                    score=(stats['solve_rate'],stats['mean_return'])
                    if score>self.best:
                        self.best=score;self.model.save(run/'best');save_json(run/'best.json',{'steps':self.num_timesteps,**stats})
                    print(f'{name} seed={seed} steps={self.num_timesteps} validation={stats["solve_rate"]:.3f}',flush=True)
                def _on_training_start(self): self.evaluate()
                def _on_step(self):
                    if self.num_timesteps-self.last>=args.eval_interval and self.num_timesteps<args.timesteps:
                        self.evaluate();self.last=self.num_timesteps
                    return True
                def _on_training_end(self): self.evaluate()
            started=time.perf_counter();model.learn(total_timesteps=args.timesteps,callback=Validation());model.save(run/'final')
            chosen=PPO.load(run/'best.zip',device='cpu')
            for policy,candidate in [('ppo',chosen),('random',None)]:
                for split,scenes in [('validation',banks[name]['validation']),('test',banks[name]['test']),('common_random_test',banks['common_random'])]:
                    rows=evaluate(scenes,candidate,seed);save_csv(run/f'{policy}-{split}.csv',rows)
                    summaries.append({'condition':name,'seed':seed,'policy':policy,'split':split,**summarize(rows),
                                      'mean_invalid_actions':float(np.mean([r['invalid_actions'] for r in rows]))})
            save_json(run/'runtime.json',{'environment_steps':model.num_timesteps,'seconds':time.perf_counter()-started})
            save_csv(root/'summary.csv',summaries);save_json(root/'summary.json',summaries);env.close()
    print(f'Finished: {root}',flush=True)

if __name__ == '__main__':
    main()
