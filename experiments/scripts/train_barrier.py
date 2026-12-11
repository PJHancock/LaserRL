"""Train PPO from scratch on certified two-mirror barrier scenes."""
from __future__ import annotations

import argparse
import csv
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
from optics_env import ContinuousOpticsEnv
from optics_experiment import puzzle_from_data, rollout_scenes, summarize
from required_two_mirror_test import scene, near_witness

CONDITIONS = {
    'near_witness': {'start': 'near_witness'},
    'random_start': {'start': 'random'},
}
PPO_CONFIG = {'n_steps': 1024, 'batch_size': 64, 'learning_rate': 3e-4,
              'gamma': .99, 'n_epochs': 10, 'device': 'cpu'}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class BarrierEnv(ContinuousOpticsEnv):
    def __init__(self, start_kind, config):
        super().__init__(scene(np.random.default_rng(1)), **config)
        self.start_kind = start_kind

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        puzzle=scene(self.np_random)
        self.puzzle=puzzle
        pose=near_witness(self, self.np_random) if self.start_kind=='near_witness' else self.sample_poses(self.np_random)
        return super().reset(options={'puzzle':puzzle, 'mirror_poses':pose})


def evaluate(scenes, model, config, seed):
    env=ContinuousOpticsEnv(puzzle_from_data(scenes[0]['puzzle']), **config)
    try:
        return rollout_scenes(env, scenes, model, action_seed=90000+10000*seed)[0]
    finally:
        env.close()


def stats(rows):
    return {**summarize(rows),
            'mean_invalid_actions':float(np.mean([r['invalid_actions'] for r in rows])),
            'episodes_50plus_invalid':sum(r['invalid_actions']>=50 for r in rows)/len(rows)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='experiments/runs-barrier-training')
    parser.add_argument('--banks-from',type=Path,default=Path('experiments/runs-required-two-mirrors'))
    parser.add_argument('--seeds',default='0,1,2,3,4')
    parser.add_argument('--timesteps',type=int,default=262144)
    parser.add_argument('--eval-interval',type=int,default=16384)
    args=parser.parse_args()
    seeds=[int(s) for s in args.seeds.split(',')]
    if not seeds or len(set(seeds))!=len(seeds) or args.timesteps<1024 or args.timesteps%1024 or args.eval_interval<1:
        parser.error('Use distinct seeds, timesteps divisible by 1024, and a positive evaluation interval')
    previous=json.loads((args.banks_from/'manifest.json').read_text())
    raw_banks=(args.banks_from/'banks.json').read_bytes()
    if hashlib.sha256(raw_banks).hexdigest()!=previous['bank_sha256']:
        raise ValueError('Benchmark bank does not match its recorded hash')
    banks=json.loads(raw_banks)
    if set(CONDITIONS)-set(banks):
        raise ValueError('Both near-witness and random-start banks are required')
    config=previous['environment']
    root=Path(args.output); root.mkdir(parents=True,exist_ok=False)
    (root/'banks.json').write_bytes(raw_banks)
    source_names=['experiments/scripts/train_barrier.py',
                  'experiments/scripts/required_two_mirror_test.py',
                  'src/optics_env.py', 'src/optics_experiment.py']
    manifest={'format':'source-goal-scenes-v1','puzzle':previous['puzzle'],
              'conditions':CONDITIONS,'environment':config,'ppo':PPO_CONFIG,
              'training':'fresh policy for each condition and seed; new certified barrier each episode',
              'seeds':seeds,'timesteps_per_model':args.timesteps,'validation_interval':args.eval_interval,
              'bank_source':str(args.banks_from),'bank_sha256':previous['bank_sha256'],
              'benchmark_usage':'validation selects each condition checkpoint; previously evaluated test is exploratory, not an untouched final holdout',
              'selection':'highest own-start validation solve rate; ties use higher mean return; exact ties retain earliest',
              'start_distributions':{'near_witness':previous['near_start'],'random_start':previous['random_start']},
              'collision_rule':'all mirror actions applied jointly; the complete action is rejected if any proposed pose is invalid',
              'source_sha256':{n:hashlib.sha256(source_path(n).read_bytes()).hexdigest()
                               for n in source_names},
              'software':{n:importlib.metadata.version(n) for n in ['numpy','gymnasium','stable-baselines3','torch']}}
    write_json(root/'manifest.json',manifest)
    summary=[]
    for name,spec in CONDITIONS.items():
        for seed in seeds:
            run=root/name/f'seed-{seed}';run.mkdir(parents=True)
            env=Monitor(BarrierEnv(spec['start'],config),str(run/'training.monitor.csv'),
                        info_keywords=('solved','miss_distance'))
            model=PPO('MlpPolicy',env,seed=seed,verbose=0,**PPO_CONFIG)
            class Validation(BaseCallback):
                def __init__(self):
                    super().__init__();self.best=(-1.,float('-inf'));self.history=[];self.last=0
                def evaluate(self):
                    metrics=stats(evaluate(banks[name]['validation'],self.model,config,seed))
                    self.history.append({'steps':self.num_timesteps,**metrics})
                    write_csv(run/'validation.csv',self.history)
                    score=(metrics['solve_rate'],metrics['mean_return'])
                    if score>self.best:
                        self.best=score;self.model.save(run/'best');write_json(run/'best.json',{'steps':self.num_timesteps,**metrics})
                    print(f'{name} seed={seed} steps={self.num_timesteps} validation={metrics["solve_rate"]:.3f} invalid={metrics["mean_invalid_actions"]:.1f}',flush=True)
                def _on_training_start(self):self.evaluate()
                def _on_step(self):
                    if self.num_timesteps-self.last>=args.eval_interval and self.num_timesteps<args.timesteps:
                        self.evaluate();self.last=self.num_timesteps
                    return True
                def _on_training_end(self):self.evaluate()
            started=time.perf_counter()
            model.learn(total_timesteps=args.timesteps,callback=Validation())
            model.save(run/'final')
            selected=PPO.load(run/'best.zip',device='cpu')
            for policy,candidate in [('ppo',selected),('random',None)]:
                for split,scenes in [('validation',banks[name]['validation']),('test',banks[name]['test']),
                                     ('near_witness_test',banks['near_witness']['test']),
                                     ('random_start_test',banks['random_start']['test'])]:
                    rows=evaluate(scenes,candidate,config,seed)
                    write_csv(run/f'{policy}-{split}.csv',rows)
                    summary.append({'condition':name,'seed':seed,'policy':policy,'split':split,**stats(rows)})
            write_json(run/'runtime.json',{'environment_steps':model.num_timesteps,'seconds':time.perf_counter()-started})
            write_csv(root/'summary.csv',summary);write_json(root/'summary.json',summary)
            env.close()
    print(f'Finished: {root}',flush=True)

if __name__=='__main__':
    main()
