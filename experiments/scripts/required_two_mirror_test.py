"""Evaluate existing PPO policies on barrier scenes requiring two mirrors."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import shutil

import numpy as np
from stable_baselines3 import PPO

from _project import source_path
from optics_env import ContinuousOpticsEnv, Puzzle
from optics_experiment import puzzle_from_data, rollout_scenes, summarize

SOURCE = (.08, .50)
TARGET = (.80, .82)
RADIUS = .04
CONDITIONS = {'near_witness': {'start': 'near_witness'}, 'random_start': {'start': 'random'}}
SOURCE_RUNS = Path('experiments/runs-progression/boxes-1-mirrors-2')


def scene(rng):
    # A top-attached barrier intercepts the source ray. Every possible one-bounce
    # path crosses its left edge above its bottom, even when the target is
    # expanded to a bounding box. The source and target are to opposite sides.
    wall_x = float(rng.uniform(.35, .40))
    bottom = float(rng.uniform(.72, .76))
    upper_y = SOURCE[1] + (TARGET[1]+RADIUS-SOURCE[1])*(wall_x-SOURCE[0])/(TARGET[0]-RADIUS-SOURCE[0])
    if upper_y >= bottom:
        raise ValueError('Cannot rule out a one-reflection path')
    first, second = (.22, .50), (.22, .84)
    target_angle = math.atan2(TARGET[1]-second[1], TARGET[0]-second[0])
    puzzle = Puzzle(name='required-two-mirrors', source=SOURCE, target=TARGET,
                    target_radius=RADIUS, obstacles=((wall_x, 0., .08, bottom),),
                    solution=((first[0], first[1], math.pi/4),
                              (second[0], second[1], (math.pi/2+target_angle)/2)))
    env = ContinuousOpticsEnv(puzzle)
    env.validate_poses(puzzle.solution)
    trace = env.trace_beam(puzzle.solution)
    if not trace['solved'] or trace['hits'] != [0, 1]:
        raise ValueError('Two-mirror witness did not solve the scene')
    return puzzle


def near_witness(env, rng):
    for _ in range(20000):
        pose = np.asarray(env.puzzle.solution).copy()
        pose[:, :2] += rng.uniform(-.015, .015, size=(2, 2))
        pose[:, 2] += rng.uniform(-.10, .10, size=2)
        try:
            pose = env.validate_poses(pose)
        except ValueError:
            continue
        if not env.trace_beam(pose)['solved']:
            return pose
    raise RuntimeError('Could not sample a legal, unsolved near-witness pose')


def make_banks(layout_seed, start_seed, count):
    layout_rng = np.random.default_rng(layout_seed)
    start_rng = np.random.default_rng(start_seed)
    banks = {name: [] for name in CONDITIONS}
    for index in range(count):
        puzzle = scene(layout_rng)
        env = ContinuousOpticsEnv(puzzle)
        for name in CONDITIONS:
            pose = near_witness(env, start_rng) if name == 'near_witness' else env.sample_poses(start_rng)
            banks[name].append({'layout_index': index, 'puzzle': asdict(puzzle), 'mirror_poses': pose.tolist()})
    return banks


def json_write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def csv_write(path, rows):
    with path.open('w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def evaluate(scenes, model, config, seed):
    puzzle = puzzle_from_data(scenes[0]['puzzle'])
    env = ContinuousOpticsEnv(puzzle, **config)
    try:
        rows, _ = rollout_scenes(env, scenes, model, action_seed=90000+10000*seed)
        return rows
    finally:
        env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='experiments/runs-required-two-mirrors')
    parser.add_argument('--source-runs',type=Path,default=SOURCE_RUNS)
    parser.add_argument('--seeds',default='0,1,2,3,4')
    args=parser.parse_args();seeds=[int(x) for x in args.seeds.split(',')]
    if not seeds or len(seeds)!=len(set(seeds)):
        parser.error('Use distinct seeds')
    source_runs=[args.source_runs/f'seed-{seed}' for seed in seeds]
    configs=[json.loads((run/'config.json').read_text()) for run in source_runs]
    if any(c['boxes']!=1 or c['mirrors']!=2 or c['env']!=configs[0]['env'] for c in configs):
        raise ValueError('Expected compatible one-box, two-mirror models with matching settings')
    config=configs[0]['env']
    root=Path(args.output);root.mkdir(parents=True,exist_ok=False)
    val=make_banks(84001,85001,32);test=make_banks(84002,85002,128)
    banks={name:{'validation':val[name],'test':test[name]} for name in CONDITIONS}
    banks['common_random']=test['random_start']
    json_write(root/'banks.json',banks)
    manifest={'format':'source-goal-scenes-v1','puzzle':asdict(scene(np.random.default_rng(1))),
              'conditions':CONDITIONS,'environment':config,'evaluation_only':True,
              'source_runs':str(args.source_runs),'seeds':seeds,'validation_layouts':32,'test_layouts':128,
              'near_start':'per mirror: uniform position offset ±0.015 per axis and angle offset ±0.1 radians; reject illegal or solved starts',
              'random_start':'uniform legal unsolved joint mirror poses',
              'geometry':'source=(0.08,0.5), target=(0.8,0.82), radius=0.04; vertical obstacle starts at y=0 with x in [0.35,0.40], width 0.08, bottom in [0.72,0.76]',
              'certificate':'The source ray is stopped by the barrier. Any possible first reflection is on the unobstructed initial ray before its left edge. Even the highest line from that ray segment to the target bounding box crosses that edge above the barrier bottom; a one-reflection path is blocked. One finite mirror cannot reflect a straight ray twice without another reflector. The ray tracer verifies the two-mirror witness.',
              'test_distribution_note':'The tall barrier is outside the small-box training distribution; this is an exploratory transfer test. Current environment reproduces the original dynamics only to the extent checked.',
              'source_model_sha256':{str(run/'best.zip'):hashlib.sha256((run/'best.zip').read_bytes()).hexdigest() for run in source_runs},
              'bank_sha256':hashlib.sha256((root/'banks.json').read_bytes()).hexdigest(),
              'source_sha256':{n:hashlib.sha256(source_path(n).read_bytes()).hexdigest()
                               for n in ['experiments/scripts/required_two_mirror_test.py',
                                         'src/optics_env.py', 'src/optics_experiment.py']}}
    json_write(root/'manifest.json',manifest)
    summary=[]
    for name in CONDITIONS:
        for seed,source in zip(seeds,source_runs):
            run=root/name/f'seed-{seed}';run.mkdir(parents=True)
            shutil.copyfile(source/'best.zip',run/'best.zip')
            if (source/'final.zip').exists():shutil.copyfile(source/'final.zip',run/'final.zip')
            model=PPO.load(run/'best.zip',device='cpu')
            for policy,candidate in [('ppo',model),('random',None)]:
                for split,episodes in [('validation',banks[name]['validation']),('test',banks[name]['test'])]:
                    rows=evaluate(episodes,candidate,config,seed)
                    csv_write(run/f'{policy}-{split}.csv',rows)
                    summary.append({'condition':name,'seed':seed,'policy':policy,'split':split,**summarize(rows),
                                    'mean_invalid_actions':float(np.mean([r['invalid_actions'] for r in rows]))})
            csv_write(root/'summary.csv',summary);json_write(root/'summary.json',summary)
            print(f'{name} seed={seed} evaluated',flush=True)
    print(f'Finished: {root}',flush=True)

if __name__=='__main__':
    main()
