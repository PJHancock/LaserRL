"""Export planner routes from the route-teacher test bank for viewer playback."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from optics_env import ContinuousOpticsEnv
from optics_experiment import puzzle_from_data
from route_teacher_experiment import ENV_CONFIG, replay_route, route_to_witness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path('experiments/runs-route-teacher-v2'))
    parser.add_argument('--count', type=int, default=16)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    source = args.runs / 'banks.json'
    output = args.output or args.runs / 'route-demonstrations.json'
    banks = json.loads(source.read_text())
    test = banks['test']['random_start']
    if not 1 <= args.count <= len(test):
        parser.error(f'count must be between 1 and {len(test)}')
    rng = np.random.default_rng(79501)
    demonstrations = []
    for index, episode in enumerate(test[:args.count]):
        puzzle = puzzle_from_data(episode['puzzle'])
        env = ContinuousOpticsEnv(puzzle, **ENV_CONFIG)
        start = np.asarray(episode['mirror_poses'], dtype=float)
        route = route_to_witness(env, start, rng=rng)
        if route is None:
            raise RuntimeError(f'No route found for test start {index}')
        solved, steps, invalid = replay_route(env, start, route, seed=79600 + index)
        if not solved or invalid:
            raise RuntimeError(f'Route failed replay for test start {index}')
        demonstrations.append({'index': index, 'puzzle': episode['puzzle'],
                               'start': start.tolist(),
                               'route': [pose.tolist() for pose in route],
                               'steps': steps})
        print(f'exported route demo {index + 1}/{args.count}: {steps} steps', flush=True)
    output.write_text(json.dumps(demonstrations, indent=2, allow_nan=False) + '\n')
    print(f'Saved {len(demonstrations)} viewer-ready demonstrations to {output}')


if __name__ == '__main__':
    main()
