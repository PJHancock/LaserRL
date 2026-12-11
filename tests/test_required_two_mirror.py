import math
from pathlib import Path
import sys
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
sys.path.insert(0, str(PROJECT_ROOT / 'experiments' / 'scripts'))

from optics_env import ContinuousOpticsEnv, Puzzle
from required_two_mirror_test import CONDITIONS, SOURCE, TARGET, RADIUS, make_banks, scene


class RequiredTwoMirrorTests(unittest.TestCase):
    def test_witness_and_geometric_bound(self):
        rng = np.random.default_rng(2026)
        for _ in range(50):
            puzzle = scene(rng)
            x, _, _, bottom = puzzle.obstacles[0]
            bound = SOURCE[1] + (TARGET[1]+RADIUS-SOURCE[1])*(x-SOURCE[0])/(TARGET[0]-RADIUS-SOURCE[0])
            self.assertLess(bound, bottom)
            env = ContinuousOpticsEnv(puzzle)
            trace = env.trace_beam(env.validate_poses(puzzle.solution))
            self.assertTrue(trace['solved'])
            self.assertEqual(trace['hits'], [0, 1])

    def test_one_mirror_candidates_cannot_solve(self):
        puzzle = scene(np.random.default_rng(1))
        single = Puzzle(source=puzzle.source, target=puzzle.target, target_radius=puzzle.target_radius,
                        obstacles=puzzle.obstacles, solution=(puzzle.solution[0],))
        env = ContinuousOpticsEnv(single)
        for x in np.linspace(.20, puzzle.obstacles[0][0]-.11, 12):
            for angle in np.linspace(0, math.pi, 180, endpoint=False):
                self.assertFalse(env.trace_beam([[x, .50, angle]])['solved'])

    def test_start_banks_share_layouts_and_are_unsolved(self):
        banks = make_banks(100, 200, 12)
        for i in range(12):
            self.assertEqual(banks['near_witness'][i]['puzzle'], banks['random_start'][i]['puzzle'])
            for condition in CONDITIONS:
                ep = banks[condition][i]
                from optics_experiment import puzzle_from_data
                env = ContinuousOpticsEnv(puzzle_from_data(ep['puzzle']))
                obs, info = env.reset(options={'mirror_poses': ep['mirror_poses']})
                self.assertFalse(info['solved'])
                self.assertTrue(env.observation_space.contains(obs))


if __name__ == '__main__':
    unittest.main()
