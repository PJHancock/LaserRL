from pathlib import Path
import sys
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
sys.path.insert(0, str(PROJECT_ROOT / 'experiments' / 'scripts'))

from optics_env import ContinuousOpticsEnv
from source_goal_experiment import CONDITIONS, FIXED_GOAL, FIXED_SOURCE, FIXED_START, SourceGoalEnv, sample_scene


class SourceGoalTests(unittest.TestCase):
    def test_scene_distributions_and_witnesses(self):
        for condition in CONDITIONS.values():
            rng = np.random.default_rng(2026)
            sources, targets, walls = set(), set(), set()
            for _ in range(40):
                puzzle = sample_scene(rng, condition)
                env = ContinuousOpticsEnv(puzzle)
                self.assertTrue(env.trace_beam(env.validate_poses(puzzle.solution))['solved'])
                self.assertFalse(env.trace_beam(env.validate_poses(FIXED_START))['solved'])
                self.assertEqual(puzzle.obstacles, ())
                sources.add(puzzle.source)
                targets.add(puzzle.target)
                if condition['source'] == 'random':
                    x, y = puzzle.source
                    walls.add((x == 0, x == 1, y == 0, y == 1))
            if condition['source'] == 'fixed':
                self.assertEqual(sources, {FIXED_SOURCE})
            else:
                self.assertEqual(len(walls), 4)
            if condition['goal'] == 'fixed':
                self.assertEqual(targets, {FIXED_GOAL})
            else:
                self.assertGreater(len(targets), 1)

    def test_seeded_resets_reproduce_scenes(self):
        spec = CONDITIONS['4_random_source_random_goal']
        a, b = SourceGoalEnv(spec), SourceGoalEnv(spec)
        obs_a, _ = a.reset(seed=17)
        obs_b, _ = b.reset(seed=17)
        np.testing.assert_array_equal(obs_a, obs_b)
        self.assertTrue(a.observation_space.contains(obs_a))
        self.assertEqual(a.puzzle, b.puzzle)


if __name__ == '__main__':
    unittest.main()
