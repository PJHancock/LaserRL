import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from gymnasium.utils.env_checker import check_env

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
sys.path.insert(0, str(PROJECT_ROOT / 'experiments' / 'scripts'))

from optics_env import ContinuousOpticsEnv, Puzzle, puzzle_named
from optics_experiment import prepare, load_splits, rollout, summarize
from optics_render import save_playback
from optics_generation import RandomSceneGenerator


class OpticsTests(unittest.TestCase):
    def test_reflection_bonus_once_per_mirror_and_resets(self):
        env = ContinuousOpticsEnv(puzzle_named('relay'), reflection_bonus=1.0)
        start = np.array(env.puzzle.solution)
        start[1, 2] += .2
        obs, _ = env.reset(options={'mirror_poses': start})
        self.assertTrue(env.observation_space.contains(obs))
        np.testing.assert_equal(obs[-2:], [0, 0])
        obs, _, terminated, _, info = env.step(np.zeros(6))
        self.assertFalse(terminated)
        self.assertEqual(info['reflected_mirrors'], (0, 1))
        self.assertEqual(info['reflection_reward'], 2.0)
        np.testing.assert_equal(obs[-2:], [1, 1])
        _, _, _, _, info = env.step(np.zeros(6))
        self.assertEqual(info['reflection_reward'], 0.0)
        obs, _ = env.reset(options={'mirror_poses': start})
        np.testing.assert_equal(obs[-2:], [0, 0])

    def test_random_scenes_have_wall_sources_and_solvable_witnesses(self):
        for boxes, mirrors in ((1, 1), (1, 2), (2, 2), (2, 3)):
            rng = np.random.default_rng(2026)
            generator = RandomSceneGenerator(boxes, mirrors)
            walls, targets = set(), set()
            for _ in range(20):
                puzzle = generator(rng)
                x, y = puzzle.source
                walls.add((x == 0, x == 1, y == 0, y == 1))
                targets.add(puzzle.target)
                env = ContinuousOpticsEnv(puzzle)
                self.assertTrue(env.trace_beam(puzzle.solution)['solved'])
                observation, _ = env.reset(seed=42)
                self.assertTrue(env.observation_space.contains(observation))
            self.assertEqual(len(walls), 4)
            self.assertEqual(len(targets), 20)

    def test_both_mirror_proposals_are_applied(self):
        env = ContinuousOpticsEnv(puzzle_named('relay'))
        env.reset(seed=1)
        before = env.mirror_poses.copy()
        _, _, _, _, info = env.step([0, 0, 0.1, 0, 0, 0.5])
        self.assertTrue(info['action_valid'])
        self.assertAlmostEqual(env.mirror_poses[0, 2], (before[0, 2] + 0.1 * env.max_rotation) % np.pi)
        self.assertAlmostEqual(env.mirror_poses[1, 2], (before[1, 2] + 0.5 * env.max_rotation) % np.pi)

    def test_invalid_joint_action_rejects_both_mirrors(self):
        puzzle = Puzzle(source=(0.08, 0.5), target=(0.8, 0.82), obstacles=(),
                        solution=((0.3, 0.5, math.pi / 4),
                                  (0.3, 0.8, (math.pi / 2 + math.atan2(.02, .5)) / 2)))
        env = ContinuousOpticsEnv(puzzle)
        initial = [[.4, .3, 0], [.62, .3, 0]]
        env.reset(options={'mirror_poses': initial})
        _, _, _, _, info = env.step([1, 0, 0, -1, 0, 0])
        self.assertFalse(info['action_valid'])
        np.testing.assert_allclose(env.mirror_poses, initial)

    def test_movement_penalty_uses_applied_motion(self):
        env = ContinuousOpticsEnv(translation_cost=2.0, rotation_cost=0.5)
        env.reset(options={'mirror_poses': [[.55, .5, 0.0]]})
        _, _, _, _, info = env.step([.2, 0, -.1])
        self.assertTrue(info['action_valid'])
        self.assertAlmostEqual(info['translation'], .2 * env.max_move)
        self.assertAlmostEqual(info['rotation'], .1 * env.max_rotation)
        self.assertAlmostEqual(info['movement_penalty'], 2 * info['translation'] + .5 * info['rotation'])

    def test_rejected_action_has_no_movement_penalty(self):
        puzzle = Puzzle(obstacles=(), solution=((.3, .5, math.pi/4), (.3, .8, math.pi/4)))
        env = ContinuousOpticsEnv(puzzle, translation_cost=2.0, rotation_cost=.5)
        env.reset(options={'mirror_poses': [[.4, .3, 0], [.62, .3, 0]]})
        _, _, _, _, info = env.step([1, 0, 0, -1, 0, 0])
        self.assertFalse(info['action_valid'])
        self.assertEqual(info['movement_penalty'], 0)

    def test_gym_api(self):
        check_env(ContinuousOpticsEnv(),skip_render_check=True)

    def test_solution_witnesses_and_circle_hit(self):
        for name in ('single','relay'):
            env=ContinuousOpticsEnv(puzzle_named(name))
            trace=env.trace_beam(env.validate_poses(env.puzzle.solution))
            self.assertTrue(trace['solved'])
            self.assertEqual(trace['stop'],'target')
            end=np.array(trace['segments'][-1][1])
            self.assertAlmostEqual(np.linalg.norm(end-env.puzzle.target),env.puzzle.target_radius)
            self.assertEqual(len(trace['hits']),env.num_mirrors)

    def test_obstacle_blocks_beam_before_target(self):
        puzzle=Puzzle(source=(.08,.5),target=(.8,.5),obstacles=((.3,.4,.1,.2),),
                      solution=((.6,.8,0.0),))
        env=ContinuousOpticsEnv(puzzle)
        trace=env.trace_beam(puzzle.solution)
        self.assertFalse(trace['solved']);self.assertEqual(trace['stop'],'obstacle')
        self.assertAlmostEqual(trace['segments'][0][1][0],.3)

    def test_reflection_limit_and_relay_observation(self):
        env=ContinuousOpticsEnv(puzzle_named('relay'),max_reflections=1)
        trace=env.trace_beam(env.puzzle.solution)
        self.assertFalse(trace['solved'])
        self.assertEqual(trace['stop'],'reflection_limit')
        self.assertEqual(len(trace['hits']),1)
        obs,_=env.reset(seed=1)
        self.assertTrue(env.observation_space.contains(obs))

    def test_reproducible_resets_and_observations(self):
        a,b=ContinuousOpticsEnv(),ContinuousOpticsEnv()
        obs,_=a.reset(seed=4);obs2,_=b.reset(seed=4)
        np.testing.assert_equal(obs,obs2)
        self.assertTrue(a.observation_space.contains(obs))
        rng=np.random.default_rng(55)
        for _ in range(25):
            action=rng.uniform(-1,1,a.action_space.shape)
            x=a.step(action);y=b.step(action)
            np.testing.assert_equal(x[0],y[0]);self.assertEqual(x[1:4],y[1:4])
            self.assertTrue(a.observation_space.contains(x[0]))
            a.validate_poses(a.mirror_poses)
            if x[2] or x[3]:
                break

    def test_solved_transition_and_terminal_potential(self):
        env=ContinuousOpticsEnv()
        start=np.array(env.puzzle.solution)
        start[0,2]+=.2
        env.reset(options={'mirror_poses':start})
        distance=env.trace['distance']
        action=np.zeros(3);action[2]=-.2/env.max_rotation
        _,reward,terminated,truncated,info=env.step(action)
        self.assertTrue(terminated);self.assertFalse(truncated)
        self.assertAlmostEqual(reward,env.success_reward-env.step_cost+distance)
        with self.assertRaises(RuntimeError):
            env.step(action)

    def test_truncation_retains_nonterminal_potential(self):
        env=ContinuousOpticsEnv(max_steps=1)
        env.reset(seed=9);distance=env.trace['distance']
        _,reward,term,trunc,_=env.step(np.zeros(3))
        self.assertFalse(term);self.assertTrue(trunc)
        self.assertAlmostEqual(reward,-env.step_cost+(1-env.gamma)*distance)

    def test_illegal_inputs_and_periodic_orientation(self):
        env=ContinuousOpticsEnv();env.reset(seed=1)
        with self.assertRaises(ValueError):
            env.step([np.nan,0,0])
        with self.assertRaises(ValueError):
            env.reset(options={'mirror_poses':[[0,0,0]]})
        p=np.array(env.puzzle.solution)
        p[0,2]+=math.pi
        np.testing.assert_allclose(env.validate_poses(p),env.puzzle.solution)

    def test_banks_are_disjoint_and_replayable(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'splits.json'
            prepare(SimpleNamespace(puzzle='single',seed=2,train_count=4,validation_count=3,test_count=3,output=str(output)))
            puzzle,data=load_splits(output)
            env=ContinuousOpticsEnv(puzzle,start_poses=data['train'][:1])
            first,_=env.reset(seed=0);second,_=env.reset(seed=99)
            np.testing.assert_equal(first,second)
            rows,frames=rollout(ContinuousOpticsEnv(puzzle,max_steps=2),data['test'],record=True)
            rows2,_=rollout(ContinuousOpticsEnv(puzzle,max_steps=2),data['test'])
            self.assertEqual(rows,rows2)
            self.assertEqual(summarize(rows)['episodes'],3)
            html=save_playback(Path(directory)/'playback.html',puzzle,frames[0])
            self.assertIn('const frames=',html.read_text())
            data['test'][0]=data['train'][0]
            output.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_splits(output)

if __name__=='__main__':
    unittest.main()
