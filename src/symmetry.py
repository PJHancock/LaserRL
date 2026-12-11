"""D4 board-symmetry transforms and an observation/action canonicalizer."""
from __future__ import annotations

import numpy as np
from gymnasium import Wrapper

from optics_env import Puzzle


def transform_point(point, transform_id):
    x, y = map(float, point)
    if transform_id >= 4:
        x = 1.0 - x
    for _ in range(transform_id % 4):
        x, y = 1.0 - y, x
    return np.asarray([x, y], dtype=float)


def transform_vector(vector, transform_id):
    x, y = map(float, vector)
    if transform_id >= 4:
        x = -x
    for _ in range(transform_id % 4):
        x, y = -y, x
    return np.asarray([x, y], dtype=float)


def transform_poses(poses, transform_id):
    transformed = np.asarray(poses, dtype=float).copy()
    for index, pose in enumerate(poses):
        xy = transform_point(pose[:2], transform_id)
        tangent = transform_vector((np.cos(pose[2]), np.sin(pose[2])), transform_id)
        transformed[index] = (xy[0], xy[1], np.arctan2(tangent[1], tangent[0]) % np.pi)
    return transformed


def transform_puzzle(puzzle, transform_id):
    source = transform_point(puzzle.source, transform_id)
    target = transform_point(puzzle.target, transform_id)
    source_direction = transform_vector(
        (np.cos(puzzle.source_angle), np.sin(puzzle.source_angle)), transform_id)
    obstacles = []
    for x, y, width, height in puzzle.obstacles:
        corners = [transform_point(point, transform_id) for point in
                   ((x, y), (x + width, y), (x, y + height), (x + width, y + height))]
        coordinates = np.asarray(corners)
        low, high = coordinates.min(axis=0), coordinates.max(axis=0)
        obstacles.append((low[0], low[1], high[0] - low[0], high[1] - low[1]))
    solution = transform_poses(puzzle.solution, transform_id)
    return Puzzle(name=puzzle.name, source=tuple(source),
                  source_angle=float(np.arctan2(source_direction[1], source_direction[0])),
                  target=tuple(target), target_radius=puzzle.target_radius,
                  mirror_length=puzzle.mirror_length,
                  solution=tuple(map(tuple, solution)), obstacles=tuple(obstacles))


def canonical_transform_id(puzzle):
    """Return the unique D4 transform to source-east with a top-attached barrier."""
    candidates = []
    for transform_id in range(8):
        candidate = transform_puzzle(puzzle, transform_id)
        direction = np.asarray([np.cos(candidate.source_angle), np.sin(candidate.source_angle)])
        top_barrier = any(rect[1] <= 1e-8 for rect in candidate.obstacles)
        if np.linalg.norm(direction - np.asarray([1.0, 0.0])) <= 1e-7 and top_barrier:
            candidates.append(transform_id)
    if len(candidates) != 1:
        raise ValueError(f'Expected exactly one canonical board transform; found {candidates}')
    return candidates[0]


def transform_observation(observation, transform_id, num_mirrors, num_obstacles):
    values = np.asarray(observation, dtype=np.float32).copy()
    mirror_start = 7
    obstacle_start = mirror_start + 4 * num_mirrors
    geometry_end = obstacle_start + 4 * num_obstacles

    values[0:2] = transform_point(values[0:2], transform_id)
    values[2:4] = transform_vector(values[2:4], transform_id)
    values[4:6] = transform_point(values[4:6], transform_id)
    for index in range(num_mirrors):
        offset = mirror_start + 4 * index
        values[offset:offset + 2] = transform_point(values[offset:offset + 2], transform_id)
        theta = .5 * np.arctan2(values[offset + 3], values[offset + 2])
        tangent = transform_vector((np.cos(theta), np.sin(theta)), transform_id)
        new_theta = np.arctan2(tangent[1], tangent[0])
        values[offset + 2:offset + 4] = (np.cos(2 * new_theta), np.sin(2 * new_theta))
    for index in range(num_obstacles):
        offset = obstacle_start + 4 * index
        x, y, width, height = values[offset:offset + 4].astype(float)
        corners = [transform_point(point, transform_id) for point in
                   ((x, y), (x + width, y), (x, y + height), (x + width, y + height))]
        coordinates = np.asarray(corners)
        low, high = coordinates.min(axis=0), coordinates.max(axis=0)
        values[offset:offset + 4] = (low[0], low[1], high[0] - low[0], high[1] - low[1])
    if geometry_end > len(values):
        raise ValueError('Observation geometry does not match the configured mirror/obstacle counts')
    return values


def transform_action(action, transform_id):
    """Transform normalized world-frame actions into canonical-frame actions."""
    result = np.asarray(action, dtype=np.float32).copy().reshape(-1, 3)
    determinant = -1.0 if transform_id >= 4 else 1.0
    for index, movement in enumerate(result):
        movement[:2] = transform_vector(movement[:2], transform_id)
        movement[2] *= determinant
    return result.reshape(-1)


def inverse_transform_action(action, transform_id):
    """Map normalized canonical actions back into the environment frame."""
    result = np.asarray(action, dtype=np.float32).copy().reshape(-1, 3)
    inverse_id = next(candidate for candidate in range(8)
                      if np.allclose(transform_vector(transform_vector((1, 0), transform_id), candidate), (1, 0))
                      and np.allclose(transform_vector(transform_vector((0, 1), transform_id), candidate), (0, 1)))
    determinant = -1.0 if transform_id >= 4 else 1.0
    for index, movement in enumerate(result):
        movement[:2] = transform_vector(movement[:2], inverse_id)
        movement[2] *= determinant
    return result.reshape(-1)


class CanonicalizedEnv(Wrapper):
    """Expose canonicalized observations/actions while retaining world rendering."""
    def __init__(self, env):
        super().__init__(env)
        self.transform_id = 0

    @property
    def steps(self):
        """Forward the episode counter used by the rollout and viewer utilities."""
        return self.env.steps

    def frame(self):
        """Return the underlying world-frame render state for playback."""
        return self.env.frame()

    def reset(self, *, seed=None, options=None):
        observation, info = self.env.reset(seed=seed, options=options)
        puzzle = self.env.unwrapped.puzzle
        self.transform_id = canonical_transform_id(puzzle)
        return transform_observation(observation, self.transform_id,
                                     self.env.unwrapped.num_mirrors,
                                     self.env.unwrapped.num_obstacles), info

    def step(self, action):
        world_action = inverse_transform_action(action, self.transform_id)
        observation, reward, terminated, truncated, info = self.env.step(world_action)
        observation = transform_observation(observation, self.transform_id,
                                            self.env.unwrapped.num_mirrors,
                                            self.env.unwrapped.num_obstacles)
        return observation, reward, terminated, truncated, info
