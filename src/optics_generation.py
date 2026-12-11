"""Procedural generation of solvable optics scenes."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from optics_env import Puzzle


def _segment_intersects_rect(start, end, rect, padding=0.0):
    """Return whether a finite segment intersects an expanded rectangle."""
    x, y, width, height = rect
    lower = np.array([x - padding, y - padding], dtype=float)
    upper = np.array([x + width + padding, y + height + padding], dtype=float)
    start = np.asarray(start, dtype=float)
    delta = np.asarray(end, dtype=float) - start
    near, far = 0.0, 1.0
    for axis in range(2):
        if abs(delta[axis]) < 1e-12:
            if start[axis] < lower[axis] or start[axis] > upper[axis]:
                return False
            continue
        first, second = sorted(
            ((lower[axis] - start[axis]) / delta[axis],
             (upper[axis] - start[axis]) / delta[axis])
        )
        near = max(near, first)
        far = min(far, second)
        if near > far:
            return False
    return True


def _point_rect_distance(point, rect):
    x, y, width, height = rect
    closest = np.clip(point, [x, y], [x + width, y + height])
    return float(np.linalg.norm(np.asarray(point) - closest))


@dataclass(frozen=True)
class RandomSceneGenerator:
    """Generate a new box layout and a verified mirror solution per episode.

    Source and target positions vary by default; the source points inward from
    a wall. Box dimensions and puzzle physics stay fixed. Boxes are sampled
    uniformly from the board subject to source, target, witness-path, and mirror
    clearance constraints. The solution is stored only as a solvability witness;
    it is not included in the agent observation.
    """

    box_count: int
    mirror_count: int
    box_width: float = 0.12
    box_height: float = 0.14
    mirror_length: float = 0.20
    source: tuple[float, float] = (0.08, 0.50)
    target: tuple[float, float] = (0.80, 0.82)
    target_radius: float = 0.04
    source_angle: float = 0.0
    max_attempts: int = 3000
    randomize_source_target: bool = True

    def __post_init__(self):
        object.__setattr__(self, 'source', tuple(self.source))
        object.__setattr__(self, 'target', tuple(self.target))
        if self.box_count < 0 or self.mirror_count < 1:
            raise ValueError("box_count must be nonnegative and mirror_count must be positive")
        if self.box_width <= 0 or self.box_height <= 0:
            raise ValueError("Box dimensions must be positive")
        if self.box_width >= 1 or self.box_height >= 1:
            raise ValueError("Boxes must fit inside the board")

    def __call__(self, rng: np.random.Generator) -> Puzzle:
        """Sample one solvable puzzle using the supplied seeded RNG."""
        from optics_env import ContinuousOpticsEnv

        for _ in range(self.max_attempts):
            if self.randomize_source_target:
                wall = int(rng.integers(4))
                position = float(rng.uniform(0.1, 0.9))
                source, source_angle = (
                    ((0.0, position), 0.0),
                    ((1.0, position), math.pi),
                    ((position, 0.0), math.pi / 2),
                    ((position, 1.0), -math.pi / 2),
                )[wall]
                target = rng.uniform(self.target_radius + 0.02, 1 - self.target_radius - 0.02, size=2)
            else:
                source, source_angle, target = self.source, self.source_angle, self.target
            source = np.asarray(source, dtype=float)
            target = np.asarray(target, dtype=float)
            waypoints = rng.uniform(0.16, 0.84, size=(self.mirror_count, 2))
            direction = np.array(
                [math.cos(source_angle), math.sin(source_angle)],
                dtype=float,
            )
            boundary_distances = [
                (1 - source[axis]) / direction[axis]
                if direction[axis] > 1e-12
                else -source[axis] / direction[axis]
                if direction[axis] < -1e-12
                else np.inf
                for axis in range(2)
            ]
            max_distance = min(distance for distance in boundary_distances if distance > 0)
            min_mirror_distance = max(0.22, self.mirror_length + 0.02)
            max_mirror_distance = max_distance - self.mirror_length / 2 - 0.02
            if max_mirror_distance <= min_mirror_distance:
                raise ValueError('Source ray does not leave enough room for the first mirror')
            first_distance = rng.uniform(min_mirror_distance, max_mirror_distance)
            waypoints[0] = source + first_distance * direction
            points = np.vstack((source, waypoints, target))
            if not self._well_spaced(points):
                continue

            solution = self._mirror_solution(points)
            if solution is None:
                continue

            obstacles = self._sample_boxes(rng, points, solution)
            if obstacles is None:
                continue

            puzzle = Puzzle(
                name=f"boxes-{self.box_count}-mirrors-{self.mirror_count}",
                source=tuple(source),
                source_angle=source_angle,
                target=tuple(target),
                target_radius=self.target_radius,
                mirror_length=self.mirror_length,
                solution=tuple(tuple(float(value) for value in pose) for pose in solution),
                obstacles=tuple(obstacles),
            )
            try:
                env = ContinuousOpticsEnv(puzzle)
                env.validate_poses(puzzle.solution)
                trace = env.trace_beam(puzzle.solution)
            except ValueError:
                continue
            if trace["solved"] and trace["hits"] == list(range(self.mirror_count)):
                return puzzle

        raise RuntimeError(
            "Could not generate a solvable scene; reduce the box count or adjust geometry"
        )

    def _well_spaced(self, points):
        clearance = self.mirror_length + 0.025
        for i, point in enumerate(points[1:-1], start=1):
            if np.linalg.norm(point - points[i - 1]) < clearance:
                return False
            if np.linalg.norm(points[i + 1] - point) < clearance:
                return False
            if any(np.linalg.norm(point - previous) < clearance for previous in points[1:i]):
                return False
        return True

    def _mirror_solution(self, points):
        solution = []
        for index, point in enumerate(points[1:-1], start=1):
            incoming = point - points[index - 1]
            outgoing = points[index + 1] - point
            incoming_angle = math.atan2(incoming[1], incoming[0])
            outgoing_angle = math.atan2(outgoing[1], outgoing[0])
            turn = (outgoing_angle - incoming_angle + math.pi) % (2 * math.pi) - math.pi
            if abs(turn) < 0.22 or abs(abs(turn) - math.pi) < 0.12:
                return None
            tangent_angle = (incoming_angle + outgoing_angle) / 2
            solution.append((float(point[0]), float(point[1]), tangent_angle % math.pi))
        return np.asarray(solution, dtype=float)

    def _sample_boxes(self, rng, points, solution):
        obstacles = []
        half_length = self.mirror_length / 2
        for _ in range(self.box_count):
            accepted = None
            for _ in range(500):
                x = float(rng.uniform(0.015, 0.985 - self.box_width))
                y = float(rng.uniform(0.015, 0.985 - self.box_height))
                candidate = (x, y, self.box_width, self.box_height)
                if _point_rect_distance(points[0], candidate) < 0.025:
                    continue
                if _point_rect_distance(points[-1], candidate) < self.target_radius + 0.015:
                    continue
                if any(_point_rect_distance(pose[:2], candidate) < half_length + 0.02 for pose in solution):
                    continue
                segments = zip(points[:-1], points[1:])
                if any(_segment_intersects_rect(a, b, candidate, padding=0.002) for a, b in segments):
                    continue
                if any(_boxes_overlap(candidate, existing, padding=0.02) for existing in obstacles):
                    continue
                accepted = candidate
                break
            if accepted is None:
                return None
            obstacles.append(accepted)
        return obstacles


def _boxes_overlap(first, second, padding=0.0):
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    return not (
        ax + aw + padding <= bx
        or bx + bw + padding <= ax
        or ay + ah + padding <= by
        or by + bh + padding <= ay
    )
