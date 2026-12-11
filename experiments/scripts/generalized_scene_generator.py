"""Sample randomized scenes with a geometric one-bounce barrier certificate.

In canonical coordinates, the source enters from the left edge and travels right.
The single rectangular barrier extends from the lower edge. Its height is chosen
above the highest possible crossing of any source-ray-to-target-circle segment,
for every legal first mirror location before the barrier. Thus no direct or
one-reflection route can reach the target. A randomized two-reflection witness
is then checked with the environment's exact collision and ray-tracing code.
Finally, the whole scene is rotated/reflected so the source can enter from any
board edge.
"""
from __future__ import annotations

import math

import numpy as np

from _project import source_path  # noqa: F401 (adds src/ to sys.path)
from optics_env import ContinuousOpticsEnv, Puzzle


class GeneralizedRequiredTwoSceneGenerator:
    """Generate certified layouts with randomized source, target, mirrors, box."""

    def __init__(self, *, randomize_endpoints=True, max_layout_attempts=5000):
        self.randomize_endpoints = bool(randomize_endpoints)
        self.max_layout_attempts = int(max_layout_attempts)
        self.layouts_examined = 0
        self.layouts_rejected = 0

    def __call__(self, rng):
        for _ in range(self.max_layout_attempts):
            self.layouts_examined += 1
            candidate = self._canonical_candidate(rng)
            if candidate is None:
                self.layouts_rejected += 1
                continue
            return self._transform(candidate, int(rng.integers(8)))
        raise RuntimeError('Could not generate a certified two-mirror layout')

    def _canonical_candidate(self, rng):
        radius, mirror_length = .035, .18
        source_y = float(rng.uniform(.28, .53)) if self.randomize_endpoints else .44
        target = (float(rng.uniform(.80, .96)),
                  float(rng.uniform(.76, .94)) if self.randomize_endpoints else .85)
        box_x = float(rng.uniform(.31, .43))
        box_width = float(rng.uniform(.055, .105))

        # Any legal first mirror must remain at least half a mirror plus clearance
        # from the source. At this earliest possible first hit, the target's
        # upper tangent gives the largest crossing height at the box's left face.
        earliest_hit_x = mirror_length / 2 + .025
        target_top = min(.985, target[1] + radius)
        max_crossing = source_y + (target_top - source_y) * (
            (box_x - earliest_hit_x) / (target[0] - earliest_hit_x)
        )
        box_height = float(max_crossing + rng.uniform(.035, .11))
        if box_height > .96 or box_x + box_width > .57:
            return None
        obstacle = (box_x, 0.0, box_width, box_height)

        # Pick two random reflection points: the first lies on the incoming
        # source ray before the barrier; the second lies beyond and above it.
        for _ in range(150):
            first = np.array([rng.uniform(.16, box_x - .12), source_y])
            second = np.array([rng.uniform(box_x + box_width + .16, .84),
                               rng.uniform(box_height + .055, .96)])
            if np.linalg.norm(second - first) < mirror_length + .05:
                continue
            points = [np.array([0.0, source_y]), first, second, np.asarray(target)]
            solution = []
            for index, point in enumerate(points[1:-1], start=1):
                incoming = point - points[index - 1]
                outgoing = points[index + 1] - point
                ai, ao = math.atan2(incoming[1], incoming[0]), math.atan2(outgoing[1], outgoing[0])
                turn = (ao - ai + math.pi) % (2 * math.pi) - math.pi
                if abs(turn) < .20 or abs(abs(turn) - math.pi) < .12:
                    break
                solution.append((point[0], point[1], ((ai + ao) / 2) % math.pi))
            if len(solution) != 2:
                continue
            puzzle = Puzzle(name='generalized-certified-two-mirror', source=(0.0, source_y),
                            source_angle=0.0, target=target, target_radius=radius,
                            mirror_length=mirror_length, solution=tuple(map(tuple, solution)),
                            obstacles=(obstacle,))
            try:
                env = ContinuousOpticsEnv(puzzle)
                env.validate_poses(puzzle.solution)
            except ValueError:
                continue
            trace = env.trace_beam(puzzle.solution)
            if trace['solved'] and trace['hits'] == [0, 1]:
                return puzzle
        return None

    @staticmethod
    def _transform(puzzle, transform_id):
        """Apply one of eight square symmetries, preserving axis-aligned boxes."""
        reflect = transform_id >= 4
        rotation = transform_id % 4

        def point(value):
            x, y = map(float, value)
            if reflect:
                x = 1.0 - x
            for _ in range(rotation):
                x, y = 1.0 - y, x
            return (x, y)

        def angle(value):
            vector = np.array([math.cos(value), math.sin(value)])
            if reflect:
                vector[0] *= -1
            for _ in range(rotation):
                vector = np.array([-vector[1], vector[0]])
            return math.atan2(vector[1], vector[0]) % math.pi

        source, target = point(puzzle.source), point(puzzle.target)
        transformed_obstacles = []
        for x, y, width, height in puzzle.obstacles:
            corners = [point((x, y)), point((x + width, y)),
                       point((x, y + height)), point((x + width, y + height))]
            xs, ys = zip(*corners)
            transformed_obstacles.append((min(xs), min(ys), max(xs)-min(xs), max(ys)-min(ys)))
        solution = tuple((point(pose[:2])[0], point(pose[:2])[1], angle(pose[2]))
                         for pose in puzzle.solution)
        source_vector = np.array([math.cos(puzzle.source_angle), math.sin(puzzle.source_angle)])
        if reflect:
            source_vector[0] *= -1
        for _ in range(rotation):
            source_vector = np.array([-source_vector[1], source_vector[0]])
        result = Puzzle(name=puzzle.name, source=source,
                        source_angle=math.atan2(source_vector[1], source_vector[0]),
                        target=target, target_radius=puzzle.target_radius,
                        mirror_length=puzzle.mirror_length, solution=solution,
                        obstacles=tuple(transformed_obstacles))
        env = ContinuousOpticsEnv(result)
        env.validate_poses(result.solution)
        trace = env.trace_beam(result.solution)
        if not trace['solved'] or trace['hits'] != [0, 1]:
            raise RuntimeError('Square symmetry failed to preserve the witness')
        return result
