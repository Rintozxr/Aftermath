"""Unit tests for deterministic robot pathfinding."""

from __future__ import annotations

from pathlib import Path
import unittest

from core.actions import candidate_manipulation_poses
from core.pathfinding import (
    PathFailure,
    build_path_grid,
    find_path,
    shortest_path,
)
from core.scene import load_scene
from core.state import initial_state


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class PathfindingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = load_scene(
            PROJECT_ROOT / "data" / "raw" / "ring_slots.json",
            config_path=PROJECT_ROOT / "configs" / "scanner.json",
        )
        cls.state = initial_state(cls.scene, budget_m=20.0)
        cls.unloaded_radius = (
            cls.scene.robot_spec.unloaded_collision_radius
        )

    def test_grid_matches_scene_resolution(self) -> None:
        grid = build_path_grid(
            self.scene,
            self.state,
            collision_radius=self.unloaded_radius,
        )
        self.assertAlmostEqual(grid.step, 0.05, places=9)
        self.assertEqual(grid.shape, (101, 101))
        self.assertEqual(
            len(grid.obstacles),
            len(self.scene.fixed_obstacles) + len(self.scene.initial_boxes),
        )
        self.assertTrue(grid.free.any())
        self.assertFalse(grid.free.all())

    def test_zero_motion_has_zero_cost(self) -> None:
        grid = build_path_grid(
            self.scene,
            self.state,
            collision_radius=self.unloaded_radius,
        )
        result = shortest_path(
            grid,
            self.scene.robot_start,
            self.scene.robot_start,
        )
        self.assertTrue(result.reachable)
        self.assertIsNotNone(result.length_m)
        self.assertAlmostEqual(result.length_m, 0.0, places=9)
        self.assertEqual(result.points, (self.scene.robot_start,))

    def test_unloaded_robot_can_reach_a_pickup_pose(self) -> None:
        target_box = self.state.unmoved_boxes[2]
        poses = candidate_manipulation_poses(
            target_box.rect,
            self.scene.robot_spec,
        )
        results = [
            find_path(
                self.scene,
                self.state,
                self.scene.robot_start,
                pose.center,
                collision_radius=self.unloaded_radius,
            )
            for pose in poses
        ]
        reachable = [result for result in results if result.reachable]
        self.assertTrue(reachable)
        for result in reachable:
            self.assertIsNotNone(result.length_m)
            self.assertGreater(result.length_m or 0.0, 0.0)
            self.assertEqual(result.points[0], self.scene.robot_start)

    def test_loaded_grid_excludes_only_carried_box(self) -> None:
        selected = self.state.unmoved_boxes[0]
        unloaded = build_path_grid(
            self.scene,
            self.state,
            collision_radius=self.unloaded_radius,
        )
        loaded = build_path_grid(
            self.scene,
            self.state,
            collision_radius=self.scene.robot_spec.loaded_collision_radius,
            exclude_box_id=selected.box_id,
        )
        self.assertEqual(
            len(loaded.obstacles),
            len(unloaded.obstacles) - 1,
        )
        self.assertLessEqual(loaded.free.sum(), unloaded.free.sum())

    def test_illegal_endpoints_have_specific_failures(self) -> None:
        grid = build_path_grid(
            self.scene,
            self.state,
            collision_radius=self.unloaded_radius,
        )
        outside = shortest_path(
            grid,
            (0.10, 0.10),
            self.scene.robot_start,
        )
        self.assertFalse(outside.reachable)
        self.assertEqual(
            outside.failure,
            PathFailure.START_OUTSIDE_ROOM,
        )

        obstacle = self.scene.fixed_obstacles[0].rect.centre
        collision = shortest_path(
            grid,
            self.scene.robot_start,
            obstacle,
        )
        self.assertFalse(collision.reachable)
        self.assertEqual(
            collision.failure,
            PathFailure.GOAL_COLLISION,
        )

    def test_returned_grid_segments_do_not_cut_blocked_corners(self) -> None:
        grid = build_path_grid(
            self.scene,
            self.state,
            collision_radius=self.unloaded_radius,
        )
        target_box = self.state.unmoved_boxes[2]
        poses = candidate_manipulation_poses(
            target_box.rect,
            self.scene.robot_spec,
        )
        result = next(
            path
            for pose in poses
            if (
                path := shortest_path(
                    grid,
                    self.scene.robot_start,
                    pose.center,
                )
            ).reachable
        )
        self.assertGreater(len(result.points), 1)

        grid_points = result.points[1:-1]
        for point in grid_points:
            column = int(round(point[0] / grid.step))
            row = int(round(point[1] / grid.step))
            self.assertTrue(grid.free[row, column])

    def test_repeated_search_is_deterministic(self) -> None:
        grid = build_path_grid(
            self.scene,
            self.state,
            collision_radius=self.unloaded_radius,
        )
        goal = (4.30, 0.60)
        first = shortest_path(grid, self.scene.robot_start, goal)
        second = shortest_path(grid, self.scene.robot_start, goal)
        self.assertEqual(first, second)
        self.assertTrue(first.reachable)


if __name__ == "__main__":
    unittest.main()