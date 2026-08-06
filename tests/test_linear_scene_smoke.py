"""Smoke tests for the Linear scene export."""

from __future__ import annotations

from pathlib import Path
import unittest

from core.scene import load_scene


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class LinearSceneSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = load_scene(
            PROJECT_ROOT / "data" / "final" / "lineara_slots.json",
            config_path=PROJECT_ROOT / "configs" / "scanner.json",
        )

    def test_scene_identity_and_topology(self) -> None:
        self.assertEqual(self.scene.scene_id, "lineara_slots")
        self.assertEqual(self.scene.topology, "linear")

    def test_expected_scene_contents(self) -> None:
        self.assertAlmostEqual(self.scene.room.width, 5.0, places=6)
        self.assertAlmostEqual(self.scene.room.height, 5.0, places=6)
        self.assertEqual(len(self.scene.fixed_obstacles), 4)
        self.assertEqual(len(self.scene.initial_boxes), 5)
        self.assertEqual(len(self.scene.exits), 3)
        self.assertEqual(len(self.scene.diagnostic_slots), 0)
        self.assertEqual(
            {exit_feature.name for exit_feature in self.scene.exits},
            {"AS", "AB", "AK"},
        )

    def test_box_and_robot_parameters_match_experiment(self) -> None:
        self.assertAlmostEqual(self.scene.box_size[0], 0.50, places=6)
        self.assertAlmostEqual(self.scene.box_size[1], 0.35, places=6)
        robot_x, robot_y = self.scene.robot_start
        self.assertGreaterEqual(robot_x, self.scene.room.x)
        self.assertGreaterEqual(robot_y, self.scene.room.y)
        self.assertLessEqual(robot_x, self.scene.room.right)
        self.assertLessEqual(robot_y, self.scene.room.bottom)

        self.assertAlmostEqual(
            self.scene.robot_spec.unloaded_collision_radius,
            0.30,
            places=9,
        )
        self.assertAlmostEqual(
            self.scene.robot_spec.loaded_collision_radius,
            0.33,
            places=9,
        )

    def test_coordinates_are_room_local(self) -> None:
        self.assertEqual(self.scene.room.x, 0.0)
        self.assertEqual(self.scene.room.y, 0.0)
        source_x, source_y = self.scene.source_offset
        self.assertGreaterEqual(source_x, 0.0)
        self.assertGreaterEqual(source_y, 0.0)

        self.assertGreaterEqual(self.scene.entrance.rect.x, 0.0)
        self.assertGreaterEqual(self.scene.entrance.rect.y, 0.0)
        self.assertLessEqual(
            self.scene.entrance.rect.right,
            self.scene.room.right,
        )
        self.assertLessEqual(
            self.scene.entrance.rect.bottom,
            self.scene.room.bottom,
        )


        for obstacle in self.scene.fixed_obstacles:
            self.assertGreaterEqual(obstacle.rect.x, 0.0)
            self.assertGreaterEqual(obstacle.rect.y, 0.0)
            self.assertLessEqual(obstacle.rect.right, self.scene.room.right)
            self.assertLessEqual(obstacle.rect.bottom, self.scene.room.bottom)

        for box in self.scene.initial_boxes:
            self.assertGreaterEqual(box.rect.x, 0.0)
            self.assertGreaterEqual(box.rect.y, 0.0)
            self.assertLessEqual(box.rect.right, self.scene.room.right)
            self.assertLessEqual(box.rect.bottom, self.scene.room.bottom)

    def test_resolution_comes_from_config(self) -> None:
        self.assertAlmostEqual(self.scene.placement_step, 0.10, places=9)
        self.assertAlmostEqual(self.scene.path_grid_step, 0.05, places=9)


if __name__ == "__main__":
    unittest.main()
