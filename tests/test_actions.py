"""Unit tests for planner-level placement actions."""

from __future__ import annotations

import math
from pathlib import Path
import unittest

from core.actions import (
    ManipulationSide,
    PlacementAction,
    candidate_manipulation_poses,
    is_target_on_lattice,
    iter_placement_centres,
    placement_lattice_origin,
    placement_rect,
    snap_target_to_lattice,
)
from core.scene import load_scene


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class PlacementActionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = load_scene(
            PROJECT_ROOT / "data" / "raw" / "ring_slots.json",
            config_path=PROJECT_ROOT / "configs" / "scanner.json",
        )

    def test_action_rejects_invalid_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "box_id"):
            PlacementAction(box_id="", target_center=(1.0, 1.0))
        with self.assertRaisesRegex(ValueError, "finite"):
            PlacementAction(box_id="box_01", target_center=(math.nan, 1.0))
        with self.assertRaisesRegex(TypeError, "two-value tuple"):
            PlacementAction(box_id="box_01", target_center=[1.0, 1.0])  # type: ignore[arg-type]

    def test_lattice_origin_matches_legacy_scanner(self) -> None:
        origin = placement_lattice_origin(self.scene)
        self.assertAlmostEqual(origin[0], 0.250, places=9)
        self.assertAlmostEqual(origin[1], 0.175, places=9)

    def test_target_snapping_is_stable(self) -> None:
        snapped = snap_target_to_lattice((0.31, 0.23), self.scene)
        self.assertAlmostEqual(snapped[0], 0.35, places=9)
        self.assertAlmostEqual(snapped[1], 0.275, places=9)
        self.assertTrue(is_target_on_lattice(snapped, self.scene))
        self.assertFalse(is_target_on_lattice((0.31, 0.23), self.scene))

        halfway = snap_target_to_lattice((0.30, 0.225), self.scene)
        self.assertAlmostEqual(halfway[0], 0.35, places=9)
        self.assertAlmostEqual(halfway[1], 0.275, places=9)

    def test_lattice_contains_only_room_fitting_box_centres(self) -> None:
        centers = list(iter_placement_centres(self.scene))
        self.assertEqual(len(centers), 46 * 47)
        self.assertEqual(centers[0], (0.25, 0.175))
        self.assertAlmostEqual(centers[-1][0], 4.75, places=9)
        self.assertAlmostEqual(centers[-1][1], 4.775, places=9)

        for center in centers:
            rectangle = placement_rect(
                PlacementAction("box_01", center),
                self.scene,
            )
            self.assertGreaterEqual(rectangle.x, self.scene.room.x)
            self.assertGreaterEqual(rectangle.y, self.scene.room.y)
            self.assertLessEqual(rectangle.right, self.scene.room.right)
            self.assertLessEqual(rectangle.bottom, self.scene.room.bottom)

    def test_action_converts_to_fixed_orientation_box(self) -> None:
        action = PlacementAction("box_01", (2.0, 2.0))
        rectangle = placement_rect(action, self.scene)
        self.assertAlmostEqual(rectangle.x, 1.75, places=9)
        self.assertAlmostEqual(rectangle.y, 1.825, places=9)
        self.assertAlmostEqual(rectangle.width, 0.50, places=9)
        self.assertAlmostEqual(rectangle.height, 0.35, places=9)

    def test_four_manipulation_poses_have_expected_clearance(self) -> None:
        rectangle = placement_rect(
            PlacementAction("box_01", (2.0, 2.0)),
            self.scene,
        )
        poses = candidate_manipulation_poses(
            rectangle,
            self.scene.robot_spec,
        )
        self.assertEqual(
            [pose.side for pose in poses],
            [
                ManipulationSide.LEFT,
                ManipulationSide.RIGHT,
                ManipulationSide.TOP,
                ManipulationSide.BOTTOM,
            ],
        )

        by_side = {pose.side: pose.center for pose in poses}
        self.assertEqual(by_side[ManipulationSide.LEFT], (1.425, 2.0))
        self.assertEqual(by_side[ManipulationSide.RIGHT], (2.575, 2.0))
        self.assertEqual(by_side[ManipulationSide.TOP], (2.0, 1.5))
        self.assertEqual(by_side[ManipulationSide.BOTTOM], (2.0, 2.5))

        physical_radius = self.scene.robot_spec.physical_radius
        for pose in poses:
            x, y = pose.center
            dx = max(rectangle.x - x, 0.0, x - rectangle.right)
            dy = max(rectangle.y - y, 0.0, y - rectangle.bottom)
            self.assertAlmostEqual(
                math.hypot(dx, dy) - physical_radius,
                self.scene.robot_spec.manipulation_gap,
                places=9,
            )


if __name__ == "__main__":
    unittest.main()
