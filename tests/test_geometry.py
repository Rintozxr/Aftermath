"""Unit tests for shared collision and placement geometry."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unittest

from core.actions import PlacementAction
from core.geometry import (
    PlacementReason,
    check_box_placement,
    circle_overlaps_rect,
    positive_rect_overlap,
    robot_pose_is_legal,
    state_obstacle_rects,
)
from core.scene import Rect, load_scene
from core.state import EpisodeState, PlacedBox, initial_state


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class GeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = load_scene(
            PROJECT_ROOT / "data" / "raw" / "ring_slots.json",
            config_path=PROJECT_ROOT / "configs" / "scanner.json",
        )
        cls.state = initial_state(cls.scene, budget_m=20.0)

    def test_rectangles_may_touch_without_overlapping(self) -> None:
        first = Rect(0.0, 0.0, 1.0, 1.0)
        touching = Rect(1.0, 0.0, 1.0, 1.0)
        penetrating = Rect(0.999, 0.0, 1.0, 1.0)
        self.assertFalse(positive_rect_overlap(first, touching))
        self.assertTrue(positive_rect_overlap(first, penetrating))

    def test_circle_may_touch_without_overlapping(self) -> None:
        rectangle = Rect(1.0, 1.0, 1.0, 1.0)
        self.assertFalse(
            circle_overlaps_rect((0.5, 1.5), 0.5, rectangle)
        )
        self.assertTrue(
            circle_overlaps_rect((0.5001, 1.5), 0.5, rectangle)
        )

    def test_current_robot_start_is_legal(self) -> None:
        self.assertTrue(
            robot_pose_is_legal(
                self.scene,
                self.state,
                self.state.robot_position,
                collision_radius=self.scene.robot_spec.unloaded_collision_radius,
            )
        )
        self.assertFalse(
            robot_pose_is_legal(
                self.scene,
                self.state,
                (0.10, 0.10),
                collision_radius=self.scene.robot_spec.unloaded_collision_radius,
            )
        )

    def test_obstacles_include_all_boxes_until_pickup(self) -> None:
        obstacles = state_obstacle_rects(self.scene, self.state)
        self.assertEqual(
            len(obstacles),
            len(self.scene.fixed_obstacles) + len(self.scene.initial_boxes),
        )

        selected_id = self.state.unmoved_boxes[0].box_id
        after_pickup = state_obstacle_rects(
            self.scene,
            self.state,
            exclude_box_id=selected_id,
        )
        self.assertEqual(len(after_pickup), len(obstacles) - 1)
        with self.assertRaisesRegex(KeyError, "unknown box ID"):
            state_obstacle_rects(
                self.scene,
                self.state,
                exclude_box_id="missing_box",
            )

    def test_legal_placement_uses_free_lattice_space(self) -> None:
        box_id = self.state.unmoved_boxes[0].box_id
        result = check_box_placement(
            self.scene,
            self.state,
            PlacementAction(box_id, (4.75, 4.775)),
        )
        self.assertTrue(result.is_legal)
        self.assertEqual(result.reason, PlacementReason.LEGAL)

    def test_off_lattice_and_static_conflicts_have_clear_reasons(self) -> None:
        box_id = self.state.unmoved_boxes[0].box_id
        off_lattice = check_box_placement(
            self.scene,
            self.state,
            PlacementAction(box_id, (4.71, 4.73)),
        )
        self.assertEqual(off_lattice.reason, PlacementReason.OFF_LATTICE)

        obstacle_overlap = check_box_placement(
            self.scene,
            self.state,
            PlacementAction(box_id, (2.05, 1.775)),
        )
        self.assertEqual(
            obstacle_overlap.reason,
            PlacementReason.OVERLAPS_FIXED_OBSTACLE,
        )
        self.assertIsNotNone(obstacle_overlap.conflicting_id)

        pickup_overlap = check_box_placement(
            self.scene,
            self.state,
            PlacementAction(box_id, (0.25, 0.175)),
        )
        self.assertEqual(
            pickup_overlap.reason,
            PlacementReason.INSIDE_PICKUP_CLEARANCE,
        )

    def test_placed_boxes_become_dynamic_obstacles(self) -> None:
        moved = self.state.unmoved_boxes[0]
        placed_rect = Rect(4.50, 4.60, 0.50, 0.35)
        placed = PlacedBox(
            box_id=moved.box_id,
            rect=placed_rect,
            placed_at_step=1,
        )
        next_state = EpisodeState(
            scene_id=self.state.scene_id,
            robot_position=self.state.robot_position,
            unmoved_boxes=self.state.unmoved_boxes[1:],
            placed_boxes=(placed,),
            remaining_budget_m=15.0,
            empty_travel_cost_m=2.0,
            loaded_travel_cost_m=3.0,
            step_index=1,
        )
        next_box_id = next_state.unmoved_boxes[0].box_id
        result = check_box_placement(
            self.scene,
            next_state,
            PlacementAction(next_box_id, placed.center),
        )
        self.assertEqual(
            result.reason,
            PlacementReason.OVERLAPS_PLACED_BOX,
        )
        self.assertEqual(result.conflicting_id, placed.box_id)

    def test_scene_state_mismatch_is_rejected(self) -> None:
        wrong_state = replace(self.state, scene_id="another_scene")
        with self.assertRaisesRegex(ValueError, "Scene/state mismatch"):
            state_obstacle_rects(self.scene, wrong_state)


if __name__ == "__main__":
    unittest.main()