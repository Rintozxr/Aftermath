"""Unit tests for deterministic single-step simulation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unittest

from core.actions import PlacementAction
from core.geometry import PlacementReason
from core.scene import load_scene
from core.simulator import (
    SimulatorConfig,
    StepFailure,
    simulate_step,
)
from core.state import EpisodeState, PlacedBox, initial_state


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class SimulatorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = load_scene(
            PROJECT_ROOT / "data" / "raw" / "ring_slots.json",
            config_path=PROJECT_ROOT / "configs" / "scanner.json",
        )
        cls.state = initial_state(cls.scene, budget_m=20.0)
        cls.box_id = cls.state.unmoved_boxes[2].box_id
        cls.feasible_target = (3.05, 0.475)

    def test_successful_step_updates_state_and_costs(self) -> None:
        action = PlacementAction(self.box_id, self.feasible_target)
        outcome = simulate_step(self.scene, self.state, action)

        self.assertTrue(outcome.success)
        self.assertIsNone(outcome.failure)
        self.assertIsNotNone(outcome.next_state)
        self.assertIsNotNone(outcome.pickup_pose)
        self.assertIsNotNone(outcome.drop_pose)
        self.assertIsNotNone(outcome.empty_path)
        self.assertIsNotNone(outcome.loaded_path)
        self.assertGreater(outcome.charged_cost_m or 0.0, 0.0)

        next_state = outcome.next_state
        self.assertEqual(next_state.step_index, 1)
        self.assertEqual(len(next_state.unmoved_boxes), 4)
        self.assertEqual(len(next_state.placed_boxes), 1)
        self.assertEqual(next_state.placed_boxes[0].box_id, self.box_id)
        self.assertEqual(
            next_state.robot_position,
            outcome.drop_pose.center,
        )
        self.assertAlmostEqual(
            next_state.remaining_budget_m,
            self.state.remaining_budget_m - outcome.charged_cost_m,
            places=9,
        )
        self.assertAlmostEqual(
            next_state.empty_travel_cost_m,
            outcome.empty_distance_m,
            places=9,
        )
        self.assertAlmostEqual(
            next_state.loaded_travel_cost_m,
            outcome.loaded_distance_m,
            places=9,
        )

    def test_proposed_coordinate_is_snapped_and_preserved(self) -> None:
        requested = PlacementAction(self.box_id, (3.01, 0.43))
        outcome = simulate_step(self.scene, self.state, requested)
        self.assertTrue(outcome.success)
        self.assertEqual(outcome.requested_action.target_center, (3.01, 0.43))
        self.assertEqual(
            outcome.executed_action.target_center,
            self.feasible_target,
        )

    def test_execution_is_deterministic(self) -> None:
        action = PlacementAction(self.box_id, self.feasible_target)
        first = simulate_step(self.scene, self.state, action)
        second = simulate_step(self.scene, self.state, action)
        self.assertEqual(first, second)

    def test_illegal_placement_does_not_mutate_state(self) -> None:
        action = PlacementAction(self.box_id, (2.05, 1.775))
        outcome = simulate_step(self.scene, self.state, action)
        self.assertFalse(outcome.success)
        self.assertEqual(outcome.failure, StepFailure.ILLEGAL_PLACEMENT)
        self.assertIsNone(outcome.next_state)
        self.assertEqual(
            outcome.placement_check.reason,
            PlacementReason.OVERLAPS_FIXED_OBSTACLE,
        )
        self.assertEqual(len(self.state.unmoved_boxes), 5)

    def test_missing_box_has_explicit_failure(self) -> None:
        outcome = simulate_step(
            self.scene,
            self.state,
            PlacementAction("missing_box", self.feasible_target),
        )
        self.assertFalse(outcome.success)
        self.assertEqual(outcome.failure, StepFailure.BOX_NOT_AVAILABLE)

    def test_static_legality_does_not_guarantee_robot_execution(self) -> None:
        outcome = simulate_step(
            self.scene,
            self.state,
            PlacementAction(self.box_id, (4.75, 4.775)),
        )
        self.assertFalse(outcome.success)
        self.assertEqual(
            outcome.failure,
            StepFailure.NO_FEASIBLE_TRANSPORT_PATH,
        )
        self.assertTrue(outcome.placement_check.is_legal)

    def test_insufficient_budget_rejects_without_charging(self) -> None:
        low_budget = replace(self.state, remaining_budget_m=0.01)
        outcome = simulate_step(
            self.scene,
            low_budget,
            PlacementAction(self.box_id, self.feasible_target),
        )
        self.assertFalse(outcome.success)
        self.assertEqual(outcome.failure, StepFailure.BUDGET_EXCEEDED)
        self.assertIsNone(outcome.next_state)
        self.assertIsNone(outcome.charged_cost_m)
        self.assertIsNotNone(outcome.empty_path)
        self.assertIsNotNone(outcome.loaded_path)

    def test_loaded_cost_weight_changes_charge_not_raw_distance(self) -> None:
        action = PlacementAction(self.box_id, self.feasible_target)
        base = simulate_step(
            self.scene,
            self.state,
            action,
            config=SimulatorConfig(loaded_cost_weight=1.0),
        )
        weighted = simulate_step(
            self.scene,
            self.state,
            action,
            config=SimulatorConfig(loaded_cost_weight=1.5),
        )
        self.assertTrue(base.success)
        self.assertTrue(weighted.success)
        self.assertAlmostEqual(
            base.empty_distance_m,
            weighted.empty_distance_m,
            places=9,
        )
        self.assertAlmostEqual(
            base.loaded_distance_m,
            weighted.loaded_distance_m,
            places=9,
        )
        expected = (
            weighted.empty_distance_m
            + 1.5 * weighted.loaded_distance_m
        )
        self.assertAlmostEqual(
            weighted.charged_cost_m,
            expected,
            places=9,
        )

    def test_terminal_state_rejects_further_actions(self) -> None:
        placed = tuple(
            PlacedBox(
                box_id=box.box_id,
                rect=box.rect,
                placed_at_step=index,
            )
            for index, box in enumerate(
                self.state.unmoved_boxes,
                start=1,
            )
        )
        terminal = EpisodeState(
            scene_id=self.state.scene_id,
            robot_position=self.state.robot_position,
            unmoved_boxes=(),
            placed_boxes=placed,
            remaining_budget_m=1.0,
            step_index=5,
        )
        outcome = simulate_step(
            self.scene,
            terminal,
            PlacementAction(placed[0].box_id, self.feasible_target),
        )
        self.assertFalse(outcome.success)
        self.assertEqual(outcome.failure, StepFailure.TERMINAL_STATE)


if __name__ == "__main__":
    unittest.main()