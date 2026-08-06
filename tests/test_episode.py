"""Acceptance tests for deterministic multi-step episode execution."""

from __future__ import annotations

from pathlib import Path
import unittest

from core.actions import PlacementAction
from core.episode import EpisodeFailure, run_episode
from core.scene import load_scene
from core.simulator import StepFailure


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class EpisodeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = load_scene(
            PROJECT_ROOT / "data" / "raw" / "ring_slots.json",
            config_path=PROJECT_ROOT / "configs" / "scanner.json",
        )
        box_ids = {
            box.name: box.box_id
            for box in cls.scene.initial_boxes
        }
        # A mechanical acceptance sequence, not a planner recommendation.
        cls.complete_actions = (
            PlacementAction(box_ids["B3"], (3.05, 0.475)),
            PlacementAction(box_ids["B5"], (3.75, 0.475)),
            PlacementAction(box_ids["B2"], (4.45, 0.475)),
            PlacementAction(box_ids["B4"], (3.05, 1.075)),
            PlacementAction(box_ids["B1"], (4.05, 1.075)),
        )

    def test_five_step_episode_reaches_terminal_state(self) -> None:
        result = run_episode(
            self.scene,
            self.complete_actions,
            budget_m=50.0,
        )

        self.assertTrue(result.completed)
        self.assertIsNone(result.failure)
        self.assertEqual(result.successful_step_count, 5)
        self.assertEqual(result.final_state.step_index, 5)
        self.assertEqual(len(result.final_state.unmoved_boxes), 0)
        self.assertEqual(len(result.final_state.placed_boxes), 5)
        self.assertAlmostEqual(
            result.final_state.remaining_budget_m,
            50.0 - result.total_charged_cost_m,
            places=9,
        )

    def test_terminal_state_id_is_exchangeable_and_stable(self) -> None:
        result = run_episode(
            self.scene,
            self.complete_actions,
            budget_m=50.0,
        )
        self.assertEqual(
            result.terminal_state_id,
            "ring_slots|"
            "3.050000,0.475000;"
            "3.050000,1.075000;"
            "3.750000,0.475000;"
            "4.050000,1.075000;"
            "4.450000,0.475000",
        )

    def test_episode_execution_is_deterministic(self) -> None:
        first = run_episode(
            self.scene,
            self.complete_actions,
            budget_m=50.0,
        )
        second = run_episode(
            self.scene,
            self.complete_actions,
            budget_m=50.0,
        )
        self.assertEqual(first, second)

    def test_budget_failure_preserves_last_successful_state(self) -> None:
        result = run_episode(
            self.scene,
            self.complete_actions,
            budget_m=1.0,
        )

        self.assertFalse(result.completed)
        self.assertEqual(result.failure, EpisodeFailure.ACTION_FAILED)
        self.assertEqual(result.failed_step_number, 2)
        self.assertEqual(result.successful_step_count, 1)
        self.assertEqual(result.final_state.step_index, 1)
        self.assertEqual(
            result.failed_step_outcome.failure,
            StepFailure.BUDGET_EXCEEDED,
        )
        self.assertAlmostEqual(
            result.final_state.remaining_budget_m,
            1.0 - result.step_outcomes[0].charged_cost_m,
            places=9,
        )

    def test_illegal_first_action_leaves_initial_state_unchanged(self) -> None:
        illegal = PlacementAction(
            self.complete_actions[0].box_id,
            (2.05, 1.775),
        )
        result = run_episode(
            self.scene,
            (illegal,),
            budget_m=50.0,
        )

        self.assertEqual(result.failure, EpisodeFailure.ACTION_FAILED)
        self.assertEqual(result.failed_step_number, 1)
        self.assertEqual(
            result.failed_step_outcome.failure,
            StepFailure.ILLEGAL_PLACEMENT,
        )
        self.assertEqual(result.final_state, result.initial_state)

    def test_short_sequence_is_reported_as_incomplete(self) -> None:
        result = run_episode(
            self.scene,
            self.complete_actions[:2],
            budget_m=50.0,
        )

        self.assertFalse(result.completed)
        self.assertEqual(result.failure, EpisodeFailure.INCOMPLETE_PLAN)
        self.assertIsNone(result.failed_step_number)
        self.assertIsNone(result.failed_step_outcome)
        self.assertEqual(result.successful_step_count, 2)
        self.assertEqual(result.final_state.step_index, 2)


if __name__ == "__main__":
    unittest.main()