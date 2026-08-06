"""Unit tests for the deterministic robot-cost Greedy planner."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unittest

from core.scene import load_scene
from core.state import EpisodeState, initial_state
from planners.greedy import (
    GreedyFailure,
    choose_greedy_action,
    run_greedy_episode,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class GreedyPlannerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = load_scene(
            PROJECT_ROOT / "data" / "raw" / "ring_slots.json",
            config_path=PROJECT_ROOT / "configs" / "scanner.json",
        )
        cls.state = initial_state(cls.scene, budget_m=50.0)
        # Restricted only to keep unit tests fast. Main experiments omit this.
        cls.probe_centres = (
            (3.05, 0.475),
            (3.75, 0.475),
            (4.45, 0.475),
        )

    def test_selects_minimum_robot_only_objective(self) -> None:
        decision = choose_greedy_action(
            self.scene,
            self.state,
            candidate_centres=self.probe_centres,
        )

        self.assertIsNone(decision.failure)
        self.assertIsNotNone(decision.selected)
        self.assertEqual(
            decision.selected.action.target_center,
            (3.05, 0.475),
        )
        selected_box = self.state.get_unmoved_box(
            decision.selected.action.box_id
        )
        self.assertEqual(selected_box.name, "B3")
        self.assertAlmostEqual(
            decision.selected.objective_m,
            decision.selected.immediate_cost_m
            + decision.selected.remaining_lower_bound_m,
            places=9,
        )

    def test_selected_step_can_be_applied_without_resimulation(self) -> None:
        decision = choose_greedy_action(
            self.scene,
            self.state,
            candidate_centres=self.probe_centres,
        )

        outcome = decision.selected.step_outcome
        self.assertTrue(outcome.success)
        self.assertEqual(outcome.next_state.step_index, 1)
        self.assertEqual(len(outcome.next_state.unmoved_boxes), 4)

    def test_repeated_decision_is_deterministic(self) -> None:
        first = choose_greedy_action(
            self.scene,
            self.state,
            candidate_centres=self.probe_centres,
        )
        second = choose_greedy_action(
            self.scene,
            self.state,
            candidate_centres=reversed(self.probe_centres),
        )
        self.assertEqual(first, second)

    def test_branch_and_bound_matches_exhaustive_search(self) -> None:
        pruned = choose_greedy_action(
            self.scene,
            self.state,
            candidate_centres=self.probe_centres,
        )
        exhaustive = choose_greedy_action(
            self.scene,
            self.state,
            candidate_centres=self.probe_centres,
            use_branch_and_bound=False,
        )

        self.assertEqual(pruned.selected.action, exhaustive.selected.action)
        self.assertAlmostEqual(
            pruned.selected.objective_m,
            exhaustive.selected.objective_m,
            places=9,
        )
        self.assertLessEqual(
            pruned.evaluated_action_count,
            exhaustive.evaluated_action_count,
        )

    def test_lower_bound_filters_actions_that_cannot_fit_budget(self) -> None:
        low_budget_state = replace(
            self.state,
            remaining_budget_m=0.7,
        )
        decision = choose_greedy_action(
            self.scene,
            low_budget_state,
            candidate_centres=self.probe_centres,
        )

        self.assertIsNone(decision.selected)
        self.assertEqual(
            decision.failure,
            GreedyFailure.NO_BUDGET_VIABLE_ACTION,
        )
        self.assertGreater(decision.executable_action_count, 0)
        self.assertEqual(decision.budget_viable_action_count, 0)

    def test_zero_budget_is_reported_as_budget_failure(self) -> None:
        no_budget_state = replace(
            self.state,
            remaining_budget_m=0.0,
        )
        decision = choose_greedy_action(
            self.scene,
            no_budget_state,
            candidate_centres=self.probe_centres,
        )
        self.assertEqual(
            decision.failure,
            GreedyFailure.NO_BUDGET_VIABLE_ACTION,
        )

    def test_illegal_probe_has_no_executable_action(self) -> None:
        decision = choose_greedy_action(
            self.scene,
            self.state,
            candidate_centres=((0.25, 0.175),),
        )

        self.assertIsNone(decision.selected)
        self.assertEqual(
            decision.failure,
            GreedyFailure.NO_EXECUTABLE_ACTION,
        )
        self.assertEqual(decision.executable_action_count, 0)

    def test_terminal_state_has_explicit_failure(self) -> None:
        terminal = EpisodeState(
            scene_id=self.scene.scene_id,
            robot_position=self.scene.robot_start,
            unmoved_boxes=(),
            placed_boxes=(),
            remaining_budget_m=10.0,
        )
        decision = choose_greedy_action(
            self.scene,
            terminal,
            candidate_centres=self.probe_centres,
        )

        self.assertEqual(decision.failure, GreedyFailure.TERMINAL_STATE)
        self.assertEqual(decision.proposed_action_count, 0)
        self.assertEqual(decision.evaluated_action_count, 0)

    def test_scene_state_mismatch_is_rejected(self) -> None:
        mismatched = replace(self.state, scene_id="other_scene")
        with self.assertRaisesRegex(ValueError, "Scene/state mismatch"):
            choose_greedy_action(
                self.scene,
                mismatched,
                candidate_centres=self.probe_centres,
            )

    def test_full_lattice_episode_completes_five_steps(self) -> None:
        result = run_greedy_episode(
            self.scene,
            budget_m=50.0,
        )

        self.assertTrue(result.completed)
        self.assertIsNone(result.failure)
        self.assertEqual(result.final_state.step_index, 5)
        self.assertEqual(len(result.actions), 5)
        self.assertAlmostEqual(
            result.final_state.remaining_budget_m,
            50.0 - result.total_charged_cost_m,
            places=9,
        )
        self.assertEqual(
            result.terminal_state_id,
            "ring_slots|"
            "0.550000,1.275000;"
            "1.050000,1.375000;"
            "2.150000,0.475000;"
            "2.350000,0.875000;"
            "2.750000,0.475000",
        )

    def test_full_lattice_episode_is_deterministic(self) -> None:
        first = run_greedy_episode(
            self.scene,
            budget_m=50.0,
        )
        second = run_greedy_episode(
            self.scene,
            budget_m=50.0,
        )
        self.assertEqual(first, second)

    def test_episode_stops_cleanly_when_budget_is_zero(self) -> None:
        result = run_greedy_episode(
            self.scene,
            budget_m=0.0,
            candidate_centres=self.probe_centres,
        )

        self.assertFalse(result.completed)
        self.assertEqual(
            result.failure,
            GreedyFailure.NO_BUDGET_VIABLE_ACTION,
        )
        self.assertEqual(result.final_state, result.initial_state)
        self.assertEqual(result.actions, ())


if __name__ == "__main__":
    unittest.main()